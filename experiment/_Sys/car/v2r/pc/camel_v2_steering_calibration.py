#!/usr/bin/env python3
"""Interactive raised-vehicle steering calibration through the Autoware topic.

The operator enters an Autoware steering-tire target in degrees.  This process
keeps publishing that target with zero longitudinal velocity while the normal
CAMEL V2 adapter performs the configured mapping and drives the vehicle.  The
checked-in production configuration is never modified.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import datetime
import math
import os
from pathlib import Path
import select
import signal
import subprocess
import sys
import tempfile
import threading
import time
from typing import Mapping, Sequence

import yaml

from camel_v2_mapping import CamelCommandMapper
from camel_v2_raised_chain_test import (
    CONTROL_TOPIC,
    DEFAULT_CONFIG_PATH,
    SYS_DIR,
    V2R_LAUNCHER,
    _existing_control_publishers,
    _section,
    _stop_v2r,
    _wait_for_v2r_subscription,
    build_safe_test_config,
    load_yaml_config,
)


PUBLISH_RATE_HZ = 20.0
DEFAULT_MAX_ANGLE_DEG = 15.0


class SteeringCalibrationError(RuntimeError):
    """Raised steering calibration cannot safely continue."""


@dataclass(frozen=True)
class OperatorCommand:
    kind: str
    angle_deg: float | None = None
    left_wheel_deg: float | None = None
    right_wheel_deg: float | None = None


def validate_max_angle(max_angle_deg: float) -> float:
    value = float(max_angle_deg)
    if not math.isfinite(value) or not 0.0 < value <= 25.0:
        raise SteeringCalibrationError("--max-angle must be in (0, 25] degrees")
    return value


def _bounded_angle(value: float, max_angle_deg: float) -> float:
    angle = float(value)
    if not math.isfinite(angle):
        raise SteeringCalibrationError("angle must be finite")
    if abs(angle) > max_angle_deg:
        raise SteeringCalibrationError(
            f"angle {angle:+.3f} exceeds the current +/-{max_angle_deg:g} deg limit"
        )
    return angle


def parse_operator_command(text: str, max_angle_deg: float) -> OperatorCommand:
    """Parse a terminal command; positive target angles mean Autoware left."""
    tokens = text.strip().lower().split()
    if not tokens:
        return OperatorCommand("noop")

    name = tokens[0]
    if name in {"q", "quit", "exit"} and len(tokens) == 1:
        return OperatorCommand("quit")
    if name in {"h", "help", "?"} and len(tokens) == 1:
        return OperatorCommand("help")
    if name in {"s", "show", "status"} and len(tokens) == 1:
        return OperatorCommand("show")
    if name in {"c", "center", "zero"} and len(tokens) == 1:
        return OperatorCommand("set", angle_deg=0.0)

    if name in {"m", "measure", "record"}:
        if len(tokens) != 3:
            raise SteeringCalibrationError(
                "measurement format: m <left-front-wheel-deg> <right-front-wheel-deg>"
            )
        try:
            left_wheel_deg = float(tokens[1])
            right_wheel_deg = float(tokens[2])
        except ValueError as error:
            raise SteeringCalibrationError("measured wheel angles must be numbers") from error
        if not math.isfinite(left_wheel_deg) or not math.isfinite(right_wheel_deg):
            raise SteeringCalibrationError("measured wheel angles must be finite")
        return OperatorCommand(
            "measure",
            left_wheel_deg=left_wheel_deg,
            right_wheel_deg=right_wheel_deg,
        )

    if name in {"l", "left", "r", "right", "set"}:
        if len(tokens) != 2:
            raise SteeringCalibrationError(f"command format: {name} <degrees>")
        try:
            magnitude = float(tokens[1])
        except ValueError as error:
            raise SteeringCalibrationError("target angle must be a number") from error
        if name in {"l", "left"}:
            angle = abs(magnitude)
        elif name in {"r", "right"}:
            angle = -abs(magnitude)
        else:
            angle = magnitude
        return OperatorCommand(
            "set", angle_deg=_bounded_angle(angle, max_angle_deg)
        )

    if len(tokens) == 1:
        try:
            angle = float(tokens[0])
        except ValueError as error:
            raise SteeringCalibrationError(
                f"unknown command: {text.strip()!r}; enter h for help"
            ) from error
        return OperatorCommand(
            "set", angle_deg=_bounded_angle(angle, max_angle_deg)
        )

    raise SteeringCalibrationError(
        f"unknown command: {text.strip()!r}; enter h for help"
    )


def build_safe_steering_config(
    base_config: Mapping[str, object], *, port: str, log_dir: Path
) -> dict[str, object]:
    config = build_safe_test_config(
        base_config,
        port=port,
        log_dir=log_dir,
        max_linear_command=100,
    )
    # This publisher always uses autoware_control_msgs/msg/Control.  Pinning the
    # matching subscriber type avoids graph-discovery ambiguity at startup.
    _section(config, "ros2")["control_message_type"] = "new"
    return config


def print_help(max_angle_deg: float) -> None:
    print(
        f"""
Commands (current safety limit: +/-{max_angle_deg:g} deg):
  5 / -5           set signed Autoware tire angle; positive=left, negative=right
  l 5 / r 5        set left 5 deg / right 5 deg without remembering the sign
  c                center the steering (0 deg)
  m 2.1 1.8        record measured left/right front-wheel angles for this target
  s                show the current target and mapped CAMEL angular command
  h                show this help
  q                center for one second, then quit

All commands keep longitudinal velocity at exactly 0 m/s.
Measured wheel angles should use the same convention: left-positive.
""".strip()
    )


def _append_record(
    path: Path,
    *,
    event: str,
    target_angle_deg: float,
    mapped_angular_command: int,
    left_wheel_deg: float | None = None,
    right_wheel_deg: float | None = None,
) -> None:
    row = {
        "wall_time": f"{time.time():.6f}",
        "event": event,
        "target_angle_deg": f"{target_angle_deg:.6f}",
        "mapped_angular_command": mapped_angular_command,
        "left_wheel_deg": "" if left_wheel_deg is None else f"{left_wheel_deg:.6f}",
        "right_wheel_deg": "" if right_wheel_deg is None else f"{right_wheel_deg:.6f}",
    }
    columns = list(row)
    new_file = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        if new_file:
            writer.writeheader()
        writer.writerow(row)


def _publish_loop(
    *,
    node,
    publisher,
    control_type,
    angle_lock: threading.Lock,
    target_angle: list[float],
    stop_event: threading.Event,
    failures: list[BaseException],
) -> None:
    period = 1.0 / PUBLISH_RATE_HZ
    next_publish = time.monotonic()
    try:
        while not stop_event.is_set():
            with angle_lock:
                angle_deg = target_angle[0]
            message = control_type()
            stamp = node.get_clock().now().to_msg()
            message.stamp = stamp
            message.lateral.stamp = stamp
            message.longitudinal.stamp = stamp
            message.lateral.steering_tire_angle = float(math.radians(angle_deg))
            message.longitudinal.velocity = 0.0
            publisher.publish(message)

            import rclpy

            rclpy.spin_once(node, timeout_sec=0.0)
            next_publish += period
            delay = next_publish - time.monotonic()
            if delay > 0:
                stop_event.wait(delay)
            else:
                next_publish = time.monotonic()
    except BaseException as error:  # surfaced in the interactive/main thread
        failures.append(error)
        stop_event.set()


def _print_status(mapper: CamelCommandMapper, angle_deg: float) -> None:
    mapped = mapper.map_command(0.0, math.radians(angle_deg))
    direction = "LEFT" if angle_deg > 0 else "RIGHT" if angle_deg < 0 else "CENTER"
    print(
        f"[TARGET] {direction}: Autoware={angle_deg:+.3f} deg, "
        f"velocity=0.000 m/s => CAMEL linear={mapped.linear_command:+d}, "
        f"angular={mapped.angular_command:+d}"
    )


def _preview(mapper: CamelCommandMapper, max_angle_deg: float) -> None:
    print("CAMEL steering calibration dry run (no ROS, serial, or actuation)")
    samples = sorted({0.0, 5.0, 10.0, max_angle_deg})
    for magnitude in samples:
        signed_values = (0.0,) if magnitude == 0.0 else (magnitude, -magnitude)
        for angle in signed_values:
            _print_status(mapper, angle)


def run_calibration(args, base_config: dict[str, object]) -> int:
    if not args.confirm_raised:
        raise SteeringCalibrationError(
            "refusing actuation: rerun with --confirm-raised after the vehicle is secured on stands"
        )
    if not sys.stdin.isatty():
        raise SteeringCalibrationError("interactive calibration requires a terminal (TTY)")

    port = args.port or os.environ.get("MMRHP_V2R_PORT")
    if not port:
        port = str(_section(base_config, "serial_config").get("port", "/dev/ttyUSB0"))
    if not Path(port).exists():
        raise SteeringCalibrationError(f"Mega serial port does not exist: {port}")

    session_name = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    session_dir = (
        args.output_dir.resolve()
        if args.output_dir
        else SYS_DIR
        / "logs"
        / "camel_steering_calibration"
        / f"{session_name}_{os.getpid()}"
    )
    session_dir.mkdir(parents=True, exist_ok=False)
    record_path = session_dir / "steering_measurements.csv"
    console_path = session_dir / "v2r_console.log"
    safe_config = build_safe_steering_config(
        base_config, port=port, log_dir=session_dir
    )
    mapper = CamelCommandMapper.from_config(_section(safe_config, "camel_v2"))

    print("\n========== CAMEL interactive steering calibration ==========")
    print(f"Mega port: {port}")
    print(f"Safety limit: +/-{args.max_angle:g} deg")
    print(f"Records: {record_path}")
    print("Production YAML is unchanged; longitudinal velocity is locked to zero.")
    print("Cut vehicle power immediately on wrong direction, binding, or abnormal noise.")
    print("=============================================================\n")

    with tempfile.TemporaryDirectory(prefix="mmrhp-camel-steering-cal-") as temp_dir:
        config_path = Path(temp_dir) / "steering_calibration_config.yaml"
        config_path.write_text(
            yaml.safe_dump(safe_config, sort_keys=False), encoding="utf-8"
        )

        import rclpy
        from autoware_control_msgs.msg import Control
        from rclpy.signals import SignalHandlerOptions

        rclpy.init(args=None, signal_handler_options=SignalHandlerOptions.NO)
        node = rclpy.create_node("camel_v2_steering_calibration")
        process: subprocess.Popen | None = None
        publisher = None
        publish_thread: threading.Thread | None = None
        console_handle = None
        exit_event = threading.Event()
        publisher_stop_event = threading.Event()
        angle_lock = threading.Lock()
        target_angle = [0.0]
        publish_failures: list[BaseException] = []
        previous_handlers = {}

        def request_stop(_signum, _frame):
            # Keep the publisher alive until finally has sent the center burst.
            exit_event.set()

        for signum in (signal.SIGINT, signal.SIGTERM):
            previous_handlers[signum] = signal.getsignal(signum)
            signal.signal(signum, request_stop)

        try:
            existing = _existing_control_publishers(node)
            if existing:
                raise SteeringCalibrationError(
                    "control topic already has publisher(s): " + ", ".join(existing)
                )
            node_names = {
                name for name, _namespace in node.get_node_names_and_namespaces()
            }
            if "camel_v2_control_publisher" in node_names:
                raise SteeringCalibrationError(
                    "another camel_v2_control_publisher is active"
                )

            environment = os.environ.copy()
            environment["MMRHP_CAMEL_V2_CONFIG"] = str(config_path)
            environment["MMRHP_V2R_PORT"] = port
            environment["MMRHP_V2R_LAUNCH_LOG_DIR"] = str(
                session_dir / "launcher"
            )
            console_handle = console_path.open("w", encoding="utf-8")
            process = subprocess.Popen(
                [str(V2R_LAUNCHER), "camel_v2"],
                env=environment,
                start_new_session=True,
                stdout=console_handle,
                stderr=subprocess.STDOUT,
            )
            publisher = node.create_publisher(Control, CONTROL_TOPIC, 10)
            _wait_for_v2r_subscription(node, process)

            publish_thread = threading.Thread(
                target=_publish_loop,
                kwargs={
                    "node": node,
                    "publisher": publisher,
                    "control_type": Control,
                    "angle_lock": angle_lock,
                    "target_angle": target_angle,
                    "stop_event": publisher_stop_event,
                    "failures": publish_failures,
                },
                name="steering-calibration-publisher",
                daemon=True,
            )
            publish_thread.start()
            print("[ARMING] Publishing neutral for 1 second...")
            time.sleep(1.0)
            if process.poll() is not None:
                raise SteeringCalibrationError(
                    f"V2R exited during startup (status={process.returncode}); see {console_path}"
                )

            print("[READY] Enter a target angle. Wait for motion to settle before measuring.")
            print_help(args.max_angle)
            _print_status(mapper, 0.0)
            _append_record(
                record_path,
                event="START_CENTER",
                target_angle_deg=0.0,
                mapped_angular_command=0,
            )

            prompt_needed = True
            while not exit_event.is_set():
                if process.poll() is not None:
                    raise SteeringCalibrationError(
                        f"V2R exited (status={process.returncode}); see {console_path}"
                    )
                if publish_failures:
                    raise SteeringCalibrationError(
                        f"publisher failed: {publish_failures[0]}"
                    )
                if prompt_needed:
                    print("steer> ", end="", flush=True)
                    prompt_needed = False
                readable, _, _ = select.select([sys.stdin], [], [], 0.2)
                if not readable:
                    continue
                line = sys.stdin.readline()
                if line == "":
                    exit_event.set()
                    break
                prompt_needed = True
                try:
                    command = parse_operator_command(line, args.max_angle)
                except SteeringCalibrationError as error:
                    print(f"[INPUT ERROR] {error}")
                    continue

                if command.kind == "noop":
                    continue
                if command.kind == "help":
                    print_help(args.max_angle)
                    continue
                if command.kind == "quit":
                    print("[STOP] Centering before shutdown...")
                    break
                if command.kind == "show":
                    with angle_lock:
                        current_angle = target_angle[0]
                    _print_status(mapper, current_angle)
                    continue
                if command.kind == "set":
                    assert command.angle_deg is not None
                    with angle_lock:
                        target_angle[0] = command.angle_deg
                    mapped = mapper.map_command(
                        0.0, math.radians(command.angle_deg)
                    )
                    _append_record(
                        record_path,
                        event="SET_TARGET",
                        target_angle_deg=command.angle_deg,
                        mapped_angular_command=mapped.angular_command,
                    )
                    _print_status(mapper, command.angle_deg)
                    print("[MEASURE] Wait at least 1 second, then measure both front wheels.")
                    continue
                if command.kind == "measure":
                    with angle_lock:
                        current_angle = target_angle[0]
                    mapped = mapper.map_command(0.0, math.radians(current_angle))
                    _append_record(
                        record_path,
                        event="MEASUREMENT",
                        target_angle_deg=current_angle,
                        mapped_angular_command=mapped.angular_command,
                        left_wheel_deg=command.left_wheel_deg,
                        right_wheel_deg=command.right_wheel_deg,
                    )
                    print(
                        f"[RECORDED] target={current_angle:+.3f} deg, "
                        f"CAMEL={mapped.angular_command:+d}, "
                        f"left wheel={command.left_wheel_deg:+.3f} deg, "
                        f"right wheel={command.right_wheel_deg:+.3f} deg"
                    )

        finally:
            if publish_thread is not None and publish_thread.is_alive():
                with angle_lock:
                    target_angle[0] = 0.0
                try:
                    time.sleep(1.0)
                except KeyboardInterrupt:
                    pass
            publisher_stop_event.set()
            if publish_thread is not None:
                publish_thread.join(timeout=2.0)
            if process is not None:
                _stop_v2r(process)
            if publisher is not None:
                node.destroy_publisher(publisher)
            node.destroy_node()
            if rclpy.ok():
                rclpy.shutdown()
            if console_handle is not None:
                console_handle.close()
            for signum, handler in previous_handlers.items():
                signal.signal(signum, handler)

    print(f"[DONE] Steering centered. Measurements: {record_path}")
    print(f"[DONE] V2R console log: {console_path}")
    return 0


def parse_args(argv: Sequence[str] | None = None):
    parser = argparse.ArgumentParser(
        description="Interactively calibrate CAMEL steering through the Autoware control topic"
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument(
        "--port",
        help="Mega serial device; defaults to MMRHP_V2R_PORT or YAML serial_config.port",
    )
    parser.add_argument(
        "--max-angle",
        type=float,
        default=DEFAULT_MAX_ANGLE_DEG,
        help="absolute input safety limit in degrees; default 15, hard maximum 25",
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--confirm-raised",
        action="store_true",
        help="required acknowledgement that the vehicle is secured on stands",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="show representative mappings without ROS, serial, or actuation",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        args.max_angle = validate_max_angle(args.max_angle)
        base_config = load_yaml_config(args.config)
        preview_port = (
            args.port
            or os.environ.get("MMRHP_V2R_PORT")
            or str(_section(base_config, "serial_config").get("port", "/dev/ttyUSB0"))
        )
        preview_config = build_safe_steering_config(
            base_config,
            port=preview_port,
            log_dir=Path(tempfile.gettempdir()) / "mmrhp-camel-steering-preview",
        )
        mapper = CamelCommandMapper.from_config(_section(preview_config, "camel_v2"))
        if args.dry_run:
            _preview(mapper, args.max_angle)
            print("DRY RUN PASS: production configuration was not modified.")
            return 0
        return run_calibration(args, base_config)
    except (SteeringCalibrationError, OSError, ValueError) as error:
        print(f"[FAIL] {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
