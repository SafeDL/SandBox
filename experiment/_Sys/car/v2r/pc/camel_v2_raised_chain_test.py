#!/usr/bin/env python3
"""One-run raised-vehicle test for the Autoware-output-to-CAMEL chain.

The test intentionally starts at Autoware's output topic.  It does not start
Autoware, localization, CARLA, or pub-coor, so a stationary raised vehicle
cannot make a live controller wind up.  A temporary configuration enables
actuation with a low linear-command cap and leaves the checked-in production
configuration unchanged.
"""

from __future__ import annotations

import argparse
import copy
import csv
from dataclasses import dataclass
import datetime
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
from typing import Mapping, Sequence

import yaml

from camel_v2_mapping import CamelCommandMapper, MappedCommand


SCRIPT_DIR = Path(__file__).resolve().parent
SYS_DIR = SCRIPT_DIR.parents[2]
DEFAULT_CONFIG_PATH = SCRIPT_DIR / "config" / "v2r_latency_config.yaml"
V2R_LAUNCHER = SYS_DIR / "run_v2r.sh"
CONTROL_TOPIC = "/control/command/control_cmd"
PUBLISH_RATE_HZ = 20.0


@dataclass(frozen=True)
class RaisedTestStep:
    name: str
    label: str
    duration_s: float
    velocity_mps: float
    steering_deg: float
    expected_motion: str


TEST_STEPS = (
    RaisedTestStep("startup_neutral", "启动中立", 3.0, 0.0, 0.0, "回中、驱动轮静止"),
    RaisedTestStep("left", "左转", 2.0, 0.0, 5.0, "前轮向左"),
    RaisedTestStep("center_after_left", "左转后回中", 1.0, 0.0, 0.0, "前轮回中"),
    RaisedTestStep("right", "右转", 2.0, 0.0, -5.0, "前轮向右"),
    RaisedTestStep("center_after_right", "右转后回中", 1.0, 0.0, 0.0, "前轮回中"),
    RaisedTestStep("forward", "低速前进", 2.0, 0.14, 0.0, "驱动轮向前"),
    RaisedTestStep("coast_after_forward", "前进后回零", 1.0, 0.0, 0.0, "驱动轮 COAST"),
    RaisedTestStep("reverse", "低速后退", 2.0, -0.14, 0.0, "驱动轮向后"),
    RaisedTestStep("coast_after_reverse", "后退后回零", 1.0, 0.0, 0.0, "驱动轮 COAST"),
    RaisedTestStep(
        "forward_left", "低速前进并左转", 2.0, 0.14, 5.0, "向前转动且前轮向左"
    ),
    RaisedTestStep("final_neutral", "最终中立", 3.0, 0.0, 0.0, "回中、驱动轮 COAST"),
)


class RaisedChainTestError(RuntimeError):
    """Raised-chain test cannot safely continue."""


def load_yaml_config(path: Path) -> dict[str, object]:
    with path.resolve().open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise RaisedChainTestError("configuration root must be a mapping")
    return config


def _section(config: dict[str, object], name: str) -> dict[str, object]:
    value = config.get(name)
    if not isinstance(value, dict):
        raise RaisedChainTestError(f"configuration section '{name}' must be a mapping")
    return value


def build_safe_test_config(
    base_config: Mapping[str, object],
    *,
    port: str,
    log_dir: Path,
    max_linear_command: int = 100,
) -> dict[str, object]:
    if not 51 <= max_linear_command <= 100:
        raise RaisedChainTestError(
            "raised test max_linear_command must stay in 51..100"
        )
    config = copy.deepcopy(dict(base_config))
    logging_config = _section(config, "logging")
    ros2_config = _section(config, "ros2")
    serial_config = _section(config, "serial_config")
    camel_config = _section(config, "camel_v2")
    manual_config = _section(config, "manual_control")
    latency_config = _section(config, "v2r_latency")
    speed_config = _section(camel_config, "speed")

    logging_config["log_dir"] = str(log_dir.resolve())
    ros2_config["control_topic"] = CONTROL_TOPIC
    ros2_config["control_message_type"] = "auto"
    serial_config["port"] = port
    camel_config["actuation_enabled"] = True
    camel_config["default_gear_position_b"] = False
    # The raised test does not need to move S1.  This avoids an unrelated
    # physical action while the drive direction and steering are inspected.
    camel_config["synchronize_default_gear_on_startup"] = False
    camel_config["default_light_on"] = False
    speed_config["max_linear_command"] = max_linear_command
    manual_config["enable_keyboard"] = False
    latency_config.update(
        {
            "delay_mode": "none",
            "delay_ms": 0,
            "drop_prob": 0.0,
            "jitter_ms": 0.0,
        }
    )
    return config


def validate_test_mapping(
    mapper: CamelCommandMapper,
    steps: Sequence[RaisedTestStep] = TEST_STEPS,
) -> None:
    expected_by_name = {
        step.name: mapper.map_command(
            step.velocity_mps, math.radians(step.steering_deg)
        )
        for step in steps
    }
    if expected_by_name["startup_neutral"] != MappedCommand(0, 0):
        raise RaisedChainTestError("neutral input does not map to neutral output")
    if expected_by_name["left"].angular_command >= 0:
        raise RaisedChainTestError(
            "positive Autoware steering does not map to CAMEL left-negative"
        )
    if expected_by_name["right"].angular_command <= 0:
        raise RaisedChainTestError(
            "negative Autoware steering does not map to CAMEL right-positive"
        )
    forward = expected_by_name["forward"].linear_command
    reverse = expected_by_name["reverse"].linear_command
    if not 50 < forward <= 100:
        raise RaisedChainTestError(
            f"0.14 m/s maps to linear={forward}; expected an active command in 51..100"
        )
    if not -100 <= reverse < -50:
        raise RaisedChainTestError(
            f"-0.14 m/s maps to linear={reverse}; expected an active command in -100..-51"
        )


def print_test_sequence(
    mapper: CamelCommandMapper,
    steps: Sequence[RaisedTestStep] = TEST_STEPS,
) -> None:
    print("\n========== CAMEL 架车单次链路测试 ==========")
    print("Autoware 不启动；测试入口为 /control/command/control_cmd")
    print("生产配置不修改；测试使用临时 actuation_enabled=true 配置")
    print("---------------------------------------------")
    for index, step in enumerate(steps, start=1):
        mapped = mapper.map_command(step.velocity_mps, math.radians(step.steering_deg))
        print(
            f"{index:02d}. {step.label:<12} {step.duration_s:>4.1f}s  "
            f"v={step.velocity_mps:+.2f}m/s steer={step.steering_deg:+.1f}deg  "
            f"=> linear={mapped.linear_command:+d} "
            f"angular={mapped.angular_command:+d}  [{step.expected_motion}]"
        )
    print("---------------------------------------------")
    print(f"总序列时长: {sum(step.duration_s for step in steps):.1f}s")
    print("=============================================\n")


def _row_float(row: Mapping[str, str], key: str) -> float | None:
    value = row.get(key, "")
    if value in (None, ""):
        return None
    try:
        return float(value)
    except ValueError:
        return None


def _row_int(row: Mapping[str, str], key: str) -> int | None:
    value = row.get(key, "")
    if value in (None, ""):
        return None
    try:
        return int(value)
    except ValueError:
        return None


def _matches_target(row: Mapping[str, str], step: RaisedTestStep) -> bool:
    speed = _row_float(row, "speed")
    steering = _row_float(row, "steering_angle")
    return (
        speed is not None
        and steering is not None
        and math.isclose(speed, step.velocity_mps, abs_tol=0.002)
        and math.isclose(steering, step.steering_deg, abs_tol=0.05)
    )


def analyze_rows(
    rows: Sequence[Mapping[str, str]],
    mapper: CamelCommandMapper,
    steps: Sequence[RaisedTestStep] = TEST_STEPS,
) -> list[str]:
    failures: list[str] = []
    unique_targets: dict[tuple[float, float], RaisedTestStep] = {}
    for step in steps:
        unique_targets.setdefault((step.velocity_mps, step.steering_deg), step)

    for step in unique_targets.values():
        expected = mapper.map_command(
            step.velocity_mps, math.radians(step.steering_deg)
        )
        for event_type in (
            "AUTOWARE_CMD_RX",
            "V2R_TARGET_APPLIED",
            "CMD_SENT",
            "MEGA_NRF_ACK",
        ):
            candidates = [
                row
                for row in rows
                if row.get("event_type") == event_type and _matches_target(row, step)
            ]
            exact = [
                row
                for row in candidates
                if _row_int(row, "linear_command") == expected.linear_command
                and _row_int(row, "angular_command") == expected.angular_command
            ]
            if not exact:
                failures.append(
                    f"{step.label}: {event_type} 未出现期望映射 "
                    f"linear={expected.linear_command}, angular={expected.angular_command}"
                )

    failed_events = [
        row for row in rows if row.get("event_type") in {"MEGA_NRF_FAIL", "CMD_FAILED"}
    ]
    if failed_events:
        failures.append(f"发现 {len(failed_events)} 条 Mega/RF 发送失败事件")

    sent_sequences = {
        row.get("sequence_id", "")
        for row in rows
        if row.get("event_type") == "CMD_SENT" and row.get("sequence_id")
    }
    ack_sequences = {
        row.get("sequence_id", "")
        for row in rows
        if row.get("event_type") == "MEGA_NRF_ACK" and row.get("sequence_id")
    }
    if not sent_sequences:
        failures.append("日志中没有 CMD_SENT")
    else:
        ack_ratio = len(sent_sequences & ack_sequences) / len(sent_sequences)
        if ack_ratio < 0.95:
            failures.append(f"发送/ACK sequence 匹配率仅 {ack_ratio:.1%}，低于 95%")
    return failures


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _publish_step(node, publisher, control_type, step: RaisedTestStep, stop) -> None:
    period = 1.0 / PUBLISH_RATE_HZ
    deadline = time.monotonic() + step.duration_s
    next_publish = time.monotonic()
    while time.monotonic() < deadline:
        if stop():
            raise KeyboardInterrupt
        message = control_type()
        stamp = node.get_clock().now().to_msg()
        message.stamp = stamp
        message.lateral.stamp = stamp
        message.longitudinal.stamp = stamp
        message.lateral.steering_tire_angle = float(math.radians(step.steering_deg))
        message.longitudinal.velocity = float(step.velocity_mps)
        publisher.publish(message)
        import rclpy

        rclpy.spin_once(node, timeout_sec=0.0)
        next_publish += period
        delay = next_publish - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        else:
            next_publish = time.monotonic()


def _existing_control_publishers(node) -> list[str]:
    import rclpy

    deadline = time.monotonic() + 1.0
    publishers = []
    while time.monotonic() < deadline:
        rclpy.spin_once(node, timeout_sec=0.1)
        publishers = node.get_publishers_info_by_topic(CONTROL_TOPIC)
    return [
        f"{info.node_namespace.rstrip('/')}/{info.node_name}".replace("//", "/")
        for info in publishers
    ]


def _stop_v2r(process: subprocess.Popen) -> None:
    if process.poll() is not None:
        return
    process.send_signal(signal.SIGINT)
    try:
        process.wait(timeout=8.0)
        return
    except subprocess.TimeoutExpired:
        process.terminate()
    try:
        process.wait(timeout=3.0)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=2.0)


def _wait_for_v2r_subscription(node, process, timeout_s: float = 12.0) -> None:
    import rclpy

    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RaisedChainTestError(
                f"V2R exited before subscribing (status={process.returncode})"
            )
        rclpy.spin_once(node, timeout_sec=0.1)
        subscriptions = node.get_subscriptions_info_by_topic(CONTROL_TOPIC)
        if any(
            info.node_name == "camel_v2_control_publisher" for info in subscriptions
        ):
            return
    raise RaisedChainTestError(
        f"V2R did not subscribe to {CONTROL_TOPIC} within {timeout_s:.0f}s"
    )


def _latest_transceiver_log(log_dir: Path) -> Path:
    logs = sorted(
        log_dir.glob("transceiver_latency_*.csv"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    if not logs:
        raise RaisedChainTestError(f"no transceiver CSV was produced in {log_dir}")
    return logs[0]


def run_hardware_test(args, base_config: dict[str, object]) -> int:
    if not args.confirm_raised:
        raise RaisedChainTestError(
            "refusing actuation: rerun with --confirm-raised after the vehicle is secured on stands"
        )
    port = args.port or os.environ.get("MMRHP_V2R_PORT")
    if not port:
        port = str(_section(base_config, "serial_config").get("port", "/dev/ttyUSB0"))
    if not Path(port).exists():
        raise RaisedChainTestError(f"Mega serial port does not exist: {port}")

    session_name = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    session_dir = (
        args.output_dir.resolve()
        if args.output_dir
        else SYS_DIR / "logs" / "camel_raised_tests" / f"{session_name}_{os.getpid()}"
    )
    session_dir.mkdir(parents=True, exist_ok=False)
    safe_config = build_safe_test_config(
        base_config,
        port=port,
        log_dir=session_dir,
        max_linear_command=args.max_linear_command,
    )
    mapper = CamelCommandMapper.from_config(_section(safe_config, "camel_v2"))
    validate_test_mapping(mapper)
    print_test_sequence(mapper)
    print(f"Mega port: {port}")
    print(f"Test records: {session_dir}")
    print("如出现任何方向错误、异响或异常电流，立即切断车辆动力。\n")

    with tempfile.TemporaryDirectory(prefix="mmrhp-camel-raised-") as temp_dir:
        config_path = Path(temp_dir) / "raised_chain_config.yaml"
        config_path.write_text(
            yaml.safe_dump(safe_config, sort_keys=False), encoding="utf-8"
        )

        import rclpy
        from rclpy.signals import SignalHandlerOptions
        from autoware_control_msgs.msg import Control

        rclpy.init(args=None, signal_handler_options=SignalHandlerOptions.NO)
        node = rclpy.create_node("camel_v2_raised_chain_test")
        process: subprocess.Popen | None = None
        publisher = None
        interrupted = False
        stop_requested = False
        previous_handlers = {}

        def request_stop(_signum, _frame):
            nonlocal stop_requested
            stop_requested = True

        for signum in (signal.SIGINT, signal.SIGTERM):
            previous_handlers[signum] = signal.getsignal(signum)
            signal.signal(signum, request_stop)

        try:
            existing = _existing_control_publishers(node)
            if existing:
                raise RaisedChainTestError(
                    "control topic already has publisher(s): " + ", ".join(existing)
                )
            node_names = {
                name for name, _namespace in node.get_node_names_and_namespaces()
            }
            if "camel_v2_control_publisher" in node_names:
                raise RaisedChainTestError(
                    "another camel_v2_control_publisher is active"
                )

            environment = os.environ.copy()
            environment["MMRHP_CAMEL_V2_CONFIG"] = str(config_path)
            environment["MMRHP_V2R_PORT"] = port
            environment["MMRHP_V2R_LAUNCH_LOG_DIR"] = str(session_dir / "launcher")
            process = subprocess.Popen(
                [str(V2R_LAUNCHER), "camel_v2"],
                env=environment,
                start_new_session=True,
            )
            publisher = node.create_publisher(Control, CONTROL_TOPIC, 10)
            _wait_for_v2r_subscription(node, process)
            print("[READY] V2R 已订阅；开始20秒自动序列。")

            for index, step in enumerate(TEST_STEPS, start=1):
                if process.poll() is not None:
                    raise RaisedChainTestError(
                        f"V2R exited during test (status={process.returncode})"
                    )
                mapped = mapper.map_command(
                    step.velocity_mps, math.radians(step.steering_deg)
                )
                print(
                    f"[STEP {index:02d}/{len(TEST_STEPS):02d}] {step.label}: "
                    f"linear={mapped.linear_command:+d}, "
                    f"angular={mapped.angular_command:+d}; "
                    f"观察：{step.expected_motion}",
                    flush=True,
                )
                _publish_step(
                    node,
                    publisher,
                    Control,
                    step,
                    lambda: stop_requested,
                )
        except KeyboardInterrupt:
            interrupted = True
            print("\n[STOP] 收到中断，立即发布中立。")
        finally:
            if publisher is not None and process is not None and process.poll() is None:
                emergency_neutral = RaisedTestStep(
                    "emergency_neutral", "异常/结束中立", 1.0, 0.0, 0.0, "安全中立"
                )
                try:
                    _publish_step(
                        node,
                        publisher,
                        Control,
                        emergency_neutral,
                        lambda: False,
                    )
                except Exception as error:
                    print(f"[WARN] 中立发布遇到错误: {error}", file=sys.stderr)
            if process is not None:
                _stop_v2r(process)
            if publisher is not None:
                node.destroy_publisher(publisher)
            node.destroy_node()
            if rclpy.ok():
                rclpy.shutdown()
            for signum, handler in previous_handlers.items():
                signal.signal(signum, handler)

    if interrupted:
        print(f"[ABORTED] 测试已安全中止；记录保存在 {session_dir}")
        return 130

    transceiver_log = _latest_transceiver_log(session_dir)
    failures = analyze_rows(read_csv_rows(transceiver_log), mapper)
    physical_passed: bool | None = None
    if not args.no_physical_prompt and sys.stdin.isatty():
        answer = input(
            "是否依次观察到左、回中、右、前进、COAST、后退、前进左转、最终中立？[y/N] "
        )
        physical_passed = answer.strip().lower() in {"y", "yes"}

    report_lines = [
        f"session={session_dir}",
        f"transceiver_log={transceiver_log}",
        f"software_result={'PASS' if not failures else 'FAIL'}",
        "physical_result="
        + (
            "PASS"
            if physical_passed is True
            else "FAIL"
            if physical_passed is False
            else "UNVERIFIED"
        ),
    ]
    report_lines.extend(f"failure={failure}" for failure in failures)
    report_path = session_dir / "raised_chain_result.txt"
    report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    if failures:
        print("\n[FAIL] 软件链路/映射检查失败：")
        for failure in failures:
            print(f"  - {failure}")
        print(f"报告：{report_path}")
        return 1
    if physical_passed is False:
        print(f"\n[FAIL] 物理执行观察未通过。报告：{report_path}")
        return 2
    if physical_passed is None:
        print("\n[PASS] 软件链路、映射和RF ACK通过；物理执行尚未人工确认。")
        print(f"报告：{report_path}")
        return 0
    print("\n[PASS] 链路、映射、RF接收和架车物理执行全部通过。")
    print(f"报告：{report_path}")
    return 0


def parse_args(argv: Sequence[str] | None = None):
    parser = argparse.ArgumentParser(
        description="Run one deterministic raised-vehicle CAMEL chain test"
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument(
        "--port",
        help="Mega serial device; defaults to MMRHP_V2R_PORT or YAML serial_config.port",
    )
    parser.add_argument(
        "--max-linear-command",
        type=int,
        default=100,
        help="temporary raised-test cap; only 51..100 is accepted",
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
        help="print the derived safe configuration and sequence without ROS or hardware",
    )
    parser.add_argument(
        "--no-physical-prompt",
        action="store_true",
        help="do not ask for the final human physical-observation result",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        base_config = load_yaml_config(args.config)
        preview_dir = Path(tempfile.gettempdir()) / "mmrhp-camel-raised-preview"
        preview_port = (
            args.port
            or os.environ.get("MMRHP_V2R_PORT")
            or str(_section(base_config, "serial_config").get("port", "/dev/ttyUSB0"))
        )
        preview_config = build_safe_test_config(
            base_config,
            port=preview_port,
            log_dir=preview_dir,
            max_linear_command=args.max_linear_command,
        )
        preview_mapper = CamelCommandMapper.from_config(
            _section(preview_config, "camel_v2")
        )
        validate_test_mapping(preview_mapper)
        if args.dry_run:
            print_test_sequence(preview_mapper)
            print("DRY RUN PASS: 未启动ROS、未打开串口、未修改生产配置。")
            return 0
        return run_hardware_test(args, base_config)
    except (RaisedChainTestError, OSError, ValueError) as error:
        print(f"[FAIL] {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
