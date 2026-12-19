#!/usr/bin/env python3
"""ROS 2 V2R adapter for the CAMEL V2 vehicle controller.

The node keeps the MMRHP V2R delay/logging boundary, but replaces the legacy
10-byte vehicle payload with CAMEL's 15-byte RF frame. Autoware callbacks update
a target state; an independent heartbeat continuously sends the active state so
the RF-NANO arming and link-timeout safety contract remains valid.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
import datetime
import logging
import math
import os
from pathlib import Path
import random
import threading
import time
from typing import Any, Mapping, Optional

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
try:
    from autoware_control_msgs.msg import Control as NewAutowareControlCommand
except ImportError:
    NewAutowareControlCommand = None
try:
    from autoware_auto_control_msgs.msg import (
        AckermannControlCommand as LegacyAutowareControlCommand,
    )
except ImportError:
    LegacyAutowareControlCommand = None
from rosgraph_msgs.msg import Clock
import serial
import yaml

from camel_v2_mapping import CamelCommandMapper, CommandSlewLimiter, MappedCommand
from camel_v2_protocol import (
    ARDUINO_TO_PC_RES,
    HDR_STATUS_REP,
    NRF_FAIL_FLAG,
    CamelProtocolError,
    build_control_flags,
    build_control_frame,
    build_mega_serial_frame,
    parse_mega_latency_response,
    xor_checksum,
)
from camel_v2_runtime import DelayedTargetQueue, extract_autoware_command


SCRIPT_DIR = Path(__file__).resolve().parent
V2R_DIR = SCRIPT_DIR.parent
SYS_DIR = SCRIPT_DIR.parents[2]
DEFAULT_CONFIG_PATH = SCRIPT_DIR / "config" / "v2r_latency_config.yaml"


@dataclass(frozen=True)
class ControlTarget:
    target_sequence: int
    source: str
    target_velocity_mps: float
    steering_tire_angle_rad: float
    mapped: MappedCommand
    received_perf_time: float
    received_wall_time: float


def neutral_target(source: str = "neutral") -> ControlTarget:
    return ControlTarget(
        target_sequence=0,
        source=source,
        target_velocity_mps=0.0,
        steering_tire_angle_rad=0.0,
        mapped=MappedCommand(0, 0),
        received_perf_time=time.perf_counter(),
        received_wall_time=time.time(),
    )


class CsvTimingLogger:
    """Write legacy-compatible V2R CSV columns plus CAMEL command context."""

    TRANSCEIVER_COLUMNS = [
        "event_type",
        "sequence_id",
        "pc_time",
        "wall_time",
        "ros_time",
        "arduino_time",
        "delay_ms",
        "nrf_latency_us",
        "steering_angle",
        "speed",
        "trumpet_on",
        "e2e_latency_ms",
        "serial_latency_ms",
        "linear_command",
        "angular_command",
        "gear_position_b",
        "light_on",
        "reason",
    ]
    TIMING_COLUMNS = [
        "timestamp",
        "event_type",
        "pc_time",
        "arduino_time",
        "delay_ms",
        "steering_angle",
        "speed",
        "mapped_steering",
        "mapped_speed",
        "reason",
    ]

    def __init__(self, log_dir: Path):
        log_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        self.transceiver_csv_file = log_dir / f"transceiver_latency_{timestamp}.csv"
        self.timing_csv_file = log_dir / f"timing_log_{timestamp}.csv"
        self.wall_anchor = time.time()
        self.perf_anchor = time.perf_counter()
        self.ros_anchor: Optional[float] = None
        self._lock = threading.Lock()
        with self.transceiver_csv_file.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=self.TRANSCEIVER_COLUMNS)
            writer.writeheader()
            writer.writerow(
                {
                    "event_type": "#meta",
                    "pc_time": f"{self.perf_anchor:.6f}",
                    "wall_time": f"{self.wall_anchor:.6f}",
                }
            )
        with self.timing_csv_file.open("w", newline="", encoding="utf-8") as handle:
            csv.DictWriter(handle, fieldnames=self.TIMING_COLUMNS).writeheader()

    def set_ros_anchor(self, ros_time_now: float) -> None:
        with self._lock:
            self.ros_anchor = float(ros_time_now)
            self.wall_anchor = time.time()
            self.perf_anchor = time.perf_counter()
            with self.transceiver_csv_file.open(
                "a", newline="", encoding="utf-8"
            ) as handle:
                writer = csv.DictWriter(handle, fieldnames=self.TRANSCEIVER_COLUMNS)
                writer.writerow(
                    {
                        "event_type": "#meta",
                        "pc_time": f"{self.perf_anchor:.6f}",
                        "wall_time": f"{self.wall_anchor:.6f}",
                        "ros_time": f"{self.ros_anchor:.9f}",
                        "reason": "ros_clock_anchor",
                    }
                )

    def _estimate_ros_time(self, wall_time: float) -> Optional[float]:
        if self.ros_anchor is None:
            return None
        return self.ros_anchor + (wall_time - self.wall_anchor)

    def log_transceiver(
        self,
        event_type: str,
        *,
        sequence_id: Optional[int] = None,
        pc_time: Optional[float] = None,
        wall_time: Optional[float] = None,
        delay_ms: Optional[float] = None,
        nrf_latency_us: Optional[int] = None,
        steering_angle_deg: Optional[float] = None,
        speed_mps: Optional[float] = None,
        horn_on: Optional[bool] = None,
        e2e_latency_ms: Optional[float] = None,
        serial_latency_ms: Optional[float] = None,
        linear_command: Optional[int] = None,
        angular_command: Optional[int] = None,
        gear_position_b: Optional[bool] = None,
        light_on: Optional[bool] = None,
        reason: str = "",
    ) -> None:
        now_wall = time.time() if wall_time is None else wall_time
        now_pc = time.perf_counter() if pc_time is None else pc_time
        ros_time = self._estimate_ros_time(now_wall)
        row = {
            "event_type": event_type,
            "sequence_id": "" if sequence_id is None else sequence_id,
            "pc_time": f"{now_pc:.6f}",
            "wall_time": f"{now_wall:.6f}",
            "ros_time": "" if ros_time is None else f"{ros_time:.9f}",
            "arduino_time": "",
            "delay_ms": "" if delay_ms is None else f"{delay_ms:.3f}",
            "nrf_latency_us": "" if nrf_latency_us is None else nrf_latency_us,
            "steering_angle": (
                "" if steering_angle_deg is None else f"{steering_angle_deg:.6f}"
            ),
            "speed": "" if speed_mps is None else f"{speed_mps:.6f}",
            "trumpet_on": "" if horn_on is None else int(horn_on),
            "e2e_latency_ms": (
                "" if e2e_latency_ms is None else f"{e2e_latency_ms:.3f}"
            ),
            "serial_latency_ms": (
                "" if serial_latency_ms is None else f"{serial_latency_ms:.3f}"
            ),
            "linear_command": "" if linear_command is None else linear_command,
            "angular_command": "" if angular_command is None else angular_command,
            "gear_position_b": (
                "" if gear_position_b is None else int(gear_position_b)
            ),
            "light_on": "" if light_on is None else int(light_on),
            "reason": reason,
        }
        with self._lock:
            with self.transceiver_csv_file.open(
                "a", newline="", encoding="utf-8"
            ) as handle:
                csv.DictWriter(handle, fieldnames=self.TRANSCEIVER_COLUMNS).writerow(row)

    def log_timing(
        self,
        event_type: str,
        *,
        pc_time: Optional[float] = None,
        delay_ms: float = 0.0,
        steering_angle_deg: float = 0.0,
        speed_mps: float = 0.0,
        angular_command: int = 0,
        linear_command: int = 0,
        reason: str = "",
    ) -> None:
        row = {
            "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3],
            "event_type": event_type,
            "pc_time": f"{(time.perf_counter() if pc_time is None else pc_time):.6f}",
            "arduino_time": "",
            "delay_ms": f"{delay_ms:.3f}",
            "steering_angle": f"{steering_angle_deg:.6f}",
            "speed": f"{speed_mps:.6f}",
            "mapped_steering": angular_command,
            "mapped_speed": linear_command,
            "reason": reason,
        }
        with self._lock:
            with self.timing_csv_file.open("a", newline="", encoding="utf-8") as handle:
                csv.DictWriter(handle, fieldnames=self.TIMING_COLUMNS).writerow(row)


class AckTracker:
    def __init__(self, timeout_sec: float):
        self.timeout_sec = timeout_sec
        self._pending: dict[int, dict[str, Any]] = {}
        self._lock = threading.Lock()
        self.total_sent = 0
        self.total_acked = 0
        self.total_nrf_failed = 0
        self.total_serial_timeout = 0

    def add(self, sequence_id: int, context: dict[str, Any]) -> None:
        with self._lock:
            self._pending[sequence_id] = context
            self.total_sent += 1

    def discard(self, sequence_id: int) -> None:
        with self._lock:
            self._pending.pop(sequence_id, None)

    def resolve(self, sequence_id: int, nrf_latency_us: int) -> Optional[dict[str, Any]]:
        with self._lock:
            context = self._pending.pop(sequence_id, None)
            if context is None:
                return None
            if nrf_latency_us == NRF_FAIL_FLAG:
                self.total_nrf_failed += 1
            else:
                self.total_acked += 1
            return context

    def expire(self) -> int:
        now = time.perf_counter()
        with self._lock:
            expired = [
                sequence
                for sequence, context in self._pending.items()
                if now - context["send_perf_time"] > self.timeout_sec
            ]
            for sequence in expired:
                self._pending.pop(sequence, None)
            self.total_serial_timeout += len(expired)
            return len(expired)

    def snapshot(self) -> tuple[int, int, int, int, int]:
        with self._lock:
            return (
                self.total_sent,
                self.total_acked,
                self.total_nrf_failed,
                self.total_serial_timeout,
                len(self._pending),
            )


class CamelV2ControlPublisher(Node):
    MODE_AUTO = "AUTO"
    MODE_MANUAL = "MANUAL"

    def __init__(self) -> None:
        super().__init__("camel_v2_control_publisher")
        self._stop_event = threading.Event()
        self._closed = False
        self._close_lock = threading.Lock()
        self._threads: list[threading.Thread] = []
        self._fatal_error: Optional[str] = None

        self.config_path = Path(
            os.environ.get("MMRHP_CAMEL_V2_CONFIG", str(DEFAULT_CONFIG_PATH))
        ).expanduser().resolve()
        self.config = self._load_config(self.config_path)
        self._setup_logging()

        self.serial_config = self._require_mapping(self.config, "serial_config")
        self.camel_config = self._require_mapping(self.config, "camel_v2")
        self.v2r_config = self._require_mapping(self.config, "v2r_latency")
        self.manual_config = self._require_mapping(self.config, "manual_control")
        ros2_config = self.config.get("ros2", {})
        if not isinstance(ros2_config, Mapping):
            raise ValueError("configuration section 'ros2' must be a mapping")
        self.ros2_config = ros2_config

        self.mapper = CamelCommandMapper.from_config(self.camel_config)
        self.slew_limiter = CommandSlewLimiter.from_config(
            self._require_mapping(self.camel_config, "slew_limits")
        )
        self.actuation_enabled = bool(self.camel_config.get("actuation_enabled", False))
        self.device_id = int(self.camel_config.get("device_id", 1)) & 0xFF

        log_dir_setting = Path(
            str(self._require_mapping(self.config, "logging").get("log_dir", "logs"))
        )
        log_dir = log_dir_setting if log_dir_setting.is_absolute() else SYS_DIR / log_dir_setting
        self.timing_logger = CsvTimingLogger(log_dir.resolve())
        self.logger.info("Timing CSV: %s", self.timing_logger.timing_csv_file)
        self.logger.info("Transceiver CSV: %s", self.timing_logger.transceiver_csv_file)

        self.send_rate_hz = float(self.serial_config.get("send_rate_hz", 50.0))
        if not 1.0 <= self.send_rate_hz <= 100.0:
            raise ValueError("serial_config.send_rate_hz must be in 1..100")
        self.control_watchdog_sec = (
            float(self.serial_config.get("control_watchdog_ms", 500.0)) / 1000.0
        )
        self.startup_neutral_sec = (
            float(self.serial_config.get("startup_neutral_ms", 700.0)) / 1000.0
        )
        self.shutdown_neutral_sec = (
            float(self.serial_config.get("shutdown_neutral_ms", 300.0)) / 1000.0
        )
        self.rf_ack_watchdog_sec = (
            float(self.serial_config.get("rf_ack_watchdog_ms", 750.0)) / 1000.0
        )
        if not 0.0 < self.control_watchdog_sec < 1.0:
            raise ValueError("serial_config.control_watchdog_ms must be in 1..999")
        if not math.isfinite(self.startup_neutral_sec) or self.startup_neutral_sec < 0.5:
            raise ValueError("serial_config.startup_neutral_ms must be at least 500")
        if (
            not math.isfinite(self.shutdown_neutral_sec)
            or self.shutdown_neutral_sec < 0.0
        ):
            raise ValueError("serial_config.shutdown_neutral_ms must be non-negative")
        if not 0.0 < self.rf_ack_watchdog_sec < 1.0:
            raise ValueError("serial_config.rf_ack_watchdog_ms must be in 1..999")
        ack_timeout_sec = float(self.serial_config.get("ack_timeout_sec", 2.0))
        if not math.isfinite(ack_timeout_sec) or ack_timeout_sec <= 0.0:
            raise ValueError("serial_config.ack_timeout_sec must be greater than zero")
        self.ack_tracker = AckTracker(ack_timeout_sec)
        self._link_state_lock = threading.Lock()
        self._first_rf_ack_mono: Optional[float] = None
        self._last_rf_ack_mono: Optional[float] = None

        self._target_lock = threading.RLock()
        self._active_target = neutral_target("startup")
        self._target_sequence = 0
        self._last_ros_command_mono: Optional[float] = None
        self._watchdog_active = False

        self._delay_lock = threading.Lock()
        self._configure_delay_injection()
        self._delay_queue = DelayedTargetQueue(self.queue_policy)

        self._aux_lock = threading.RLock()
        self.gear_position_b = bool(self.camel_config.get("default_gear_position_b", False))
        self.gear_sequence = 0
        self._startup_gear_sync_enabled = bool(
            self.camel_config.get("synchronize_default_gear_on_startup", True)
        )
        self._startup_gear_sync_pending = self._startup_gear_sync_enabled
        self.gear_change_hold_sec = (
            float(self.camel_config.get("gear_change_hold_ms", 500.0)) / 1000.0
        )
        if (
            not math.isfinite(self.gear_change_hold_sec)
            or self.gear_change_hold_sec < 0.35
        ):
            raise ValueError("camel_v2.gear_change_hold_ms must be at least 350")
        self._gear_change_hold_until = 0.0
        self._pending_gear_sequence: Optional[int] = None
        self._acknowledged_gear_sequence = 0
        self._acknowledged_gear_position_b = False
        self.light_on = bool(self.camel_config.get("default_light_on", False))
        self.horn_on = False

        self.mode_lock = threading.RLock()
        self.mode = self.MODE_AUTO
        self._space_stop_active = False
        self.key_state: set[str] = set()
        self.manual_direction = 1
        self.manual_speed_magnitude = 0.0
        self.manual_steering_deg = 0.0
        self._last_manual_target: Optional[tuple[float, float]] = None

        self._serial_write_lock = threading.Lock()
        self._transport_sequence = 0
        self._radio_ok: Optional[bool] = None
        self.ser = self._open_serial()
        try:
            if bool(self.serial_config.get("require_mega_ready", True)):
                self._wait_for_mega_ready(
                    float(self.serial_config.get("ready_timeout_sec", 5.0))
                )
        except Exception:
            self.ser.close()
            raise

        self.clock_subscription = self.create_subscription(
            Clock, "/clock", self._clock_callback, 10
        )
        self._ros_anchor_set = False
        self.control_topic = str(
            self.ros2_config.get(
                "control_topic", "/control/command/control_cmd"
            )
        )
        self.control_subscription = None
        self.control_discovery_timer = None
        self._configure_control_subscription()

        self._start_thread("serial-reader", self._serial_reader_loop)
        self._start_thread("delay-scheduler", self._delay_scheduler_loop)
        self._start_thread("manual-control", self._manual_control_loop)
        self._start_thread("camel-heartbeat", self._heartbeat_loop)
        self._start_thread("ack-stats", self._ack_stats_loop)
        if bool(self.manual_config.get("enable_keyboard", True)):
            self._start_thread(
                "keyboard-listener", self._keyboard_listener_loop, fatal=False
            )

        gate_state = "ENABLED" if self.actuation_enabled else "DISABLED (neutral only)"
        self.logger.warning("CAMEL V2 actuation gate: %s", gate_state)
        self.logger.info(
            "CAMEL heartbeat %.1f Hz; post-ACK neutral %.0f ms; command/RF watchdog %.0f/%.0f ms",
            self.send_rate_hz,
            self.startup_neutral_sec * 1000.0,
            self.control_watchdog_sec * 1000.0,
            self.rf_ack_watchdog_sec * 1000.0,
        )

    @staticmethod
    def _require_mapping(config: Mapping[str, Any], key: str) -> Mapping[str, Any]:
        value = config.get(key)
        if not isinstance(value, Mapping):
            raise ValueError(f"configuration section '{key}' must be a mapping")
        return value

    @staticmethod
    def _load_config(path: Path) -> Mapping[str, Any]:
        if not path.is_file():
            raise FileNotFoundError(f"CAMEL V2 config not found: {path}")
        with path.open("r", encoding="utf-8") as handle:
            config = yaml.safe_load(handle)
        if not isinstance(config, Mapping):
            raise ValueError(f"CAMEL V2 config root must be a mapping: {path}")
        return config

    def _setup_logging(self) -> None:
        config = self._require_mapping(self.config, "logging")
        log_dir_setting = Path(str(config.get("log_dir", "logs")))
        log_dir = log_dir_setting if log_dir_setting.is_absolute() else SYS_DIR / log_dir_setting
        log_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        file_handler = logging.FileHandler(
            log_dir / f"camel_v2_comm_{timestamp}.log", encoding="utf-8"
        )
        file_handler.setLevel(getattr(logging, str(config.get("file_level", "DEBUG")).upper()))
        console_handler = logging.StreamHandler()
        console_handler.setLevel(
            getattr(logging, str(config.get("console_level", "INFO")).upper())
        )
        formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
        file_handler.setFormatter(formatter)
        console_handler.setFormatter(formatter)
        self.logger = logging.getLogger("camel_v2_v2r")
        self.logger.setLevel(logging.DEBUG)
        self.logger.handlers.clear()
        self.logger.addHandler(file_handler)
        self.logger.addHandler(console_handler)
        self.logger.propagate = False

    def _open_serial(self):
        port = os.environ.get(
            "MMRHP_V2R_PORT", str(self.serial_config.get("port", "/dev/ttyUSB0"))
        )
        baudrate = int(self.serial_config.get("baudrate", 115200))
        timeout = float(self.serial_config.get("timeout_sec", 0.05))
        write_timeout = float(self.serial_config.get("write_timeout_sec", 0.2))
        if not math.isfinite(write_timeout) or write_timeout <= 0.0:
            raise ValueError("serial_config.write_timeout_sec must be greater than zero")
        try:
            serial_port = serial.Serial(
                port=port,
                baudrate=baudrate,
                timeout=timeout,
                write_timeout=write_timeout,
                exclusive=True,
            )
        except TypeError:
            serial_port = serial.Serial(
                port=port,
                baudrate=baudrate,
                timeout=timeout,
                write_timeout=write_timeout,
            )
        self.logger.info("Opened Mega serial port %s at %d baud", port, baudrate)
        time.sleep(float(self.serial_config.get("mega_reset_wait_sec", 2.0)))
        return serial_port

    def _wait_for_mega_ready(self, timeout_sec: float) -> None:
        deadline = time.monotonic() + timeout_sec
        buffer = bytearray()
        while time.monotonic() < deadline:
            waiting = self.ser.in_waiting
            if waiting:
                buffer.extend(self.ser.read(waiting))
            while len(buffer) >= 4:
                start = buffer.find(bytes((HDR_STATUS_REP,)))
                if start < 0:
                    buffer.clear()
                    break
                if start:
                    del buffer[:start]
                if len(buffer) < 4:
                    break
                frame = bytes(buffer[:4])
                del buffer[:4]
                if frame[1] != 1 or xor_checksum(frame[:-1]) != frame[-1]:
                    continue
                self._radio_ok = frame[2] == 1
                if not self._radio_ok:
                    raise RuntimeError("Mega reports nRF24 initialization failure")
                self.logger.info("Mega ready; nRF24 initialization OK")
                return
            time.sleep(0.01)
        raise TimeoutError(f"Mega ready status not received within {timeout_sec:.1f}s")

    def _configure_delay_injection(self) -> None:
        self.delay_mode = str(self.v2r_config.get("delay_mode", "none")).lower()
        if self.delay_mode not in {"none", "fixed", "uniform", "normal"}:
            raise ValueError(f"unsupported V2R delay mode: {self.delay_mode}")
        self.delay_ms = float(self.v2r_config.get("delay_ms", 0.0))
        self.jitter_ms = float(self.v2r_config.get("jitter_ms", 0.0))
        if not math.isfinite(self.delay_ms) or self.delay_ms < 0.0:
            raise ValueError("v2r_latency.delay_ms must be finite and non-negative")
        if not math.isfinite(self.jitter_ms) or self.jitter_ms < 0.0:
            raise ValueError("v2r_latency.jitter_ms must be finite and non-negative")
        self.drop_probability = float(self.v2r_config.get("drop_prob", 0.0))
        if not 0.0 <= self.drop_probability <= 1.0:
            raise ValueError("v2r_latency.drop_prob must be in 0..1")
        self.queue_policy = str(self.v2r_config.get("queue_policy", "replace"))
        if self.queue_policy not in {"replace", "fifo"}:
            raise ValueError("v2r_latency.queue_policy must be replace or fifo")
        self.delay_rng = random.Random(int(self.v2r_config.get("seed", 12345)))

    def _sample_delay_ms(self) -> float:
        if self.delay_mode == "none":
            return 0.0
        if self.delay_mode == "fixed":
            return max(0.0, self.delay_ms)
        if self.delay_mode == "uniform":
            return max(
                0.0,
                self.delay_ms + self.delay_rng.uniform(-self.jitter_ms, self.jitter_ms),
            )
        return max(0.0, self.delay_ms + self.delay_rng.gauss(0.0, self.jitter_ms))

    def _start_thread(self, name: str, target, *, fatal: bool = True) -> None:
        def guarded_target() -> None:
            try:
                target()
            except Exception as error:
                if fatal:
                    self.logger.exception("Critical thread %s failed: %s", name, error)
                    self._request_shutdown(
                        fatal_error=f"critical thread {name} failed: {error}"
                    )
                else:
                    self.logger.warning("Optional thread %s stopped: %s", name, error)

        thread = threading.Thread(target=guarded_target, name=name, daemon=True)
        self._threads.append(thread)
        thread.start()

    def _clock_callback(self, msg: Clock) -> None:
        if self._ros_anchor_set:
            return
        ros_time = msg.clock.sec + msg.clock.nanosec * 1e-9
        self.timing_logger.set_ros_anchor(ros_time)
        self._ros_anchor_set = True
        self.logger.info("ROS clock anchor set to %.9f", ros_time)

    def _create_control_subscription(self, message_type, type_name: str) -> None:
        if message_type is None:
            raise RuntimeError(f"ROS 2 message package is unavailable: {type_name}")
        self.control_subscription = self.create_subscription(
            message_type,
            self.control_topic,
            self._control_callback,
            1,
        )
        if self.control_discovery_timer is not None:
            self.control_discovery_timer.cancel()
        self.logger.warning(
            "ROS 2 control subscription ready: %s [%s]",
            self.control_topic,
            type_name,
        )

    def _configure_control_subscription(self) -> None:
        mode = str(
            self.ros2_config.get("control_message_type", "auto")
        ).strip().lower()
        if mode == "new":
            self._create_control_subscription(
                NewAutowareControlCommand,
                "autoware_control_msgs/msg/Control",
            )
            return
        if mode == "legacy":
            self._create_control_subscription(
                LegacyAutowareControlCommand,
                "autoware_auto_control_msgs/msg/AckermannControlCommand",
            )
            return
        if mode != "auto":
            raise ValueError(
                "ros2.control_message_type must be auto, new, or legacy"
            )
        if NewAutowareControlCommand is None and LegacyAutowareControlCommand is None:
            raise RuntimeError("no supported ROS 2 Autoware control message is installed")
        period = float(self.ros2_config.get("discovery_period_sec", 0.2))
        if not math.isfinite(period) or period <= 0.0:
            raise ValueError("ros2.discovery_period_sec must be greater than zero")
        self.control_discovery_timer = self.create_timer(
            period, self._discover_control_topic_type
        )
        self.logger.warning(
            "Waiting for ROS 2 publisher type discovery on %s; output remains neutral",
            self.control_topic,
        )

    def _discover_control_topic_type(self) -> None:
        if self.control_subscription is not None:
            return
        topic_types = dict(self.get_topic_names_and_types()).get(
            self.control_topic, []
        )
        new_name = "autoware_control_msgs/msg/Control"
        legacy_name = (
            "autoware_auto_control_msgs/msg/AckermannControlCommand"
        )
        if new_name in topic_types:
            self._create_control_subscription(NewAutowareControlCommand, new_name)
        elif legacy_name in topic_types:
            self._create_control_subscription(
                LegacyAutowareControlCommand, legacy_name
            )

    def _new_target(
        self, *, source: str, target_velocity_mps: float, steering_tire_angle_rad: float
    ) -> ControlTarget:
        with self._aux_lock:
            gear_position_b = self.gear_position_b
        mapped = self.mapper.map_command(
            target_velocity_mps,
            steering_tire_angle_rad,
            gear_position_b=gear_position_b,
        )
        with self._target_lock:
            self._target_sequence = (self._target_sequence + 1) & 0xFFFFFFFF
            sequence = self._target_sequence
        return ControlTarget(
            target_sequence=sequence,
            source=source,
            target_velocity_mps=float(target_velocity_mps),
            steering_tire_angle_rad=float(steering_tire_angle_rad),
            mapped=mapped,
            received_perf_time=time.perf_counter(),
            received_wall_time=time.time(),
        )

    def _control_callback(self, msg: Any) -> None:
        with self.mode_lock:
            if self.mode != self.MODE_AUTO:
                return
        try:
            target_velocity, steering_rad = extract_autoware_command(msg)
        except ValueError as error:
            self.logger.error("Invalid Autoware control message: %s", error)
            self._force_neutral(
                "invalid_autoware_message",
                clear_delay=True,
                event_type="INVALID_COMMAND_STOP",
            )
            return

        target = self._new_target(
            source="autoware",
            target_velocity_mps=target_velocity,
            steering_tire_angle_rad=steering_rad,
        )
        self._last_ros_command_mono = time.monotonic()
        self._watchdog_active = False
        steering_deg = math.degrees(steering_rad)
        self.timing_logger.log_transceiver(
            "AUTOWARE_CMD_RX",
            sequence_id=target.target_sequence,
            pc_time=target.received_perf_time,
            wall_time=target.received_wall_time,
            steering_angle_deg=steering_deg,
            speed_mps=target_velocity,
            linear_command=target.mapped.linear_command,
            angular_command=target.mapped.angular_command,
        )
        self.timing_logger.log_timing(
            "AUTOWARE_CMD_RX",
            pc_time=target.received_perf_time,
            steering_angle_deg=steering_deg,
            speed_mps=target_velocity,
            linear_command=target.mapped.linear_command,
            angular_command=target.mapped.angular_command,
        )
        self._submit_delayed_target(target)

    def _submit_delayed_target(self, target: ControlTarget) -> None:
        if self.drop_probability and self.delay_rng.random() < self.drop_probability:
            self._log_target_event("V2R_DROP", target, reason="logical_target_drop")
            return
        delay_ms = self._sample_delay_ms()
        if self.delay_mode == "none" and delay_ms <= 0.0:
            self._apply_target(target, delay_ms=0.0)
            return
        due = time.monotonic() + delay_ms / 1000.0
        with self._delay_lock:
            self._delay_queue.push(due, target, delay_ms)
        self._log_target_event("V2R_ENQUEUE", target, delay_ms=delay_ms)

    def _delay_scheduler_loop(self) -> None:
        while not self._stop_event.is_set():
            job = None
            with self._delay_lock:
                job = self._delay_queue.pop_due(time.monotonic())
            if job is None:
                self._stop_event.wait(0.001)
                continue
            target, injected_delay_ms = job
            self._apply_target(target, delay_ms=injected_delay_ms)

    def _apply_target(self, target: ControlTarget, *, delay_ms: float) -> None:
        with self._target_lock:
            self._active_target = target
        self._log_target_event("V2R_TARGET_APPLIED", target, delay_ms=delay_ms)

    def _log_target_event(
        self,
        event_type: str,
        target: ControlTarget,
        *,
        delay_ms: float = 0.0,
        reason: str = "",
    ) -> None:
        steering_deg = math.degrees(target.steering_tire_angle_rad)
        self.timing_logger.log_transceiver(
            event_type,
            sequence_id=target.target_sequence,
            delay_ms=delay_ms,
            steering_angle_deg=steering_deg,
            speed_mps=target.target_velocity_mps,
            linear_command=target.mapped.linear_command,
            angular_command=target.mapped.angular_command,
            reason=reason,
        )
        self.timing_logger.log_timing(
            event_type,
            delay_ms=delay_ms,
            steering_angle_deg=steering_deg,
            speed_mps=target.target_velocity_mps,
            linear_command=target.mapped.linear_command,
            angular_command=target.mapped.angular_command,
            reason=reason,
        )

    def _clear_delay_queue(self) -> None:
        with self._delay_lock:
            self._delay_queue.clear()

    def _force_neutral(
        self,
        reason: str,
        *,
        clear_delay: bool,
        event_type: str = "SAFETY_NEUTRAL",
    ) -> None:
        if clear_delay:
            self._clear_delay_queue()
        target = neutral_target(reason)
        with self._target_lock:
            self._active_target = target
            self.slew_limiter.force_neutral()
        self.timing_logger.log_transceiver(
            event_type,
            sequence_id=getattr(self, "_transport_sequence", None),
            linear_command=0,
            angular_command=0,
            reason=reason,
        )
        self.timing_logger.log_timing(event_type, reason=reason)

    def _check_watchdog(self, now: float) -> None:
        with self.mode_lock:
            auto_mode = self.mode == self.MODE_AUTO
        if not auto_mode or self._last_ros_command_mono is None:
            return
        if now - self._last_ros_command_mono <= self.control_watchdog_sec:
            return
        if not self._watchdog_active:
            self._watchdog_active = True
            self.logger.warning("Autoware command watchdog expired; forcing neutral")
            self._force_neutral(
                "autoware_command_timeout",
                clear_delay=True,
                event_type="COMMAND_WATCHDOG_STOP",
            )

    def _mark_rf_ack_success(self, now: float) -> None:
        first_ack = False
        with self._link_state_lock:
            if self._first_rf_ack_mono is None:
                self._first_rf_ack_mono = now
                first_ack = True
            self._last_rf_ack_mono = now
        if first_ack:
            self.logger.warning(
                "First RF-NANO ACK received; holding neutral for %.0f ms",
                self.startup_neutral_sec * 1000.0,
            )

    def _rf_safety_gate_active(self, now: float) -> bool:
        """Gate drive until RF neutral arming is proven and after RF outages."""

        if not self.actuation_enabled:
            return True

        link_timed_out = False
        with self._link_state_lock:
            first_ack = self._first_rf_ack_mono
            last_ack = self._last_rf_ack_mono
            if (
                last_ack is not None
                and now - last_ack > self.rf_ack_watchdog_sec
            ):
                self._first_rf_ack_mono = None
                self._last_rf_ack_mono = None
                first_ack = None
                self._startup_gear_sync_pending = self._startup_gear_sync_enabled
                link_timed_out = True

        if link_timed_out:
            self.logger.error(
                "RF ACK watchdog expired; re-entering neutral arming gate"
            )
            self._force_neutral(
                "rf_ack_watchdog_timeout",
                clear_delay=True,
                event_type="RF_ACK_WATCHDOG_STOP",
            )

        if first_ack is None or now - first_ack < self.startup_neutral_sec:
            return True

        if self._startup_gear_sync_pending:
            self._startup_gear_sync_pending = False
            self._request_gear_position(self.gear_position_b)
        return False

    def _heartbeat_loop(self) -> None:
        period = 1.0 / self.send_rate_hz
        next_send = time.monotonic()
        last_update = next_send
        while not self._stop_event.is_set():
            now = time.monotonic()
            elapsed = min(max(now - last_update, 0.0), 0.1)
            last_update = now
            self._check_watchdog(now)
            gated = self._rf_safety_gate_active(now)
            with self.mode_lock:
                software_stop = self._space_stop_active

            with self._target_lock:
                active_target = self._active_target
                if gated or software_stop:
                    output_command = self.slew_limiter.force_neutral()
                else:
                    output_command = self.slew_limiter.update(
                        active_target.mapped, elapsed
                    )
            with self._aux_lock:
                if now < self._gear_change_hold_until:
                    output_command = MappedCommand(0, output_command.angular_command)
                    self.slew_limiter.current_linear = 0.0
                gear_position_b = self.gear_position_b if not gated else False
                gear_sequence = self.gear_sequence if not gated else 0
                light_on = self.light_on if not gated else False
                horn_on = self.horn_on if not gated else False
            try:
                self._send_command_frame(
                    target=active_target,
                    output_command=output_command,
                    gear_position_b=gear_position_b,
                    gear_sequence=gear_sequence,
                    light_on=light_on,
                    horn_on=horn_on,
                    gated=gated,
                )
            except (CamelProtocolError, serial.SerialException, OSError) as error:
                self.logger.error("CAMEL heartbeat send failed: %s", error)
                self._request_shutdown(fatal_error=f"heartbeat send failed: {error}")
                break

            next_send += period
            wait_time = next_send - time.monotonic()
            if wait_time > 0:
                self._stop_event.wait(wait_time)
            else:
                next_send = time.monotonic()

    def _send_command_frame(
        self,
        *,
        target: ControlTarget,
        output_command: MappedCommand,
        gear_position_b: bool,
        gear_sequence: int,
        light_on: bool,
        horn_on: bool,
        gated: bool,
    ) -> None:
        self._transport_sequence = (self._transport_sequence + 1) & 0xFFFFFFFF
        sequence = self._transport_sequence
        flags = build_control_flags(
            gear_position_b=gear_position_b,
            light_on=light_on,
            horn_on=horn_on,
        )
        camel_frame = build_control_frame(
            linear_command=output_command.linear_command,
            angular_command=output_command.angular_command,
            control_flags=flags,
            gear_sequence=gear_sequence,
            motion_sequence=sequence,
            device_id=self.device_id,
        )
        serial_frame = build_mega_serial_frame(sequence, camel_frame)
        send_perf = time.perf_counter()
        send_wall = time.time()
        context = {
            "send_perf_time": send_perf,
            "send_wall_time": send_wall,
            "target": target,
            "output_command": output_command,
            "gear_position_b": gear_position_b,
            "gear_sequence": gear_sequence,
            "light_on": light_on,
            "horn_on": horn_on,
        }
        self.ack_tracker.add(sequence, context)
        try:
            with self._serial_write_lock:
                self.ser.write(serial_frame)
        except Exception:
            self.ack_tracker.discard(sequence)
            raise
        steering_deg = math.degrees(target.steering_tire_angle_rad)
        reason = "actuation_gate_or_startup_neutral" if gated else target.source
        self.timing_logger.log_transceiver(
            "CMD_SENT",
            sequence_id=sequence,
            pc_time=send_perf,
            wall_time=send_wall,
            steering_angle_deg=steering_deg,
            speed_mps=target.target_velocity_mps,
            horn_on=horn_on,
            linear_command=output_command.linear_command,
            angular_command=output_command.angular_command,
            gear_position_b=gear_position_b,
            light_on=light_on,
            reason=reason,
        )
        self.timing_logger.log_timing(
            "CAMEL_FRAME_SENT",
            pc_time=send_perf,
            steering_angle_deg=steering_deg,
            speed_mps=target.target_velocity_mps,
            linear_command=output_command.linear_command,
            angular_command=output_command.angular_command,
            reason=reason,
        )

    def _serial_reader_loop(self) -> None:
        buffer = bytearray()
        while not self._stop_event.is_set() and self.ser.is_open:
            try:
                waiting = self.ser.in_waiting
                if waiting:
                    buffer.extend(self.ser.read(waiting))
                self._process_serial_buffer(buffer)
            except serial.SerialException as error:
                self.logger.error("Mega serial read failed: %s", error)
                self._request_shutdown(fatal_error=f"Mega serial read failed: {error}")
                break
            except Exception as error:
                self.logger.exception("Unexpected Mega serial reader failure: %s", error)
                self._request_shutdown(
                    fatal_error=f"unexpected Mega serial reader failure: {error}"
                )
                break
            self._stop_event.wait(0.001)

    def _process_serial_buffer(self, buffer: bytearray) -> None:
        while buffer:
            header = buffer[0]
            if header == HDR_STATUS_REP:
                if len(buffer) < 4:
                    return
                frame = bytes(buffer[:4])
                del buffer[:4]
                if frame[1] == 1 and xor_checksum(frame[:-1]) == frame[-1]:
                    radio_ok = frame[2] == 1
                    if radio_ok != self._radio_ok:
                        self._radio_ok = radio_ok
                        self.logger.warning(
                            "Mega nRF24 status changed: %s", "OK" if radio_ok else "FAIL"
                        )
                continue
            if header == ARDUINO_TO_PC_RES:
                if len(buffer) < 2:
                    return
                payload_length = buffer[1]
                total_length = payload_length + 3
                if len(buffer) < total_length:
                    return
                frame = bytes(buffer[:total_length])
                del buffer[:total_length]
                try:
                    sequence, nrf_latency_us = parse_mega_latency_response(frame)
                except CamelProtocolError as error:
                    self.logger.error("Rejected Mega response: %s", error)
                    continue
                self._handle_latency_response(sequence, nrf_latency_us)
                continue
            del buffer[0]

    def _handle_latency_response(self, sequence: int, nrf_latency_us: int) -> None:
        context = self.ack_tracker.resolve(sequence, nrf_latency_us)
        if context is None:
            self.logger.debug("Late or unknown Mega response sequence=%d", sequence)
            return
        now_perf = time.perf_counter()
        now_wall = time.time()
        serial_latency_ms = (now_perf - context["send_perf_time"]) * 1000.0
        target: ControlTarget = context["target"]
        output: MappedCommand = context["output_command"]
        success = nrf_latency_us != NRF_FAIL_FLAG
        if success:
            self._mark_rf_ack_success(time.monotonic())
            with self._aux_lock:
                self._acknowledged_gear_sequence = context["gear_sequence"]
                self._acknowledged_gear_position_b = context["gear_position_b"]
                if self._pending_gear_sequence == context["gear_sequence"]:
                    self._pending_gear_sequence = None
                    self._gear_change_hold_until = (
                        time.monotonic() + self.gear_change_hold_sec
                    )
                    self.logger.warning(
                        "S1 command sequence %d RF-ACKed; holding drive neutral for %.0f ms",
                        context["gear_sequence"],
                        self.gear_change_hold_sec * 1000.0,
                    )
        steering_deg = math.degrees(target.steering_tire_angle_rad)
        self.timing_logger.log_transceiver(
            "CMD_RECEIVED",
            sequence_id=sequence,
            pc_time=now_perf,
            wall_time=now_wall,
            delay_ms=serial_latency_ms,
            nrf_latency_us=None if not success else nrf_latency_us,
            steering_angle_deg=steering_deg,
            speed_mps=target.target_velocity_mps,
            horn_on=context["horn_on"],
            e2e_latency_ms=serial_latency_ms,
            serial_latency_ms=serial_latency_ms,
            linear_command=output.linear_command,
            angular_command=output.angular_command,
            gear_position_b=context["gear_position_b"],
            light_on=context["light_on"],
            reason="mega_nrf_ack" if success else "mega_nrf_failed",
        )
        event_type = "MEGA_NRF_ACK" if success else "MEGA_NRF_FAIL"
        event_reason = (
            "RF receipt ACK, not physical actuator feedback"
            if success
            else "Mega radio.write failed or RF-NANO did not ACK"
        )
        self.timing_logger.log_transceiver(
            event_type,
            sequence_id=sequence,
            pc_time=now_perf,
            wall_time=now_wall,
            delay_ms=serial_latency_ms,
            nrf_latency_us=None if not success else nrf_latency_us,
            steering_angle_deg=steering_deg,
            speed_mps=target.target_velocity_mps,
            horn_on=context["horn_on"],
            e2e_latency_ms=serial_latency_ms,
            serial_latency_ms=serial_latency_ms,
            linear_command=output.linear_command,
            angular_command=output.angular_command,
            gear_position_b=context["gear_position_b"],
            light_on=context["light_on"],
            reason=event_reason,
        )
        self.timing_logger.log_timing(
            event_type,
            pc_time=now_perf,
            delay_ms=serial_latency_ms,
            steering_angle_deg=steering_deg,
            speed_mps=target.target_velocity_mps,
            linear_command=output.linear_command,
            angular_command=output.angular_command,
            reason=event_reason,
        )
        if success:
            # Retain the legacy event name for existing analysis scripts, while
            # documenting its corrected meaning in the reason field.
            self.timing_logger.log_transceiver(
                "CMD_SENT_BY_NRF",
                sequence_id=sequence,
                pc_time=now_perf,
                wall_time=now_wall,
                delay_ms=serial_latency_ms,
                nrf_latency_us=nrf_latency_us,
                steering_angle_deg=steering_deg,
                speed_mps=target.target_velocity_mps,
                horn_on=context["horn_on"],
                e2e_latency_ms=serial_latency_ms,
                serial_latency_ms=serial_latency_ms,
                linear_command=output.linear_command,
                angular_command=output.angular_command,
                gear_position_b=context["gear_position_b"],
                light_on=context["light_on"],
                reason="legacy alias: RF-NANO ACK only",
            )
            self.timing_logger.log_timing(
                "CMD_SENT_BY_NRF",
                pc_time=now_perf,
                delay_ms=serial_latency_ms,
                steering_angle_deg=steering_deg,
                speed_mps=target.target_velocity_mps,
                linear_command=output.linear_command,
                angular_command=output.angular_command,
                reason="legacy alias: RF-NANO ACK only",
            )
        else:
            self.timing_logger.log_transceiver(
                "CMD_FAILED",
                sequence_id=sequence,
                pc_time=now_perf,
                wall_time=now_wall,
                delay_ms=serial_latency_ms,
                steering_angle_deg=steering_deg,
                speed_mps=target.target_velocity_mps,
                horn_on=context["horn_on"],
                e2e_latency_ms=serial_latency_ms,
                serial_latency_ms=serial_latency_ms,
                linear_command=output.linear_command,
                angular_command=output.angular_command,
                gear_position_b=context["gear_position_b"],
                light_on=context["light_on"],
                reason=event_reason,
            )

    def _ack_stats_loop(self) -> None:
        previous = (0, 0, 0, 0, 0)
        while not self._stop_event.wait(1.0):
            expired = self.ack_tracker.expire()
            if expired:
                self.logger.warning("%d Mega response(s) timed out", expired)
            current = self.ack_tracker.snapshot()
            if current != previous:
                sent, acked, nrf_failed, serial_timeout, pending = current
                self.logger.info(
                    "CAMEL link sent=%d acked=%d nrf_failed=%d serial_timeout=%d pending=%d",
                    sent,
                    acked,
                    nrf_failed,
                    serial_timeout,
                    pending,
                )
                previous = current

    def _keyboard_listener_loop(self) -> None:
        try:
            from pynput import keyboard
        except ImportError as error:
            self.logger.warning("Keyboard control disabled: %s", error)
            return

        def on_press(key):
            if self._stop_event.is_set():
                return False
            char = getattr(key, "char", None)
            if char:
                char = char.lower()
                repeated = char in self.key_state
                self.key_state.add(char)
                if char == "m" and not repeated:
                    self._toggle_mode()
                elif char == "w" and not repeated:
                    self.manual_direction = 1
                elif char == "s" and not repeated:
                    self.manual_direction = -1
                elif char == "t":
                    with self._aux_lock:
                        self.horn_on = True
                elif char == "l" and not repeated:
                    with self._aux_lock:
                        self.light_on = not self.light_on
                elif char in {"1", "2"} and not repeated:
                    self._request_gear_position(char == "2")
            if key == keyboard.Key.shift:
                self.key_state.add("shift")
            elif key == keyboard.Key.space:
                repeated = "space" in self.key_state
                self.key_state.add("space")
                if not repeated:
                    with self.mode_lock:
                        self._space_stop_active = True
                    self.manual_speed_magnitude = 0.0
                    self._force_neutral(
                        "keyboard_space_stop",
                        clear_delay=True,
                        event_type="KEYBOARD_STOP",
                    )
            return None

        def on_release(key):
            char = getattr(key, "char", None)
            if char:
                char = char.lower()
                self.key_state.discard(char)
                if char == "t":
                    with self._aux_lock:
                        self.horn_on = False
            if key == keyboard.Key.shift:
                self.key_state.discard("shift")
            elif key == keyboard.Key.space:
                self.key_state.discard("space")
                with self.mode_lock:
                    self._space_stop_active = False
            elif key == keyboard.Key.esc:
                self.logger.info("ESC requested shutdown")
                self._request_shutdown()
                return False
            return None

        listener = keyboard.Listener(on_press=on_press, on_release=on_release)
        listener.start()
        self.logger.info("Keyboard listener active")
        self._stop_event.wait()
        listener.stop()
        listener.join(timeout=1.0)

    def _toggle_mode(self) -> None:
        with self.mode_lock:
            self.mode = (
                self.MODE_MANUAL if self.mode == self.MODE_AUTO else self.MODE_AUTO
            )
            new_mode = self.mode
        self.manual_speed_magnitude = 0.0
        self.manual_steering_deg = 0.0
        self._last_manual_target = None
        self._last_ros_command_mono = None
        self._watchdog_active = False
        self._force_neutral(
            f"mode_switch_to_{new_mode.lower()}",
            clear_delay=True,
            event_type="MODE_SWITCH_STOP",
        )
        self.logger.warning("Control mode changed to %s", new_mode)

    def _request_gear_position(self, position_b: bool) -> None:
        self._force_neutral(
            "gear_change_request",
            clear_delay=True,
            event_type="GEAR_CHANGE_STOP",
        )
        with self._aux_lock:
            self.gear_position_b = position_b
            self.gear_sequence = (self.gear_sequence + 1) & 0xFF
            self._pending_gear_sequence = self.gear_sequence
            # Keep drive at zero until an RF ACK proves Nano received this
            # exact gear sequence; the timed hold starts from that ACK.
            self._gear_change_hold_until = math.inf
            sequence = self.gear_sequence
        self.logger.warning(
            "Requested S1 position %s; gear_sequence=%d",
            "B" if position_b else "A",
            sequence,
        )

    def _manual_control_loop(self) -> None:
        update_hz = float(self.manual_config.get("update_rate_hz", 50.0))
        period = 1.0 / update_hz
        max_steer_deg = float(self.manual_config.get("max_steering_deg", 25.0))
        max_speed_mps = float(self.manual_config.get("max_speed_mps", 1.3))
        steer_rate = float(self.manual_config.get("steering_rate_deg_per_s", 60.0))
        center_rate = float(self.manual_config.get("center_rate_deg_per_s", 80.0))
        accel_rate = float(self.manual_config.get("accel_rate_mps2", 1.2))
        coast_rate = float(self.manual_config.get("coast_rate_mps2", 1.8))
        last_time = time.monotonic()
        while not self._stop_event.wait(period):
            with self.mode_lock:
                if self.mode != self.MODE_MANUAL:
                    last_time = time.monotonic()
                    continue
            now = time.monotonic()
            elapsed = min(max(now - last_time, 0.0), 0.1)
            last_time = now
            if "a" in self.key_state and "d" not in self.key_state:
                self.manual_steering_deg += steer_rate * elapsed
            elif "d" in self.key_state and "a" not in self.key_state:
                self.manual_steering_deg -= steer_rate * elapsed
            elif self.manual_steering_deg > 0:
                self.manual_steering_deg = max(
                    0.0, self.manual_steering_deg - center_rate * elapsed
                )
            elif self.manual_steering_deg < 0:
                self.manual_steering_deg = min(
                    0.0, self.manual_steering_deg + center_rate * elapsed
                )
            self.manual_steering_deg = max(
                -max_steer_deg, min(max_steer_deg, self.manual_steering_deg)
            )

            if "space" in self.key_state:
                self.manual_speed_magnitude = 0.0
            elif "shift" in self.key_state:
                self.manual_speed_magnitude = min(
                    max_speed_mps,
                    self.manual_speed_magnitude + accel_rate * elapsed,
                )
            else:
                self.manual_speed_magnitude = max(
                    0.0,
                    self.manual_speed_magnitude - coast_rate * elapsed,
                )
            velocity = self.manual_speed_magnitude * self.manual_direction
            target_key = (round(velocity, 4), round(self.manual_steering_deg, 4))
            if target_key == self._last_manual_target:
                continue
            self._last_manual_target = target_key
            target = self._new_target(
                source="manual",
                target_velocity_mps=velocity,
                steering_tire_angle_rad=math.radians(self.manual_steering_deg),
            )
            self._apply_target(target, delay_ms=0.0)

    def _send_shutdown_neutral_frames(self) -> None:
        if not getattr(self, "ser", None) or not self.ser.is_open:
            return
        frame_count = max(3, int(math.ceil(self.shutdown_neutral_sec * self.send_rate_hz)))
        period = 1.0 / self.send_rate_hz
        with self._aux_lock:
            safe_gear_sequence = self._acknowledged_gear_sequence
            safe_gear_position_b = self._acknowledged_gear_position_b
        for _ in range(frame_count):
            self._transport_sequence = (self._transport_sequence + 1) & 0xFFFFFFFF
            camel_frame = build_control_frame(
                linear_command=0,
                angular_command=0,
                control_flags=build_control_flags(
                    gear_position_b=safe_gear_position_b
                ),
                gear_sequence=safe_gear_sequence,
                motion_sequence=self._transport_sequence,
                device_id=self.device_id,
            )
            serial_frame = build_mega_serial_frame(self._transport_sequence, camel_frame)
            with self._serial_write_lock:
                self.ser.write(serial_frame)
            time.sleep(period)

    def _request_shutdown(self, *, fatal_error: Optional[str] = None) -> None:
        if fatal_error is not None and self._fatal_error is None:
            self._fatal_error = fatal_error
        self._stop_event.set()
        if rclpy.ok():
            try:
                rclpy.shutdown()
            except Exception:
                pass

    def close(self) -> None:
        with self._close_lock:
            if self._closed:
                return
            self._closed = True
        self.logger.info("Stopping CAMEL V2 adapter")
        self._stop_event.set()
        current_thread = threading.current_thread()
        for thread in self._threads:
            if thread is not current_thread and thread.is_alive():
                thread.join(timeout=1.5)
        try:
            self._send_shutdown_neutral_frames()
            self.logger.info("Sent shutdown neutral burst")
        except Exception as error:
            self.logger.warning("Could not send shutdown neutral burst: %s", error)
        if getattr(self, "ser", None) and self.ser.is_open:
            self.ser.close()
        sent, acked, nrf_failed, serial_timeout, pending = self.ack_tracker.snapshot()
        self.logger.info(
            "Final CAMEL link stats sent=%d acked=%d nrf_failed=%d serial_timeout=%d pending=%d",
            sent,
            acked,
            nrf_failed,
            serial_timeout,
            pending,
        )

    def destroy_node(self) -> None:
        self.close()
        super().destroy_node()


def print_instructions(node: CamelV2ControlPublisher) -> None:
    print("\n========== MMRHP V2R -> CAMEL V2 ==========")
    print(f"Config: {node.config_path}")
    print(f"Mode: {node.mode}")
    print(
        "Actuation: "
        + ("ENABLED" if node.actuation_enabled else "DISABLED; neutral frames only")
    )
    print(f"AUTO discovers and subscribes to ROS 2 topic {node.control_topic}")
    print("Keyboard: M AUTO/MANUAL, W/S direction, Shift throttle, A/D steer")
    print("          Space fast neutral/COAST, 1/2 S1 A/B, L light, hold T horn")
    print("          Esc exit")
    print("nRF24 ACK is RF receipt only, not physical actuator feedback.")
    print("============================================\n")


def main(args=None) -> None:
    rclpy.init(args=args)
    node: Optional[CamelV2ControlPublisher] = None
    exit_code = 0
    fatal_error: Optional[str] = None
    try:
        node = CamelV2ControlPublisher()
        print_instructions(node)
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    except ExternalShutdownException:
        pass
    except Exception as error:
        exit_code = 1
        if node is not None:
            node.logger.exception("CAMEL V2 adapter failed: %s", error)
        else:
            logging.exception("CAMEL V2 adapter failed: %s", error)
    finally:
        if node is not None:
            fatal_error = node._fatal_error
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    if fatal_error is not None:
        logging.error("CAMEL V2 adapter stopped after fatal error: %s", fatal_error)
        exit_code = 1
    if exit_code:
        raise SystemExit(exit_code)


if __name__ == "__main__":
    main()
