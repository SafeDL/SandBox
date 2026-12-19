import csv
import os
from pathlib import Path
import select
import signal
import statistics
import struct
import subprocess
import sys
import threading
import time

import pytest
import yaml

from camel_v2_protocol import NRF_FAIL_FLAG, parse_control_frame, xor_checksum


rclpy = pytest.importorskip("rclpy")
try:
    from autoware_control_msgs.msg import Control as AutowareControlCommand
except ImportError:
    from autoware_auto_control_msgs.msg import (
        AckermannControlCommand as AutowareControlCommand,
    )
try:
    from autoware_auto_control_msgs.msg import (
        AckermannControlCommand as LegacyAutowareControlCommand,
    )
except ImportError:
    LegacyAutowareControlCommand = None


PC_DIR = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PC_DIR / "config" / "v2r_latency_config.yaml"
NODE_ENTRY = PC_DIR / "camel_v2_control_publisher.py"
V2R_LAUNCHER = PC_DIR.parents[2] / "run_v2r.sh"


class FakeMega:
    def __init__(self, master_fd):
        self.master_fd = master_fd
        os.set_blocking(master_fd, False)
        self.stop_event = threading.Event()
        self.frames = []
        self.nrf_ok = True
        self.error = None
        self.lock = threading.Lock()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self.thread.start()

    def stop(self):
        self.stop_event.set()
        self.thread.join(timeout=2.0)

    def snapshot(self):
        with self.lock:
            return list(self.frames)

    def set_nrf_ok(self, value):
        with self.lock:
            self.nrf_ok = bool(value)

    def wait_for_frames(self, count, timeout=6.0, process=None):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if len(self.snapshot()) >= count:
                return
            if self.error is not None:
                raise AssertionError(f"fake Mega failed: {self.error!r}")
            if process is not None and process.poll() is not None:
                output, _ = process.communicate(timeout=1.0)
                raise AssertionError(
                    f"ROS node exited with {process.returncode} before sending frames:\n"
                    f"{output}"
                )
            time.sleep(0.01)
        raise AssertionError(f"only received {len(self.snapshot())}/{count} frames")

    def _write(self, data):
        try:
            os.write(self.master_fd, data)
        except OSError:
            # The PTY slave may not have been opened by pyserial yet.
            pass

    def _run(self):
        try:
            buffer = bytearray()
            next_status = time.monotonic()
            while not self.stop_event.is_set():
                now = time.monotonic()
                if now >= next_status:
                    status = bytes((0x60, 0x01, 0x01))
                    self._write(status + bytes((xor_checksum(status),)))
                    next_status = now + 0.1
                readable, _, _ = select.select([self.master_fd], [], [], 0.01)
                if readable:
                    try:
                        buffer.extend(os.read(self.master_fd, 4096))
                    except BlockingIOError:
                        pass
                    except OSError:
                        time.sleep(0.01)
                self._process(buffer)
        except Exception as error:  # surfaced by wait_for_frames
            self.error = error

    def _process(self, buffer):
        while len(buffer) >= 3:
            start = buffer.find(bytes((0x70,)))
            if start < 0:
                buffer.clear()
                return
            if start:
                del buffer[:start]
            if len(buffer) < 3:
                return
            payload_length = buffer[1]
            total_length = payload_length + 3
            if len(buffer) < total_length:
                return
            frame = bytes(buffer[:total_length])
            del buffer[:total_length]
            if xor_checksum(frame[:-1]) != frame[-1] or payload_length != 19:
                continue
            sequence = struct.unpack("<I", frame[2:6])[0]
            parsed = parse_control_frame(frame[6:-1])
            with self.lock:
                self.frames.append((time.monotonic(), sequence, parsed))
                nrf_latency = 500 if self.nrf_ok else NRF_FAIL_FLAG
            ack_payload = struct.pack("<II", sequence, nrf_latency)
            ack = bytes((0x71, len(ack_payload))) + ack_payload
            self._write(ack + bytes((xor_checksum(ack),)))


def publish_control(
    node,
    publisher,
    *,
    velocity,
    steering,
    duration,
    message_type=AutowareControlCommand,
):
    deadline = time.monotonic() + duration
    while time.monotonic() < deadline:
        message = message_type()
        message.lateral.steering_tire_angle = float(steering)
        if hasattr(message.longitudinal, "velocity"):
            message.longitudinal.velocity = float(velocity)
        else:
            message.longitudinal.speed = float(velocity)
        publisher.publish(message)
        rclpy.spin_once(node, timeout_sec=0.01)
        time.sleep(0.04)


def test_real_ros_node_over_fake_mega_has_50hz_ack_mapping_and_watchdog(
    tmp_path, monkeypatch
):
    ros_log_dir = tmp_path / "ros_logs"
    ros_log_dir.mkdir()
    monkeypatch.setenv("ROS_LOG_DIR", str(ros_log_dir))
    master_fd, slave_fd = os.openpty()
    slave_path = os.ttyname(slave_fd)
    fake_mega = FakeMega(master_fd)
    fake_mega.start()

    config = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    config["serial_config"].update(
        {
            "port": slave_path,
            "mega_reset_wait_sec": 0.05,
            "ready_timeout_sec": 2.0,
            "startup_neutral_ms": 500,
            "shutdown_neutral_ms": 100,
            "control_watchdog_ms": 300,
            "rf_ack_watchdog_ms": 250,
        }
    )
    config["camel_v2"]["actuation_enabled"] = True
    config["manual_control"]["enable_keyboard"] = False
    config["v2r_latency"].update(
        {"delay_mode": "fixed", "delay_ms": 200, "drop_prob": 0.0}
    )
    config["logging"]["console_level"] = "WARNING"
    config["logging"]["log_dir"] = str(tmp_path / "logs")
    config_path = tmp_path / "integration.yaml"
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")

    environment = os.environ.copy()
    environment.pop("MMRHP_V2R_PORT", None)
    environment["MMRHP_CAMEL_V2_CONFIG"] = str(config_path)
    environment["MMRHP_V2R_LAUNCH_LOG_DIR"] = str(tmp_path / "launcher_logs")
    environment["PYTHONPATH"] = f"{PC_DIR}:{environment.get('PYTHONPATH', '')}"
    process = subprocess.Popen(
        [str(V2R_LAUNCHER), "camel_v2"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        env=environment,
    )

    ros_node = None
    output = ""
    try:
        fake_mega.wait_for_frames(10, process=process)
        initial = fake_mega.snapshot()[:10]
        assert all(
            frame.linear_command == 0 and frame.angular_command == 0
            for _, _, frame in initial
        )

        rclpy.init()
        ros_node = rclpy.create_node("camel_v2_pty_test_publisher")
        publisher = ros_node.create_publisher(
            AutowareControlCommand, "/control/command/control_cmd", 1
        )
        # Allow DDS endpoint discovery before the command interval under test.
        time.sleep(0.6)
        publish_control(
            ros_node,
            publisher,
            velocity=0.5,
            steering=0.10,
            duration=0.8,
        )
        time.sleep(0.2)

        driven_frames = fake_mega.snapshot()
        assert any(frame.linear_command > 0 for _, _, frame in driven_frames)
        assert any(frame.angular_command < 0 for _, _, frame in driven_frames)
        assert any(frame.gear_sequence == 1 for _, _, frame in driven_frames)

        # Keep Autoware publishing while RF ACKs fail. The PC-side ACK
        # watchdog must re-enter neutral before Nano's 1000 ms local timeout.
        fake_mega.set_nrf_ok(False)
        publish_control(
            ros_node,
            publisher,
            velocity=0.5,
            steering=0.10,
            duration=0.55,
        )
        assert all(
            frame.linear_command == 0 and frame.angular_command == 0
            for _, _, frame in fake_mega.snapshot()[-5:]
        )

        # After RF recovers, motion remains gated for a fresh 500 ms neutral
        # arming window and the default gear is synchronized once more.
        fake_mega.set_nrf_ok(True)
        recovery_start = len(fake_mega.snapshot())
        publish_control(
            ros_node,
            publisher,
            velocity=0.5,
            steering=0.10,
            duration=0.30,
        )
        recovery_frames = fake_mega.snapshot()[recovery_start:]
        assert recovery_frames
        assert all(
            frame.linear_command == 0 and frame.angular_command == 0
            for _, _, frame in recovery_frames
        )
        publish_control(
            ros_node,
            publisher,
            velocity=0.5,
            steering=0.10,
            duration=1.20,
        )
        assert fake_mega.snapshot()[-1][2].linear_command > 0
        assert any(
            frame.gear_sequence == 2 for _, _, frame in fake_mega.snapshot()
        )

        # Stop publishing. The 300 ms command watchdog must force immediate
        # neutral while the RF heartbeat continues.
        time.sleep(0.65)
        before_shutdown = fake_mega.snapshot()
        assert len(before_shutdown) >= 50
        assert all(
            frame.linear_command == 0 and frame.angular_command == 0
            for _, _, frame in before_shutdown[-10:]
        )

        periods = [
            current[0] - previous[0]
            for previous, current in zip(before_shutdown, before_shutdown[1:])
        ]
        assert 0.015 <= statistics.median(periods) <= 0.030
        # The configured 200 ms target delay must not create a gap in the
        # independent RF heartbeat.
        assert max(periods) < 0.080

        # Put the node back into a driven state immediately before SIGINT so
        # the assertions after cleanup specifically verify the shutdown burst.
        publish_control(
            ros_node,
            publisher,
            velocity=0.5,
            steering=0.10,
            duration=0.45,
        )
        time.sleep(0.25)
        assert fake_mega.snapshot()[-1][2].linear_command > 0
    finally:
        if ros_node is not None:
            ros_node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        if process.poll() is None:
            process.send_signal(signal.SIGINT)
        try:
            output, _ = process.communicate(timeout=6.0)
        except subprocess.TimeoutExpired:
            process.kill()
            output, _ = process.communicate(timeout=2.0)
        fake_mega.stop()
        os.close(slave_fd)
        os.close(master_fd)

    assert process.returncode in {0, 130}, output
    assert "CAMEL V2 adapter failed" not in output
    final_frames = fake_mega.snapshot()
    assert all(
        frame.linear_command == 0 and frame.angular_command == 0
        for _, _, frame in final_frames[-3:]
    )
    assert not fake_mega.thread.is_alive()
    transceiver_logs = list((tmp_path / "logs").glob("transceiver_latency_*.csv"))
    assert len(transceiver_logs) == 1
    with transceiver_logs[0].open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    event_types = {row["event_type"] for row in rows}
    assert {
        "CMD_SENT",
        "CMD_RECEIVED",
        "MEGA_NRF_ACK",
        "MEGA_NRF_FAIL",
        "CMD_SENT_BY_NRF",
        "CMD_FAILED",
    } <= event_types
    assert all(
        row["sequence_id"] and row["wall_time"]
        for row in rows
        if row["event_type"] in {"MEGA_NRF_ACK", "MEGA_NRF_FAIL"}
    )


def test_actuation_gate_overrides_ros_motion_aux_flags_and_gear_sequence(
    tmp_path, monkeypatch
):
    ros_log_dir = tmp_path / "ros_logs"
    ros_log_dir.mkdir()
    monkeypatch.setenv("ROS_LOG_DIR", str(ros_log_dir))
    master_fd, slave_fd = os.openpty()
    slave_path = os.ttyname(slave_fd)
    fake_mega = FakeMega(master_fd)
    fake_mega.start()

    config = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    config["serial_config"].update(
        {
            "port": slave_path,
            "mega_reset_wait_sec": 0.05,
            "ready_timeout_sec": 2.0,
            "startup_neutral_ms": 500,
            "shutdown_neutral_ms": 100,
            "control_watchdog_ms": 300,
            "rf_ack_watchdog_ms": 250,
        }
    )
    config["camel_v2"].update(
        {
            "actuation_enabled": False,
            "default_gear_position_b": True,
            "default_light_on": True,
            "synchronize_default_gear_on_startup": True,
        }
    )
    config["manual_control"]["enable_keyboard"] = False
    config["logging"]["console_level"] = "WARNING"
    config["logging"]["log_dir"] = str(tmp_path / "logs")
    config_path = tmp_path / "integration_gate.yaml"
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")

    environment = os.environ.copy()
    # A developer's machine-local override must never make this preburn test
    # open a physical serial device instead of the temporary PTY.
    environment.pop("MMRHP_V2R_PORT", None)
    environment["MMRHP_CAMEL_V2_CONFIG"] = str(config_path)
    environment["PYTHONPATH"] = f"{PC_DIR}:{environment.get('PYTHONPATH', '')}"
    process = subprocess.Popen(
        [sys.executable, str(NODE_ENTRY)],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        env=environment,
    )

    ros_node = None
    output = ""
    try:
        fake_mega.wait_for_frames(10, process=process)
        rclpy.init()
        ros_node = rclpy.create_node("camel_v2_pty_gate_test_publisher")
        gate_message_type = (
            LegacyAutowareControlCommand
            if LegacyAutowareControlCommand is not None
            else AutowareControlCommand
        )
        publisher = ros_node.create_publisher(
            gate_message_type, "/control/command/control_cmd", 1
        )
        time.sleep(0.6)
        publish_control(
            ros_node,
            publisher,
            velocity=0.5,
            steering=0.10,
            duration=0.6,
            message_type=gate_message_type,
        )
        time.sleep(0.1)

        frames = fake_mega.snapshot()
        assert len(frames) >= 40
        assert all(
            frame.linear_command == 0
            and frame.angular_command == 0
            and frame.control_flags == 0
            and frame.gear_sequence == 0
            for _, _, frame in frames
        )
    finally:
        if ros_node is not None:
            ros_node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        if process.poll() is None:
            process.send_signal(signal.SIGINT)
        try:
            output, _ = process.communicate(timeout=6.0)
        except subprocess.TimeoutExpired:
            process.kill()
            output, _ = process.communicate(timeout=2.0)
        fake_mega.stop()
        os.close(slave_fd)
        os.close(master_fd)

    assert process.returncode == 0, output
    assert "CAMEL V2 adapter failed" not in output
    if LegacyAutowareControlCommand is not None:
        assert "autoware_auto_control_msgs/msg/AckermannControlCommand" in output
    assert not fake_mega.thread.is_alive()
    assert all(
        frame.linear_command == 0 and frame.angular_command == 0
        for _, _, frame in fake_mega.snapshot()[-3:]
    )
    transceiver_logs = list((tmp_path / "logs").glob("transceiver_latency_*.csv"))
    assert len(transceiver_logs) == 1
    with transceiver_logs[0].open(newline="", encoding="utf-8") as handle:
        event_types = {row["event_type"] for row in csv.DictReader(handle)}
    assert "AUTOWARE_CMD_RX" in event_types
