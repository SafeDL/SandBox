#!/usr/bin/env python3
"""Offline burn-readiness checks for the MMRHP -> CAMEL V2 migration."""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import re
from typing import Mapping

import yaml

from camel_v2_mapping import CamelCommandMapper, CommandSlewLimiter
from camel_v2_protocol import (
    build_control_flags,
    build_control_frame,
    build_mega_serial_frame,
    parse_control_frame,
    xor_checksum,
)


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[4]
DEFAULT_CONFIG = SCRIPT_DIR / "config" / "v2r_latency_config.yaml"
NANO_SKETCH = (
    REPO_ROOT
    / "external/CAMEL/firmware/vehicle-controller/vehicle_bench_integration/vehicle_bench_integration.ino"
)
MEGA_SKETCH = Path(
    os.environ.get(
        "MMRHP_CAMEL_MEGA_SKETCH",
        str(
            REPO_ROOT
            / "external/CAMEL/firmware/mega-bridge/Mega_TX2nano/Mega_TX2nano.ino"
        ),
    )
).expanduser().resolve()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def require_mapping(config: Mapping[str, object], key: str) -> Mapping[str, object]:
    value = config.get(key)
    if not isinstance(value, Mapping):
        raise ValueError(f"configuration section '{key}' must be a mapping")
    return value


def extract(pattern: str, source: str, label: str) -> str:
    match = re.search(pattern, source)
    if not match:
        raise ValueError(f"could not find {label}")
    return match.group(1)


def check_radio_contract(mega_source: str, nano_source: str) -> list[str]:
    mega_address = extract(
        r"TX_address\s*=\s*(0x[0-9A-Fa-f]+)", mega_source, "Mega RF address"
    ).lower()
    nano_address = extract(
        r"RF24_ADDRESS\s*=\s*(0x[0-9A-Fa-f]+)", nano_source, "Nano RF address"
    ).lower()
    mega_channel = extract(
        r"setChannel\((\d+)\)", mega_source, "Mega RF channel"
    )
    nano_channel = extract(
        r"RF24_CHANNEL\s*=\s*(\d+)", nano_source, "Nano RF channel"
    )
    mega_rate = extract(
        r"setDataRate\((RF24_[A-Za-z0-9]+)\)", mega_source, "Mega RF data rate"
    )
    nano_rate = extract(
        r"setDataRate\((RF24_[A-Za-z0-9]+)\)", nano_source, "Nano RF data rate"
    )
    errors = []
    if mega_address != nano_address:
        errors.append(f"RF address mismatch: Mega={mega_address}, Nano={nano_address}")
    if mega_channel != nano_channel:
        errors.append(f"RF channel mismatch: Mega={mega_channel}, Nano={nano_channel}")
    if mega_rate != nano_rate:
        errors.append(f"RF rate mismatch: Mega={mega_rate}, Nano={nano_rate}")
    if "radio.setAutoAck(true)" not in mega_source:
        errors.append("Mega AutoAck is not enabled")
    if "radio.setAutoAck(true)" not in nano_source:
        errors.append("Nano AutoAck is not enabled")
    for label, source in (("Mega", mega_source), ("Nano", nano_source)):
        if "radio.setAddressWidth(5)" not in source:
            errors.append(f"{label} RF address width is not explicitly 5 bytes")
        if "radio.setPayloadSize(32)" not in source:
            errors.append(f"{label} RF payload size is not explicitly 32 bytes")
        if "radio.setCRCLength(RF24_CRC_16)" not in source:
            errors.append(f"{label} RF CRC is not explicitly 16 bit")
    return errors


def check_firmware_safety_contract(
    mega_source: str, nano_source: str
) -> list[str]:
    required_fragments = {
        "Mega exact 19-byte CAMEL payload check": (
            mega_source,
            "payloadLength != 19",
        ),
        "Nano packet type check": (nano_source, "data[2] != PACKET_TYPE_MOTION"),
        "Nano vehicle device ID check": (
            nano_source,
            "data[3] != DEVICE_ID_VEHICLE",
        ),
        "Nano control flag mask check": (
            nano_source,
            "data[8] & ~CONTROL_FLAGS_MASK",
        ),
        "Nano reserved-byte check": (
            nano_source,
            "data[10] != 0 || data[11] != 0",
        ),
        "Nano critical-battery steering center": (
            nano_source,
            "steeringServo.write(S2_CENTER_ANGLE)",
        ),
    }
    return [
        f"missing safety invariant: {label}"
        for label, (source, fragment) in required_fragments.items()
        if fragment not in source
    ]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument(
        "--require-actuation-enabled",
        action="store_true",
        help="Fail if the first-bench actuation gate is still disabled",
    )
    args = parser.parse_args()
    failures: list[str] = []

    try:
        with args.config.resolve().open("r", encoding="utf-8") as handle:
            config = yaml.safe_load(handle)
        if not isinstance(config, Mapping):
            raise ValueError("config root must be a mapping")
        camel_config = require_mapping(config, "camel_v2")
        ros2_config = require_mapping(config, "ros2")
        control_message_type = str(
            ros2_config.get("control_message_type", "auto")
        ).lower()
        if control_message_type not in {"auto", "new", "legacy"}:
            failures.append("ros2.control_message_type must be auto, new, or legacy")
        if not str(ros2_config.get("control_topic", "")).startswith("/"):
            failures.append("ros2.control_topic must be an absolute ROS 2 topic")
        if int(camel_config.get("device_id", 1)) != 1:
            failures.append("camel_v2.device_id must remain 1 for rf-control-v0")
        serial_config = require_mapping(config, "serial_config")
        require_mapping(config, "v2r_latency")
        require_mapping(config, "manual_control")
        mapper = CamelCommandMapper.from_config(camel_config)
        CommandSlewLimiter.from_config(require_mapping(camel_config, "slew_limits"))
        sample = mapper.map_command(0.5, 0.1, gear_position_b=False)
        flags = build_control_flags(gear_position_b=True, light_on=True, horn_on=True)
        camel_frame = build_control_frame(
            linear_command=sample.linear_command,
            angular_command=sample.angular_command,
            control_flags=flags,
            gear_sequence=1,
            motion_sequence=1,
        )
        parse_control_frame(camel_frame)
        outer = build_mega_serial_frame(1, camel_frame)
        if xor_checksum(outer[:-1]) != outer[-1]:
            raise ValueError("generated Mega frame failed its outer checksum")
        send_rate = float(serial_config.get("send_rate_hz", 0.0))
        if not 40.0 <= send_rate <= 60.0:
            failures.append(f"send_rate_hz should be near 50 Hz, got {send_rate}")
        watchdog_ms = float(serial_config.get("control_watchdog_ms", 0.0))
        if watchdog_ms <= 0 or watchdog_ms >= 1000:
            failures.append(
                f"control_watchdog_ms must be in 1..999 ms, got {watchdog_ms}"
            )
        startup_neutral_ms = float(serial_config.get("startup_neutral_ms", 0.0))
        if startup_neutral_ms < 500:
            failures.append("startup_neutral_ms must be at least 500 ms")
        write_timeout_sec = float(serial_config.get("write_timeout_sec", 0.0))
        if write_timeout_sec <= 0:
            failures.append("write_timeout_sec must be greater than zero")
        rf_ack_watchdog_ms = float(
            serial_config.get("rf_ack_watchdog_ms", 0.0)
        )
        if not 0 < rf_ack_watchdog_ms < 1000:
            failures.append(
                "rf_ack_watchdog_ms must expire before Nano's 1000 ms timeout"
            )
        enabled = bool(camel_config.get("actuation_enabled", False))
        if args.require_actuation_enabled and not enabled:
            failures.append("camel_v2.actuation_enabled is false")
    except Exception as error:
        failures.append(f"configuration/protocol validation failed: {error}")
        enabled = False

    for sketch in (MEGA_SKETCH, NANO_SKETCH):
        if not sketch.is_file():
            failures.append(f"missing firmware source: {sketch}")

    if MEGA_SKETCH.is_file() and NANO_SKETCH.is_file():
        mega_source = MEGA_SKETCH.read_text(encoding="utf-8")
        nano_source = NANO_SKETCH.read_text(encoding="utf-8")
        try:
            failures.extend(check_radio_contract(mega_source, nano_source))
            failures.extend(
                check_firmware_safety_contract(mega_source, nano_source)
            )
        except Exception as error:
            failures.append(f"radio contract validation failed: {error}")

    print("CAMEL V2 burn-readiness preflight")
    print(f"  config: {args.config.resolve()}")
    print(f"  actuation gate: {'ENABLED' if enabled else 'DISABLED (neutral only)'}")
    if MEGA_SKETCH.is_file():
        print(f"  Mega source: {MEGA_SKETCH}")
        print(f"  Mega SHA-256: {sha256(MEGA_SKETCH)}")
    if NANO_SKETCH.is_file():
        print(f"  Nano source: {NANO_SKETCH}")
        print(f"  Nano SHA-256: {sha256(NANO_SKETCH)}")

    if failures:
        print("FAILED:")
        for failure in failures:
            print(f"  - {failure}")
        return 1
    print("PASS: configuration, protocol envelope, firmware sources and RF contract agree")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
