#!/usr/bin/env python3
"""Pure-Python CAMEL V2 and PC-to-Mega frame encoding helpers."""

from __future__ import annotations

from dataclasses import dataclass
import math
import struct
from typing import Union


FRAME_HEADER_1 = 0xAA
FRAME_HEADER_2 = 0x7E
FRAME_TAIL = 0x55
PACKET_MOTION = 0x01
DEFAULT_DEVICE_ID = 0x01

CONTROL_FLAG_GEAR_POSITION_B = 0x01
CONTROL_FLAG_LIGHT_ON = 0x02
CONTROL_FLAG_HORN_ON = 0x04
CONTROL_FLAGS_MASK = (
    CONTROL_FLAG_GEAR_POSITION_B
    | CONTROL_FLAG_LIGHT_ON
    | CONTROL_FLAG_HORN_ON
)

LINEAR_COMMAND_MIN = -1000
LINEAR_COMMAND_MAX = 1000
ANGULAR_COMMAND_MIN = -2500
ANGULAR_COMMAND_MAX = 2500
NANO_FRAME_LENGTH = 15

PC_TO_ARDUINO_CMD = 0x70
ARDUINO_TO_PC_RES = 0x71
HDR_STATUS_REP = 0x60
NRF_FAIL_FLAG = 0xFFFFFFFF

Number = Union[int, float]


class CamelProtocolError(ValueError):
    """Raised when a CAMEL or Mega frame is structurally invalid."""


def xor_checksum(data: bytes) -> int:
    checksum = 0
    for value in data:
        checksum ^= value
    return checksum


def _finite_rounded_int(value: Number, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CamelProtocolError(f"{name} must be a finite number")
    if not math.isfinite(float(value)):
        raise CamelProtocolError(f"{name} must be finite")
    return int(round(float(value)))


def _clamp(value: int, lower: int, upper: int) -> int:
    return max(lower, min(upper, value))


def build_control_flags(
    *, gear_position_b: bool = False, light_on: bool = False, horn_on: bool = False
) -> int:
    flags = 0
    if gear_position_b:
        flags |= CONTROL_FLAG_GEAR_POSITION_B
    if light_on:
        flags |= CONTROL_FLAG_LIGHT_ON
    if horn_on:
        flags |= CONTROL_FLAG_HORN_ON
    return flags


@dataclass(frozen=True)
class CamelControlFrame:
    linear_command: int
    angular_command: int
    control_flags: int
    gear_sequence: int
    motion_sequence: int
    packet_type: int = PACKET_MOTION
    device_id: int = DEFAULT_DEVICE_ID

    @property
    def gear_position_b(self) -> bool:
        return bool(self.control_flags & CONTROL_FLAG_GEAR_POSITION_B)

    @property
    def light_on(self) -> bool:
        return bool(self.control_flags & CONTROL_FLAG_LIGHT_ON)

    @property
    def horn_on(self) -> bool:
        return bool(self.control_flags & CONTROL_FLAG_HORN_ON)

    def to_bytes(self) -> bytes:
        return build_control_frame(
            linear_command=self.linear_command,
            angular_command=self.angular_command,
            control_flags=self.control_flags,
            gear_sequence=self.gear_sequence,
            motion_sequence=self.motion_sequence,
            packet_type=self.packet_type,
            device_id=self.device_id,
        )


def build_control_frame(
    *,
    linear_command: Number,
    angular_command: Number,
    control_flags: int = 0,
    gear_sequence: int = 0,
    motion_sequence: int = 0,
    packet_type: int = PACKET_MOTION,
    device_id: int = DEFAULT_DEVICE_ID,
) -> bytes:
    """Build the canonical 15-byte CAMEL RF control frame.

    Motion commands are saturated to the receiver's documented ranges. Sequence
    and identifier fields use their low eight bits. Unknown control flag bits are
    rejected instead of being transmitted silently.
    """

    linear = _clamp(
        _finite_rounded_int(linear_command, "linear_command"),
        LINEAR_COMMAND_MIN,
        LINEAR_COMMAND_MAX,
    )
    angular = _clamp(
        _finite_rounded_int(angular_command, "angular_command"),
        ANGULAR_COMMAND_MIN,
        ANGULAR_COMMAND_MAX,
    )
    flags = _finite_rounded_int(control_flags, "control_flags")
    if flags < 0 or flags > 0xFF or flags & ~CONTROL_FLAGS_MASK:
        raise CamelProtocolError(
            f"control_flags contains unsupported bits: 0x{flags & 0xFF:02X}"
        )

    packet = _finite_rounded_int(packet_type, "packet_type")
    device = _finite_rounded_int(device_id, "device_id")
    if packet != PACKET_MOTION:
        raise CamelProtocolError(f"unsupported CAMEL packet type: 0x{packet & 0xFF:02X}")
    if device != DEFAULT_DEVICE_ID:
        raise CamelProtocolError(f"unsupported CAMEL device ID: 0x{device & 0xFF:02X}")

    payload_core = struct.pack(
        "<BBhhBBBBB",
        packet,
        device,
        linear,
        angular,
        flags,
        _finite_rounded_int(gear_sequence, "gear_sequence") & 0xFF,
        0,
        0,
        _finite_rounded_int(motion_sequence, "motion_sequence") & 0xFF,
    )
    checksum = sum(payload_core) & 0xFF
    frame = (
        bytes((FRAME_HEADER_1, FRAME_HEADER_2))
        + payload_core
        + bytes((checksum, FRAME_TAIL))
    )
    if len(frame) != NANO_FRAME_LENGTH:
        raise AssertionError(f"unexpected CAMEL frame length: {len(frame)}")
    return frame


def parse_control_frame(frame: bytes) -> CamelControlFrame:
    if len(frame) != NANO_FRAME_LENGTH:
        raise CamelProtocolError(
            f"CAMEL frame must be {NANO_FRAME_LENGTH} bytes, got {len(frame)}"
        )
    if frame[0:2] != bytes((FRAME_HEADER_1, FRAME_HEADER_2)):
        raise CamelProtocolError("invalid CAMEL frame header")
    if frame[-1] != FRAME_TAIL:
        raise CamelProtocolError("invalid CAMEL frame tail")
    if (sum(frame[2:13]) & 0xFF) != frame[13]:
        raise CamelProtocolError("invalid CAMEL frame checksum")

    (
        packet_type,
        device_id,
        linear,
        angular,
        flags,
        gear_sequence,
        reserved_0,
        reserved_1,
        motion_sequence,
    ) = struct.unpack("<BBhhBBBBB", frame[2:13])
    if flags & ~CONTROL_FLAGS_MASK:
        raise CamelProtocolError("CAMEL frame has unsupported control flag bits")
    if packet_type != PACKET_MOTION:
        raise CamelProtocolError("CAMEL frame packet type is not motion control")
    if device_id != DEFAULT_DEVICE_ID:
        raise CamelProtocolError("CAMEL frame device ID is not 0x01")
    if reserved_0 != 0 or reserved_1 != 0:
        raise CamelProtocolError("CAMEL frame reserved bytes must be zero")
    if not LINEAR_COMMAND_MIN <= linear <= LINEAR_COMMAND_MAX:
        raise CamelProtocolError("CAMEL linear command is out of range")
    if not ANGULAR_COMMAND_MIN <= angular <= ANGULAR_COMMAND_MAX:
        raise CamelProtocolError("CAMEL angular command is out of range")

    return CamelControlFrame(
        linear_command=linear,
        angular_command=angular,
        control_flags=flags,
        gear_sequence=gear_sequence,
        motion_sequence=motion_sequence,
        packet_type=packet_type,
        device_id=device_id,
    )


def build_mega_serial_frame(sequence_id: int, camel_frame: bytes) -> bytes:
    """Wrap a CAMEL frame in the existing PC-to-Mega transparent envelope."""

    parse_control_frame(camel_frame)
    sequence = _finite_rounded_int(sequence_id, "sequence_id") & 0xFFFFFFFF
    payload = struct.pack("<I", sequence) + camel_frame
    if len(payload) > 0xFF:
        raise CamelProtocolError("Mega serial payload is too long")
    header_and_length = bytes((PC_TO_ARDUINO_CMD, len(payload)))
    checksum = xor_checksum(header_and_length + payload)
    return header_and_length + payload + bytes((checksum,))


def parse_mega_latency_response(frame: bytes) -> tuple[int, int]:
    """Parse the fixed 11-byte Mega 0x71 sequence/nRF-latency response."""

    if len(frame) != 11:
        raise CamelProtocolError("Mega latency response must be 11 bytes")
    if frame[0] != ARDUINO_TO_PC_RES or frame[1] != 8:
        raise CamelProtocolError("invalid Mega latency response header")
    if xor_checksum(frame[:-1]) != frame[-1]:
        raise CamelProtocolError("invalid Mega latency response checksum")
    return struct.unpack("<II", frame[2:10])
