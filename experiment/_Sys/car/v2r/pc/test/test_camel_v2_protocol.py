import math
import struct

import pytest

from camel_v2_protocol import (
    CamelProtocolError,
    NRF_FAIL_FLAG,
    build_control_flags,
    build_control_frame,
    build_mega_serial_frame,
    parse_control_frame,
    parse_mega_latency_response,
    xor_checksum,
)


def test_known_control_frame_bytes_and_round_trip():
    frame = build_control_frame(
        linear_command=1000,
        angular_command=-2500,
        control_flags=build_control_flags(
            gear_position_b=True, light_on=True, horn_on=True
        ),
        gear_sequence=9,
        motion_sequence=0x34,
    )
    assert frame == bytes.fromhex("AA 7E 01 01 E8 03 3C F6 07 09 00 00 34 63 55")
    parsed = parse_control_frame(frame)
    assert parsed.linear_command == 1000
    assert parsed.angular_command == -2500
    assert parsed.gear_position_b
    assert parsed.light_on
    assert parsed.horn_on
    assert parsed.gear_sequence == 9
    assert parsed.motion_sequence == 0x34


def test_commands_saturate_to_receiver_ranges():
    parsed = parse_control_frame(
        build_control_frame(linear_command=5000, angular_command=-9000)
    )
    assert parsed.linear_command == 1000
    assert parsed.angular_command == -2500


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_non_finite_commands_are_rejected(value):
    with pytest.raises(CamelProtocolError):
        build_control_frame(linear_command=value, angular_command=0)


def test_unknown_flag_bits_are_rejected():
    with pytest.raises(CamelProtocolError):
        build_control_frame(linear_command=0, angular_command=0, control_flags=0x80)


def test_protocol_version_fixed_fields_are_enforced():
    with pytest.raises(CamelProtocolError):
        build_control_frame(linear_command=0, angular_command=0, packet_type=2)
    with pytest.raises(CamelProtocolError):
        build_control_frame(linear_command=0, angular_command=0, device_id=2)


def test_sequences_wrap_to_low_eight_bits():
    parsed = parse_control_frame(
        build_control_frame(
            linear_command=0,
            angular_command=0,
            gear_sequence=257,
            motion_sequence=258,
        )
    )
    assert parsed.gear_sequence == 1
    assert parsed.motion_sequence == 2


def test_bad_checksum_is_rejected():
    frame = bytearray(build_control_frame(linear_command=100, angular_command=200))
    frame[13] ^= 0x01
    with pytest.raises(CamelProtocolError):
        parse_control_frame(bytes(frame))


def test_mega_serial_wrapper_has_existing_outer_protocol():
    camel = build_control_frame(linear_command=-321, angular_command=654)
    frame = build_mega_serial_frame(0x12345678, camel)
    assert frame[0] == 0x70
    assert frame[1] == 19
    assert frame[2:6] == struct.pack("<I", 0x12345678)
    assert frame[6:-1] == camel
    assert xor_checksum(frame[:-1]) == frame[-1]


def test_parse_mega_latency_response():
    payload = struct.pack("<II", 42, 1375)
    partial = bytes((0x71, 8)) + payload
    frame = partial + bytes((xor_checksum(partial),))
    assert parse_mega_latency_response(frame) == (42, 1375)

    fail_payload = struct.pack("<II", 43, NRF_FAIL_FLAG)
    partial = bytes((0x71, 8)) + fail_payload
    assert parse_mega_latency_response(
        partial + bytes((xor_checksum(partial),))
    ) == (43, NRF_FAIL_FLAG)
