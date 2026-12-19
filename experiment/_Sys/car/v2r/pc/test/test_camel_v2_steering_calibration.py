import math
from pathlib import Path

import pytest
import yaml

from camel_v2_mapping import CamelCommandMapper
from camel_v2_steering_calibration import (
    SteeringCalibrationError,
    build_safe_steering_config,
    parse_operator_command,
    validate_max_angle,
)


CONFIG_PATH = Path(__file__).parents[1] / "config" / "v2r_latency_config.yaml"


def load_config():
    return yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))


def test_numeric_and_direction_commands_use_autoware_left_positive():
    assert parse_operator_command("5", 15).angle_deg == 5.0
    assert parse_operator_command("-5", 15).angle_deg == -5.0
    assert parse_operator_command("l 7.5", 15).angle_deg == 7.5
    assert parse_operator_command("right 7.5", 15).angle_deg == -7.5
    assert parse_operator_command("c", 15).angle_deg == 0.0


def test_input_limit_and_nonfinite_values_are_rejected():
    assert validate_max_angle(15) == 15.0
    with pytest.raises(SteeringCalibrationError):
        validate_max_angle(25.1)
    with pytest.raises(SteeringCalibrationError):
        parse_operator_command("15.1", 15)
    with pytest.raises(SteeringCalibrationError):
        parse_operator_command("nan", 15)


def test_measurement_command_records_both_front_wheels():
    command = parse_operator_command("m 2.1 1.8", 15)
    assert command.kind == "measure"
    assert command.left_wheel_deg == 2.1
    assert command.right_wheel_deg == 1.8


def test_safe_config_is_temporary_zero_speed_path_with_fixed_message_type(tmp_path):
    base = load_config()
    safe = build_safe_steering_config(
        base, port="/dev/test-mega", log_dir=tmp_path
    )

    assert base["camel_v2"]["actuation_enabled"] is False
    assert safe["camel_v2"]["actuation_enabled"] is True
    assert safe["camel_v2"]["synchronize_default_gear_on_startup"] is False
    assert safe["ros2"]["control_message_type"] == "new"
    assert safe["manual_control"]["enable_keyboard"] is False
    assert safe["v2r_latency"]["delay_mode"] == "none"

    mapper = CamelCommandMapper.from_config(safe["camel_v2"])
    assert mapper.map_command(0.0, math.radians(5.0)).linear_command == 0
    assert mapper.map_command(0.0, math.radians(5.0)).angular_command == -500
    assert mapper.map_command(0.0, math.radians(-5.0)).angular_command == 500
