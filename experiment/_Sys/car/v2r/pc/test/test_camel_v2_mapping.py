import math

import pytest

from camel_v2_mapping import (
    CamelCommandMapper,
    CommandSlewLimiter,
    MappedCommand,
    MappingConfigurationError,
    PiecewiseLinearMap,
)


BASE_CONFIG = {
    "steering": {
        "steering_sign": -1,
        "max_tire_angle_deg": 25.0,
        "max_angular_command": 2500,
    },
    "speed": {
        "drive_sign": 1,
        "stop_threshold_mps": 0.05,
        "max_linear_command": 300,
        "gear_a": {
            "forward_curve": [[0.0, 0], [0.2, 100], [0.5, 300], [1.3, 1000]],
            "reverse_curve": [[0.0, 0], [0.2, 120], [0.5, 320], [1.3, 1000]],
        },
        "gear_b": {
            "forward_curve": [[0.0, 0], [0.2, 150], [0.5, 350], [1.3, 1000]],
            "reverse_curve": [[0.0, 0], [0.2, 170], [0.5, 370], [1.3, 1000]],
        },
    },
}


def test_piecewise_map_interpolates_and_saturates():
    curve = PiecewiseLinearMap([[0, 0], [1, 100], [2, 300]], name="test")
    assert curve.map(-1) == 0
    assert curve.map(0.5) == 50
    assert curve.map(1.5) == 200
    assert curve.map(3) == 300


def test_piecewise_map_rejects_unsorted_points():
    with pytest.raises(MappingConfigurationError):
        PiecewiseLinearMap([[0, 0], [0, 1]], name="bad")


def test_default_steering_sign_converts_autoware_left_positive_to_camel_left_negative():
    mapper = CamelCommandMapper.from_config(BASE_CONFIG)
    assert mapper.map_steering(math.radians(25)) == -2500
    assert mapper.map_steering(0.0) == 0
    assert mapper.map_steering(math.radians(-25)) == 2500


def test_speed_uses_separate_curves_deadband_and_safe_cap():
    mapper = CamelCommandMapper.from_config(BASE_CONFIG)
    assert mapper.map_velocity(0.04) == 0
    assert mapper.map_velocity(0.2) == 100
    assert mapper.map_velocity(-0.2) == -120
    assert mapper.map_velocity(1.3) == 300
    assert mapper.map_velocity(-1.3) == -300
    assert mapper.map_velocity(0.2, gear_position_b=True) == 150
    assert mapper.map_velocity(-0.2, gear_position_b=True) == -170


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_non_finite_runtime_inputs_map_to_neutral(value):
    mapper = CamelCommandMapper.from_config(BASE_CONFIG)
    assert mapper.map_velocity(value) == 0
    assert mapper.map_steering(value) == 0


def test_signed_steering_curve_supports_asymmetric_calibration():
    config = {
        **BASE_CONFIG,
        "steering": {
            **BASE_CONFIG["steering"],
            "signed_command_points": [[-20, 1800], [0, 0], [25, -2500]],
        },
    }
    mapper = CamelCommandMapper.from_config(config)
    assert mapper.map_steering(math.radians(-20)) == 1800
    assert mapper.map_steering(math.radians(25)) == -2500


def test_slew_limiter_forces_direction_change_through_zero():
    limiter = CommandSlewLimiter(
        linear_accel_per_s=100,
        linear_release_per_s=200,
        linear_reverse_per_s=400,
        angular_per_s=500,
        angular_center_per_s=1000,
    )
    first = limiter.update(MappedCommand(100, 100), 0.5)
    assert first == MappedCommand(10, 50)  # elapsed is capped to 0.1 s
    reversing = limiter.update(MappedCommand(-100, 100), 0.1)
    assert reversing.linear_command == 0
    after_zero = limiter.update(MappedCommand(-100, 100), 0.1)
    assert after_zero.linear_command == -10
    assert limiter.force_neutral() == MappedCommand(0, 0)
