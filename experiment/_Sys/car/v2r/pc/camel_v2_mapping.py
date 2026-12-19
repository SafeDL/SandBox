#!/usr/bin/env python3
"""Configurable open-loop Autoware-to-CAMEL V2 command mapping."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable, Mapping, Sequence


class MappingConfigurationError(ValueError):
    """Raised when a mapping table or safety limit is invalid."""


def _finite(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise MappingConfigurationError(f"{name} must be a finite number")
    result = float(value)
    if not math.isfinite(result):
        raise MappingConfigurationError(f"{name} must be finite")
    return result


def _clamp(value: float, lower: float, upper: float) -> float:
    return max(lower, min(upper, value))


class PiecewiseLinearMap:
    def __init__(self, points: Iterable[Sequence[float]], *, name: str):
        parsed = []
        for index, point in enumerate(points):
            if len(point) != 2:
                raise MappingConfigurationError(
                    f"{name}[{index}] must contain [input, output]"
                )
            parsed.append(
                (_finite(point[0], f"{name}[{index}].input"),
                 _finite(point[1], f"{name}[{index}].output"))
            )
        if len(parsed) < 2:
            raise MappingConfigurationError(f"{name} needs at least two points")
        for previous, current in zip(parsed, parsed[1:]):
            if current[0] <= previous[0]:
                raise MappingConfigurationError(
                    f"{name} input values must be strictly increasing"
                )
        self.points = tuple(parsed)
        self.name = name

    def map(self, value: float) -> float:
        value = _finite(value, f"{self.name}.value")
        if value <= self.points[0][0]:
            return self.points[0][1]
        if value >= self.points[-1][0]:
            return self.points[-1][1]
        for (x0, y0), (x1, y1) in zip(self.points, self.points[1:]):
            if x0 <= value <= x1:
                fraction = (value - x0) / (x1 - x0)
                return y0 + fraction * (y1 - y0)
        raise AssertionError("piecewise interpolation failed")


@dataclass(frozen=True)
class MappedCommand:
    linear_command: int
    angular_command: int


@dataclass(frozen=True)
class MappingLimits:
    stop_threshold_mps: float
    max_linear_command: int
    max_angular_command: int
    drive_sign: int
    steering_sign: int
    max_tire_angle_deg: float


class CamelCommandMapper:
    """Map target speed/steering to open-loop CAMEL protocol units.

    Speed curves express target speed magnitude in m/s to CAMEL command
    magnitude. They are calibration tables, not closed-loop speed controllers.
    """

    def __init__(
        self,
        *,
        limits: MappingLimits,
        gear_a_forward_curve: PiecewiseLinearMap,
        gear_a_reverse_curve: PiecewiseLinearMap,
        gear_b_forward_curve: PiecewiseLinearMap,
        gear_b_reverse_curve: PiecewiseLinearMap,
        steering_magnitude_curve: PiecewiseLinearMap | None = None,
        steering_signed_curve: PiecewiseLinearMap | None = None,
    ):
        if limits.drive_sign not in (-1, 1):
            raise MappingConfigurationError("drive_sign must be -1 or 1")
        if limits.steering_sign not in (-1, 1):
            raise MappingConfigurationError("steering_sign must be -1 or 1")
        if not 0.0 <= limits.stop_threshold_mps:
            raise MappingConfigurationError("stop_threshold_mps must be >= 0")
        if not 0 < limits.max_linear_command <= 1000:
            raise MappingConfigurationError("max_linear_command must be in 1..1000")
        if not 0 < limits.max_angular_command <= 2500:
            raise MappingConfigurationError("max_angular_command must be in 1..2500")
        if limits.max_tire_angle_deg <= 0:
            raise MappingConfigurationError("max_tire_angle_deg must be > 0")
        self.limits = limits
        self.gear_a_forward_curve = gear_a_forward_curve
        self.gear_a_reverse_curve = gear_a_reverse_curve
        self.gear_b_forward_curve = gear_b_forward_curve
        self.gear_b_reverse_curve = gear_b_reverse_curve
        self.steering_magnitude_curve = steering_magnitude_curve
        self.steering_signed_curve = steering_signed_curve

    @classmethod
    def from_config(cls, config: Mapping[str, object]) -> "CamelCommandMapper":
        steering = config.get("steering", {})
        speed = config.get("speed", {})
        if not isinstance(steering, Mapping) or not isinstance(speed, Mapping):
            raise MappingConfigurationError("steering and speed must be mappings")

        limits = MappingLimits(
            stop_threshold_mps=_finite(
                speed.get("stop_threshold_mps", 0.05), "speed.stop_threshold_mps"
            ),
            max_linear_command=int(
                _finite(speed.get("max_linear_command", 300), "speed.max_linear_command")
            ),
            max_angular_command=int(
                _finite(
                    steering.get("max_angular_command", 2500),
                    "steering.max_angular_command",
                )
            ),
            drive_sign=int(_finite(speed.get("drive_sign", 1), "speed.drive_sign")),
            steering_sign=int(
                _finite(steering.get("steering_sign", -1), "steering.steering_sign")
            ),
            max_tire_angle_deg=_finite(
                steering.get("max_tire_angle_deg", 25.0),
                "steering.max_tire_angle_deg",
            ),
        )

        default_speed_curve = [
            [0.0, 0.0],
            [0.05, 0.0],
            [0.20, 100.0],
            [0.50, 300.0],
            [0.90, 600.0],
            [1.30, 1000.0],
        ]
        gear_a = speed.get("gear_a", {})
        gear_b = speed.get("gear_b", {})
        if not isinstance(gear_a, Mapping) or not isinstance(gear_b, Mapping):
            raise MappingConfigurationError("speed.gear_a and speed.gear_b must be mappings")
        fallback_forward = speed.get("forward_curve", default_speed_curve)
        fallback_reverse = speed.get("reverse_curve", default_speed_curve)
        gear_a_forward_curve = PiecewiseLinearMap(
            gear_a.get("forward_curve", fallback_forward),
            name="speed.gear_a.forward_curve",
        )
        gear_a_reverse_curve = PiecewiseLinearMap(
            gear_a.get("reverse_curve", fallback_reverse),
            name="speed.gear_a.reverse_curve",
        )
        gear_b_forward_curve = PiecewiseLinearMap(
            gear_b.get("forward_curve", fallback_forward),
            name="speed.gear_b.forward_curve",
        )
        gear_b_reverse_curve = PiecewiseLinearMap(
            gear_b.get("reverse_curve", fallback_reverse),
            name="speed.gear_b.reverse_curve",
        )

        signed_points = steering.get("signed_command_points", [])
        magnitude_points = steering.get("magnitude_command_points", [])
        signed_curve = (
            PiecewiseLinearMap(signed_points, name="steering.signed_command_points")
            if signed_points
            else None
        )
        magnitude_curve = (
            PiecewiseLinearMap(
                magnitude_points, name="steering.magnitude_command_points"
            )
            if magnitude_points
            else None
        )
        return cls(
            limits=limits,
            gear_a_forward_curve=gear_a_forward_curve,
            gear_a_reverse_curve=gear_a_reverse_curve,
            gear_b_forward_curve=gear_b_forward_curve,
            gear_b_reverse_curve=gear_b_reverse_curve,
            steering_magnitude_curve=magnitude_curve,
            steering_signed_curve=signed_curve,
        )

    def map_velocity(
        self, target_velocity_mps: float, *, gear_position_b: bool = False
    ) -> int:
        try:
            velocity = _finite(target_velocity_mps, "target_velocity_mps")
        except MappingConfigurationError:
            return 0
        magnitude = abs(velocity)
        if magnitude <= self.limits.stop_threshold_mps:
            return 0
        if gear_position_b:
            curve = (
                self.gear_b_forward_curve
                if velocity > 0
                else self.gear_b_reverse_curve
            )
        else:
            curve = (
                self.gear_a_forward_curve
                if velocity > 0
                else self.gear_a_reverse_curve
            )
        command_magnitude = abs(curve.map(magnitude))
        command_magnitude = _clamp(
            command_magnitude, 0.0, float(self.limits.max_linear_command)
        )
        direction = 1 if velocity > 0 else -1
        return int(round(command_magnitude)) * direction * self.limits.drive_sign

    def map_steering(self, steering_tire_angle_rad: float) -> int:
        try:
            angle_deg = math.degrees(
                _finite(steering_tire_angle_rad, "steering_tire_angle_rad")
            )
        except MappingConfigurationError:
            return 0

        if self.steering_signed_curve is not None:
            command = self.steering_signed_curve.map(angle_deg)
        else:
            signed_angle = angle_deg * self.limits.steering_sign
            if self.steering_magnitude_curve is not None:
                magnitude = abs(self.steering_magnitude_curve.map(abs(signed_angle)))
            else:
                ratio = abs(signed_angle) / self.limits.max_tire_angle_deg
                magnitude = ratio * self.limits.max_angular_command
            command = math.copysign(magnitude, signed_angle) if signed_angle else 0.0
        command = _clamp(
            command,
            -float(self.limits.max_angular_command),
            float(self.limits.max_angular_command),
        )
        return int(round(command))

    def map_command(
        self,
        target_velocity_mps: float,
        steering_tire_angle_rad: float,
        *,
        gear_position_b: bool = False,
    ) -> MappedCommand:
        return MappedCommand(
            linear_command=self.map_velocity(
                target_velocity_mps, gear_position_b=gear_position_b
            ),
            angular_command=self.map_steering(steering_tire_angle_rad),
        )


def _move_towards(current: float, target: float, maximum_delta: float) -> float:
    if current < target:
        return min(current + maximum_delta, target)
    if current > target:
        return max(current - maximum_delta, target)
    return target


class CommandSlewLimiter:
    def __init__(
        self,
        *,
        linear_accel_per_s: float,
        linear_release_per_s: float,
        linear_reverse_per_s: float,
        angular_per_s: float,
        angular_center_per_s: float,
    ):
        rates = {
            "linear_accel_per_s": linear_accel_per_s,
            "linear_release_per_s": linear_release_per_s,
            "linear_reverse_per_s": linear_reverse_per_s,
            "angular_per_s": angular_per_s,
            "angular_center_per_s": angular_center_per_s,
        }
        for name, value in rates.items():
            if _finite(value, name) <= 0:
                raise MappingConfigurationError(f"{name} must be > 0")
        self.linear_accel_per_s = float(linear_accel_per_s)
        self.linear_release_per_s = float(linear_release_per_s)
        self.linear_reverse_per_s = float(linear_reverse_per_s)
        self.angular_per_s = float(angular_per_s)
        self.angular_center_per_s = float(angular_center_per_s)
        self.current_linear = 0.0
        self.current_angular = 0.0

    @classmethod
    def from_config(cls, config: Mapping[str, object]) -> "CommandSlewLimiter":
        return cls(
            linear_accel_per_s=_finite(
                config.get("linear_accel_per_s", 1200.0), "linear_accel_per_s"
            ),
            linear_release_per_s=_finite(
                config.get("linear_release_per_s", 1800.0), "linear_release_per_s"
            ),
            linear_reverse_per_s=_finite(
                config.get("linear_reverse_per_s", 4000.0), "linear_reverse_per_s"
            ),
            angular_per_s=_finite(
                config.get("angular_per_s", 6500.0), "angular_per_s"
            ),
            angular_center_per_s=_finite(
                config.get("angular_center_per_s", 8000.0), "angular_center_per_s"
            ),
        )

    def force_neutral(self) -> MappedCommand:
        self.current_linear = 0.0
        self.current_angular = 0.0
        return MappedCommand(0, 0)

    def update(self, target: MappedCommand, elapsed_s: float) -> MappedCommand:
        elapsed = _clamp(_finite(elapsed_s, "elapsed_s"), 0.0, 0.1)
        linear_target = float(target.linear_command)
        reversing = self.current_linear * linear_target < 0
        if reversing:
            linear_target = 0.0
            linear_rate = self.linear_reverse_per_s
        elif abs(linear_target) > abs(self.current_linear):
            linear_rate = self.linear_accel_per_s
        else:
            linear_rate = self.linear_release_per_s
        angular_rate = (
            self.angular_center_per_s
            if target.angular_command == 0
            else self.angular_per_s
        )
        self.current_linear = _move_towards(
            self.current_linear, linear_target, linear_rate * elapsed
        )
        self.current_angular = _move_towards(
            self.current_angular,
            float(target.angular_command),
            angular_rate * elapsed,
        )
        return MappedCommand(
            linear_command=int(round(self.current_linear)),
            angular_command=int(round(self.current_angular)),
        )
