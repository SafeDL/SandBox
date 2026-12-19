#!/usr/bin/env python3
"""Pure runtime state helpers for the CAMEL V2 ROS adapter."""

from __future__ import annotations

import heapq
import math
from typing import Any, Optional


def extract_autoware_command(message: Any) -> tuple[float, float]:
    """Return ``(target_velocity_mps, steering_tire_angle_rad)`` safely.

    Autoware Universe uses ``longitudinal.velocity`` while older message
    packages use ``longitudinal.speed``.
    """

    try:
        steering = float(message.lateral.steering_tire_angle)
        longitudinal = message.longitudinal
        if hasattr(longitudinal, "velocity"):
            velocity = float(longitudinal.velocity)
        else:
            velocity = float(longitudinal.speed)
    except (AttributeError, TypeError, ValueError) as error:
        raise ValueError(f"invalid Autoware control message: {error}") from error
    if not math.isfinite(velocity) or not math.isfinite(steering):
        raise ValueError("Autoware control command must be finite")
    return velocity, steering


class DelayedTargetQueue:
    """Delay queue whose latest-due mode cannot starve a continuous stream."""

    def __init__(self, policy: str):
        if policy not in {"replace", "fifo"}:
            raise ValueError("policy must be replace or fifo")
        self.policy = policy
        self._heap: list[tuple[float, int, Any, float]] = []
        self._order = 0
        self._last_applied_order = 0

    def push(self, due_time: float, target: Any, injected_delay_ms: float) -> int:
        self._order += 1
        heapq.heappush(
            self._heap,
            (float(due_time), self._order, target, float(injected_delay_ms)),
        )
        return self._order

    def pop_due(self, now: float) -> Optional[tuple[Any, float]]:
        if not self._heap or self._heap[0][0] > now:
            return None
        if self.policy == "fifo":
            job = heapq.heappop(self._heap)
            return job[2], job[3]

        # Variable delay can make an older target due after a newer one. Once
        # a newer target has been applied, discard every older target instead
        # of allowing the command stream to jump backwards in time.
        newest_due = None
        while self._heap and self._heap[0][0] <= now:
            candidate = heapq.heappop(self._heap)
            if candidate[1] <= self._last_applied_order:
                continue
            if newest_due is None or candidate[1] > newest_due[1]:
                newest_due = candidate
        if newest_due is None:
            return None
        self._last_applied_order = newest_due[1]
        return newest_due[2], newest_due[3]

    def clear(self) -> None:
        self._heap.clear()

    def __len__(self) -> int:
        return len(self._heap)
