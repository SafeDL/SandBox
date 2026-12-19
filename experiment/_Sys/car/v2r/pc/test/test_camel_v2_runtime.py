from types import SimpleNamespace

import pytest

from camel_v2_runtime import DelayedTargetQueue, extract_autoware_command


def make_message(*, steering, velocity=None, speed=None):
    longitudinal = SimpleNamespace()
    if velocity is not None:
        longitudinal.velocity = velocity
    if speed is not None:
        longitudinal.speed = speed
    return SimpleNamespace(
        lateral=SimpleNamespace(steering_tire_angle=steering),
        longitudinal=longitudinal,
    )


def test_extracts_new_autoware_control_velocity():
    assert extract_autoware_command(
        make_message(steering=0.25, velocity=1.2)
    ) == (1.2, 0.25)


def test_extracts_legacy_ackermann_speed():
    assert extract_autoware_command(
        make_message(steering=-0.1, speed=-0.4)
    ) == (-0.4, -0.1)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), "not-a-number"])
def test_invalid_autoware_values_are_rejected(bad):
    with pytest.raises(ValueError):
        extract_autoware_command(make_message(steering=0.0, velocity=bad))


def test_replace_delay_queue_does_not_starve_continuous_commands():
    queue = DelayedTargetQueue("replace")
    queue.push(0.10, "first", 100.0)
    queue.push(0.12, "second", 100.0)
    queue.push(0.14, "third", 100.0)

    assert queue.pop_due(0.09) is None
    assert queue.pop_due(0.11) == ("first", 100.0)
    # If a scheduler wakes late, replace coalesces all commands that are already
    # due, but it never deletes future samples at enqueue time.
    assert queue.pop_due(0.15) == ("third", 100.0)
    assert len(queue) == 0


def test_fifo_delay_queue_preserves_all_due_commands():
    queue = DelayedTargetQueue("fifo")
    queue.push(1.0, "one", 10.0)
    queue.push(1.0, "two", 10.0)
    assert queue.pop_due(1.0) == ("one", 10.0)
    assert queue.pop_due(1.0) == ("two", 10.0)


def test_replace_delay_queue_never_reapplies_an_older_out_of_order_target():
    queue = DelayedTargetQueue("replace")
    queue.push(2.0, "older-but-later-due", 200.0)
    queue.push(1.0, "newer-but-earlier-due", 50.0)

    assert queue.pop_due(1.0) == ("newer-but-earlier-due", 50.0)
    assert queue.pop_due(2.0) is None
    assert len(queue) == 0
