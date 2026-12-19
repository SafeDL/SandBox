import csv
import io
import math
from pathlib import Path

import yaml

from camel_v2_mapping import CamelCommandMapper
from camel_v2_raised_chain_test import (
    TEST_STEPS,
    analyze_rows,
    build_safe_test_config,
    validate_test_mapping,
)


CONFIG_PATH = Path(__file__).parents[1] / "config" / "v2r_latency_config.yaml"


def load_config():
    return yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))


def test_safe_config_is_temporary_low_output_and_deterministic(tmp_path):
    base = load_config()
    safe = build_safe_test_config(
        base,
        port="/dev/test-mega",
        log_dir=tmp_path,
        max_linear_command=100,
    )

    assert base["camel_v2"]["actuation_enabled"] is False
    assert safe["camel_v2"]["actuation_enabled"] is True
    assert safe["camel_v2"]["speed"]["max_linear_command"] == 100
    assert safe["camel_v2"]["synchronize_default_gear_on_startup"] is False
    assert safe["manual_control"]["enable_keyboard"] is False
    assert safe["v2r_latency"]["delay_mode"] == "none"
    assert safe["v2r_latency"]["drop_prob"] == 0.0
    assert safe["logging"]["log_dir"] == str(tmp_path.resolve())


def test_twenty_second_sequence_has_safe_boundaries_and_expected_signs(tmp_path):
    safe = build_safe_test_config(
        load_config(), port="/dev/test-mega", log_dir=tmp_path
    )
    mapper = CamelCommandMapper.from_config(safe["camel_v2"])
    validate_test_mapping(mapper)

    assert math.isclose(sum(step.duration_s for step in TEST_STEPS), 20.0)
    assert TEST_STEPS[0].velocity_mps == 0.0
    assert TEST_STEPS[0].steering_deg == 0.0
    assert TEST_STEPS[-1].velocity_mps == 0.0
    assert TEST_STEPS[-1].steering_deg == 0.0
    assert mapper.map_velocity(0.14) == 60
    assert mapper.map_velocity(-0.14) == -60
    assert mapper.map_steering(math.radians(5.0)) == -500
    assert mapper.map_steering(math.radians(-5.0)) == 500


def test_log_analyzer_accepts_complete_chain(tmp_path):
    safe = build_safe_test_config(
        load_config(), port="/dev/test-mega", log_dir=tmp_path
    )
    mapper = CamelCommandMapper.from_config(safe["camel_v2"])
    columns = [
        "event_type",
        "sequence_id",
        "steering_angle",
        "speed",
        "linear_command",
        "angular_command",
    ]
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=columns)
    writer.writeheader()
    sequence = 0
    targets = {}
    for step in TEST_STEPS:
        targets.setdefault((step.velocity_mps, step.steering_deg), step)
    for step in targets.values():
        mapped = mapper.map_command(step.velocity_mps, math.radians(step.steering_deg))
        for event_type in (
            "AUTOWARE_CMD_RX",
            "V2R_TARGET_APPLIED",
            "CMD_SENT",
            "MEGA_NRF_ACK",
        ):
            writer.writerow(
                {
                    "event_type": event_type,
                    "sequence_id": sequence
                    if event_type in {"CMD_SENT", "MEGA_NRF_ACK"}
                    else 1,
                    "steering_angle": step.steering_deg,
                    "speed": step.velocity_mps,
                    "linear_command": mapped.linear_command,
                    "angular_command": mapped.angular_command,
                }
            )
        sequence += 1
    buffer.seek(0)

    failures = analyze_rows(list(csv.DictReader(buffer)), mapper)
    assert failures == []
