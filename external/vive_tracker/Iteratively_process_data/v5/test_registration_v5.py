from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from registration_v5 import (
    ColumnSpec,
    RansacConfig,
    RbfConfig,
    RegistrationModel,
    SplitConfig,
    apply_rigid_xz,
    calculate_metrics,
    fit_candidate,
    fit_rigid_xz,
    fit_yaw_offset_rad,
    ransac_inliers,
    split_indices,
    train_v5,
)


def _rigid_target(source: np.ndarray, angle_deg: float = 31.0) -> np.ndarray:
    angle = np.radians(angle_deg)
    rotation = np.array(
        [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
    )
    return source @ rotation.T + np.array([1.25, -0.65])


def _synthetic_dataframe(count: int = 180) -> pd.DataFrame:
    t = np.linspace(0.0, 6.0, count)
    source = np.column_stack((np.sin(t) + 0.1 * t, np.cos(0.7 * t) - 0.05 * t))
    target = _rigid_target(source)
    return pd.DataFrame(
        {
            "timestamp": np.arange(count, dtype=float),
            "tracker_x": source[:, 0],
            "tracker_z": source[:, 1],
            "laser_x": target[:, 0],
            "laser_z": target[:, 1],
            "source_yaw": np.linspace(-170.0, 170.0, count),
            "target_yaw": ((np.linspace(-170.0, 170.0, count) + 23.0 + 180.0) % 360.0) - 180.0,
        }
    )


def test_rigid_fit_recovers_known_transform() -> None:
    rng = np.random.default_rng(8)
    source = rng.normal(size=(80, 2))
    target = _rigid_target(source)
    transformation = fit_rigid_xz(source, target)
    predicted = apply_rigid_xz(source, transformation)
    assert np.max(np.abs(predicted - target)) < 1e-10
    assert calculate_metrics(target, predicted).overall_rmse_m < 1e-10


def test_time_split_is_ordered_and_disjoint() -> None:
    df = _synthetic_dataframe(100).sample(frac=1.0, random_state=4).reset_index(drop=True)
    indices = split_indices(df, ColumnSpec(), SplitConfig(mode="time"))
    train_times = df.iloc[indices["train"]]["timestamp"].to_numpy()
    validation_times = df.iloc[indices["validation"]]["timestamp"].to_numpy()
    test_times = df.iloc[indices["test"]]["timestamp"].to_numpy()
    assert train_times.max() < validation_times.min() < test_times.min()
    combined = np.concatenate(tuple(indices.values()))
    assert len(np.unique(combined)) == len(df)


def test_yaw_offset_handles_wraparound() -> None:
    source = np.array([170.0, 175.0, -179.0, -170.0])
    target = ((source + 25.0 + 180.0) % 360.0) - 180.0
    offset = fit_yaw_offset_rad(source, target)
    assert abs(np.degrees(offset) - 25.0) < 1e-10


def test_ransac_rejects_large_paired_outliers() -> None:
    rng = np.random.default_rng(12)
    source = rng.uniform(-2.0, 2.0, size=(120, 2))
    target = _rigid_target(source)
    target[-20:] = rng.uniform(8.0, 12.0, size=(20, 2))
    mask = ransac_inliers(
        source,
        target,
        RansacConfig(
            enabled=True,
            sample_size=3,
            min_inliers=80,
            iterations=200,
            threshold_m=0.001,
            random_seed=5,
        ),
    )
    assert mask[:100].all()
    assert not mask[-20:].any()


def test_artifact_round_trip_preserves_rbf_predictions(tmp_path) -> None:
    rng = np.random.default_rng(3)
    source = rng.uniform(-1.0, 1.0, size=(100, 2))
    rigid_target = _rigid_target(source)
    target = rigid_target + np.column_stack(
        (0.01 * rigid_target[:, 0] ** 2, -0.008 * rigid_target[:, 1] ** 2)
    )
    model, _ = fit_candidate(
        "rbf_all",
        source,
        target,
        ColumnSpec(),
        RansacConfig(enabled=False),
        RbfConfig(smoothing=1e-6, neighbors=32),
    )
    expected = model.transform_points(source[:12])
    artifact = tmp_path / "artifact"
    model.save(artifact, {"evaluation": {"test_metrics": {"overall_rmse_mm": 0.0}}})
    loaded, manifest = RegistrationModel.load(artifact)
    assert manifest["artifact_version"] == 5
    assert np.allclose(loaded.transform_points(source[:12]), expected)
    assert not (artifact / "model.pkl").exists()


def test_train_v5_uses_validation_then_reports_test() -> None:
    df = _synthetic_dataframe()
    columns = ColumnSpec(source_yaw="source_yaw", target_yaw="target_yaw")
    model, audit, indices = train_v5(
        df,
        columns,
        SplitConfig(mode="time"),
        RansacConfig(enabled=True, min_inliers=20, iterations=100, threshold_m=0.001),
        RbfConfig(smoothing=0.001, neighbors=32),
    )
    assert model.model_type == "svd"
    assert set(audit["validation_metrics"]).issubset(
        {"svd", "rbf_all", "rbf_inliers"}
    )
    assert audit["test_metrics"]["sample_count"] == len(indices["test"])
    assert audit["test_metrics"]["overall_rmse_m"] < 1e-8
    assert audit["test_metrics"]["yaw_rmse_deg"] < 1e-8
