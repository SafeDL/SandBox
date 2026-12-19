#!/usr/bin/env python3
"""V5 Vive Tracker registration with auditable evaluation and artifacts.

The V5 workflow separates model selection from final evaluation:

1. Fit candidate models on the training split.
2. Select SVD, SVD+RBF(all), or SVD+RBF(inliers) on validation data.
3. Refit the selected model on train+validation data.
4. Evaluate exactly once on the untouched test split.

The saved artifact contains enough numeric data to reconstruct the selected
model without pickling Python objects. Position registration is constrained to
the X/Z plane. Optional source/target yaw columns enable circular yaw-offset
calibration; without both columns the artifact is explicitly position-only.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import datetime as dt
import json
import math
from pathlib import Path
import sys
from typing import Any, Iterable

import numpy as np
import pandas as pd
from scipy.interpolate import RBFInterpolator


ARTIFACT_VERSION = 5
MODEL_TYPES = ("svd", "rbf_all", "rbf_inliers")


class RegistrationError(RuntimeError):
    """Raised when V5 registration cannot produce a trustworthy result."""


@dataclass(frozen=True)
class ColumnSpec:
    source_x: str = "tracker_x"
    source_z: str = "tracker_z"
    target_x: str = "laser_x"
    target_z: str = "laser_z"
    timestamp: str = "timestamp"
    source_yaw: str | None = None
    target_yaw: str | None = None

    @property
    def position_columns(self) -> tuple[str, str, str, str]:
        return self.source_x, self.source_z, self.target_x, self.target_z

    @property
    def has_yaw(self) -> bool:
        return self.source_yaw is not None and self.target_yaw is not None

    def as_dict(self) -> dict[str, str | None]:
        return {
            "source_x": self.source_x,
            "source_z": self.source_z,
            "target_x": self.target_x,
            "target_z": self.target_z,
            "timestamp": self.timestamp,
            "source_yaw": self.source_yaw,
            "target_yaw": self.target_yaw,
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "ColumnSpec":
        return cls(**{field: value.get(field) for field in cls.__dataclass_fields__})


@dataclass(frozen=True)
class SplitConfig:
    mode: str = "time"
    train_ratio: float = 0.6
    validation_ratio: float = 0.2
    random_seed: int = 42

    def validate(self) -> None:
        if self.mode not in {"time", "random"}:
            raise RegistrationError(f"unsupported split mode: {self.mode}")
        if not 0.0 < self.train_ratio < 1.0:
            raise RegistrationError("train ratio must be between 0 and 1")
        if not 0.0 < self.validation_ratio < 1.0:
            raise RegistrationError("validation ratio must be between 0 and 1")
        if self.train_ratio + self.validation_ratio >= 1.0:
            raise RegistrationError("train + validation ratios must be less than 1")


@dataclass(frozen=True)
class RansacConfig:
    enabled: bool = True
    sample_size: int = 3
    min_inliers: int = 20
    iterations: int = 1000
    threshold_m: float = 0.04
    random_seed: int = 42

    def validate(self) -> None:
        if self.sample_size < 2:
            raise RegistrationError("RANSAC sample size must be at least 2")
        if self.min_inliers < self.sample_size:
            raise RegistrationError("RANSAC min inliers must be >= sample size")
        if self.iterations < 1:
            raise RegistrationError("RANSAC iterations must be positive")
        if not math.isfinite(self.threshold_m) or self.threshold_m <= 0:
            raise RegistrationError("RANSAC threshold must be a positive finite value")


@dataclass(frozen=True)
class RbfConfig:
    kernel: str = "thin_plate_spline"
    smoothing: float = 0.001
    neighbors: int | None = 64

    def validate(self) -> None:
        if not math.isfinite(self.smoothing) or self.smoothing < 0:
            raise RegistrationError("RBF smoothing must be a non-negative finite value")
        if self.neighbors is not None and self.neighbors < 3:
            raise RegistrationError("RBF neighbors must be at least 3")


@dataclass
class Metrics:
    lateral_rmse_m: float
    longitudinal_rmse_m: float
    overall_rmse_m: float
    sample_count: int
    yaw_rmse_deg: float | None = None

    def as_dict(self) -> dict[str, float | int | None]:
        return {
            "lateral_rmse_m": self.lateral_rmse_m,
            "longitudinal_rmse_m": self.longitudinal_rmse_m,
            "overall_rmse_m": self.overall_rmse_m,
            "overall_rmse_mm": self.overall_rmse_m * 1000.0,
            "sample_count": self.sample_count,
            "yaw_rmse_deg": self.yaw_rmse_deg,
        }


@dataclass
class RegistrationModel:
    model_type: str
    transformation: np.ndarray
    columns: ColumnSpec
    rbf_config: RbfConfig
    control_points_xz: np.ndarray | None = None
    residuals_xz: np.ndarray | None = None
    yaw_offset_rad: float | None = None

    def __post_init__(self) -> None:
        if self.model_type not in MODEL_TYPES:
            raise RegistrationError(f"unknown model type: {self.model_type}")
        matrix = np.asarray(self.transformation, dtype=float)
        if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
            raise RegistrationError("transformation must be a finite 4x4 matrix")
        self.transformation = matrix

        if self.model_type.startswith("rbf"):
            if self.control_points_xz is None or self.residuals_xz is None:
                raise RegistrationError("RBF model is missing control points or residuals")
            self.control_points_xz = np.asarray(self.control_points_xz, dtype=float)
            self.residuals_xz = np.asarray(self.residuals_xz, dtype=float)
            if self.control_points_xz.shape != self.residuals_xz.shape:
                raise RegistrationError("RBF control points and residuals must have matching shapes")
            if self.control_points_xz.ndim != 2 or self.control_points_xz.shape[1] != 2:
                raise RegistrationError("RBF arrays must have shape (N, 2)")
            if not np.isfinite(self.control_points_xz).all() or not np.isfinite(self.residuals_xz).all():
                raise RegistrationError("RBF arrays contain non-finite values")

    def _rbf_interpolators(self) -> tuple[RBFInterpolator, RBFInterpolator] | None:
        if not self.model_type.startswith("rbf"):
            return None
        assert self.control_points_xz is not None
        assert self.residuals_xz is not None
        neighbors = self.rbf_config.neighbors
        if neighbors is not None:
            neighbors = min(neighbors, len(self.control_points_xz))
        kwargs = {
            "kernel": self.rbf_config.kernel,
            "smoothing": self.rbf_config.smoothing,
            "neighbors": neighbors,
        }
        return (
            RBFInterpolator(self.control_points_xz, self.residuals_xz[:, 0], **kwargs),
            RBFInterpolator(self.control_points_xz, self.residuals_xz[:, 1], **kwargs),
        )

    def transform_points(self, source_xz: np.ndarray) -> np.ndarray:
        source_xz = _as_finite_points(source_xz, "source points")
        points_3d = np.column_stack((source_xz[:, 0], np.zeros(len(source_xz)), source_xz[:, 1]))
        homogeneous = np.column_stack((points_3d, np.ones(len(points_3d))))
        transformed_3d = (self.transformation @ homogeneous.T).T[:, :3]
        transformed_xz = transformed_3d[:, [0, 2]]

        interpolators = self._rbf_interpolators()
        if interpolators is not None:
            rbf_x, rbf_z = interpolators
            transformed_xz = transformed_xz + np.column_stack(
                (rbf_x(transformed_xz), rbf_z(transformed_xz))
            )
        return transformed_xz

    def transform_yaw_deg(self, source_yaw_deg: Iterable[float]) -> np.ndarray:
        if self.yaw_offset_rad is None:
            raise RegistrationError("artifact does not contain yaw calibration")
        source = np.asarray(list(source_yaw_deg), dtype=float)
        if not np.isfinite(source).all():
            raise RegistrationError("source yaw contains non-finite values")
        return _wrap_degrees(source + np.degrees(self.yaw_offset_rad))

    def save(self, artifact_dir: Path, metadata: dict[str, Any]) -> None:
        artifact_dir.mkdir(parents=True, exist_ok=False)
        arrays_path = artifact_dir / "model_arrays.npz"
        manifest_path = artifact_dir / "manifest.json"

        control_points = (
            self.control_points_xz
            if self.control_points_xz is not None
            else np.empty((0, 2), dtype=float)
        )
        residuals = (
            self.residuals_xz
            if self.residuals_xz is not None
            else np.empty((0, 2), dtype=float)
        )
        np.savez_compressed(
            arrays_path,
            transformation=self.transformation,
            control_points_xz=control_points,
            residuals_xz=residuals,
        )

        manifest = {
            "artifact_version": ARTIFACT_VERSION,
            "model_type": self.model_type,
            "coordinate_plane": "XZ",
            "vertical_axis_policy": "Y constrained to zero",
            "columns": self.columns.as_dict(),
            "yaw_calibrated": self.yaw_offset_rad is not None,
            "yaw_offset_rad": self.yaw_offset_rad,
            "rbf": {
                "kernel": self.rbf_config.kernel,
                "smoothing": self.rbf_config.smoothing,
                "neighbors": self.rbf_config.neighbors,
            },
            "arrays_file": arrays_path.name,
            **metadata,
        }
        manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")

    @classmethod
    def load(cls, artifact_dir: Path) -> tuple["RegistrationModel", dict[str, Any]]:
        manifest_path = artifact_dir / "manifest.json"
        if not manifest_path.is_file():
            raise RegistrationError(f"manifest not found: {manifest_path}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("artifact_version") != ARTIFACT_VERSION:
            raise RegistrationError(
                f"unsupported artifact version: {manifest.get('artifact_version')}"
            )
        arrays_path = artifact_dir / manifest.get("arrays_file", "model_arrays.npz")
        if not arrays_path.is_file():
            raise RegistrationError(f"model arrays not found: {arrays_path}")
        with np.load(arrays_path, allow_pickle=False) as arrays:
            transformation = arrays["transformation"]
            control_points = arrays["control_points_xz"]
            residuals = arrays["residuals_xz"]
        rbf_meta = manifest.get("rbf", {})
        model_type = manifest["model_type"]
        model = cls(
            model_type=model_type,
            transformation=transformation,
            columns=ColumnSpec.from_dict(manifest["columns"]),
            rbf_config=RbfConfig(
                kernel=rbf_meta.get("kernel", "thin_plate_spline"),
                smoothing=float(rbf_meta.get("smoothing", 0.001)),
                neighbors=rbf_meta.get("neighbors"),
            ),
            control_points_xz=control_points if model_type.startswith("rbf") else None,
            residuals_xz=residuals if model_type.startswith("rbf") else None,
            yaw_offset_rad=manifest.get("yaw_offset_rad"),
        )
        return model, manifest


def _as_finite_points(points: np.ndarray, label: str) -> np.ndarray:
    value = np.asarray(points, dtype=float)
    if value.ndim != 2 or value.shape[1] != 2:
        raise RegistrationError(f"{label} must have shape (N, 2)")
    if len(value) < 1 or not np.isfinite(value).all():
        raise RegistrationError(f"{label} must be non-empty and finite")
    return value


def _wrap_degrees(values: np.ndarray) -> np.ndarray:
    return (np.asarray(values, dtype=float) + 180.0) % 360.0 - 180.0


def fit_yaw_offset_rad(source_deg: np.ndarray, target_deg: np.ndarray) -> float:
    source = np.asarray(source_deg, dtype=float)
    target = np.asarray(target_deg, dtype=float)
    if source.shape != target.shape or source.ndim != 1 or len(source) < 1:
        raise RegistrationError("source and target yaw must be non-empty matching vectors")
    if not np.isfinite(source).all() or not np.isfinite(target).all():
        raise RegistrationError("yaw data contains non-finite values")
    difference = np.radians(_wrap_degrees(target - source))
    return float(math.atan2(np.mean(np.sin(difference)), np.mean(np.cos(difference))))


def fit_rigid_xz(source_xz: np.ndarray, target_xz: np.ndarray) -> np.ndarray:
    source = _as_finite_points(source_xz, "source points")
    target = _as_finite_points(target_xz, "target points")
    if source.shape != target.shape or len(source) < 2:
        raise RegistrationError("rigid fit needs at least two paired points")

    source_centered = source - source.mean(axis=0)
    target_centered = target - target.mean(axis=0)
    if np.linalg.matrix_rank(source_centered) < 1 or np.linalg.matrix_rank(target_centered) < 1:
        raise RegistrationError("rigid fit points have insufficient spatial spread")

    covariance = source_centered.T @ target_centered
    u, _, vt = np.linalg.svd(covariance)
    rotation = vt.T @ u.T
    if np.linalg.det(rotation) < 0:
        vt[-1, :] *= -1
        rotation = vt.T @ u.T
    translation = target.mean(axis=0) - rotation @ source.mean(axis=0)

    transformation = np.eye(4, dtype=float)
    transformation[0, 0] = rotation[0, 0]
    transformation[0, 2] = rotation[0, 1]
    transformation[2, 0] = rotation[1, 0]
    transformation[2, 2] = rotation[1, 1]
    transformation[0, 3] = translation[0]
    transformation[2, 3] = translation[1]
    return transformation


def apply_rigid_xz(source_xz: np.ndarray, transformation: np.ndarray) -> np.ndarray:
    source = _as_finite_points(source_xz, "source points")
    points = np.column_stack((source[:, 0], np.zeros(len(source)), source[:, 1], np.ones(len(source))))
    return (np.asarray(transformation) @ points.T).T[:, [0, 2]]


def ransac_inliers(
    source_xz: np.ndarray,
    target_xz: np.ndarray,
    config: RansacConfig,
) -> np.ndarray:
    source = _as_finite_points(source_xz, "source points")
    target = _as_finite_points(target_xz, "target points")
    config.validate()
    if source.shape != target.shape:
        raise RegistrationError("RANSAC source and target shapes differ")
    if not config.enabled:
        return np.ones(len(source), dtype=bool)
    if len(source) < max(config.sample_size, config.min_inliers):
        raise RegistrationError(
            f"RANSAC needs at least {max(config.sample_size, config.min_inliers)} points; got {len(source)}"
        )

    rng = np.random.default_rng(config.random_seed)
    best_mask: np.ndarray | None = None
    best_score: tuple[int, float] = (-1, float("-inf"))
    for _ in range(config.iterations):
        sample = rng.choice(len(source), config.sample_size, replace=False)
        try:
            transformation = fit_rigid_xz(source[sample], target[sample])
        except RegistrationError:
            continue
        residual = np.linalg.norm(apply_rigid_xz(source, transformation) - target, axis=1)
        mask = residual <= config.threshold_m
        count = int(mask.sum())
        mean_error = float(residual[mask].mean()) if count else float("inf")
        score = (count, -mean_error)
        if score > best_score:
            best_score = score
            best_mask = mask

    if best_mask is None or int(best_mask.sum()) < config.min_inliers:
        found = 0 if best_mask is None else int(best_mask.sum())
        raise RegistrationError(
            f"RANSAC found only {found} inliers; minimum is {config.min_inliers}"
        )

    # Refit on the consensus set and re-evaluate once for a stable final mask.
    consensus_transform = fit_rigid_xz(source[best_mask], target[best_mask])
    residual = np.linalg.norm(apply_rigid_xz(source, consensus_transform) - target, axis=1)
    refined_mask = residual <= config.threshold_m
    if int(refined_mask.sum()) < config.min_inliers:
        raise RegistrationError("RANSAC refined consensus dropped below minimum inliers")
    return refined_mask


def calculate_metrics(
    actual_xz: np.ndarray,
    predicted_xz: np.ndarray,
    actual_yaw_deg: np.ndarray | None = None,
    predicted_yaw_deg: np.ndarray | None = None,
) -> Metrics:
    actual = _as_finite_points(actual_xz, "actual points")
    predicted = _as_finite_points(predicted_xz, "predicted points")
    if actual.shape != predicted.shape:
        raise RegistrationError("metric arrays have different shapes")
    error = actual - predicted
    lateral = float(np.sqrt(np.mean(error[:, 0] ** 2)))
    longitudinal = float(np.sqrt(np.mean(error[:, 1] ** 2)))
    overall = float(np.sqrt(np.mean(np.sum(error**2, axis=1))))
    yaw_rmse = None
    if actual_yaw_deg is not None or predicted_yaw_deg is not None:
        if actual_yaw_deg is None or predicted_yaw_deg is None:
            raise RegistrationError("both actual and predicted yaw are required")
        yaw_error = _wrap_degrees(np.asarray(actual_yaw_deg) - np.asarray(predicted_yaw_deg))
        yaw_rmse = float(np.sqrt(np.mean(yaw_error**2)))
    return Metrics(lateral, longitudinal, overall, len(actual), yaw_rmse)


def validate_dataframe(df: pd.DataFrame, columns: ColumnSpec, require_timestamp: bool) -> pd.DataFrame:
    required = set(columns.position_columns)
    if require_timestamp:
        required.add(columns.timestamp)
    if columns.source_yaw is None and columns.target_yaw is not None:
        raise RegistrationError("target yaw column requires a source yaw column")
    if columns.source_yaw is not None and columns.target_yaw is None:
        raise RegistrationError("source yaw column requires a target yaw column")
    if columns.has_yaw:
        assert columns.source_yaw is not None and columns.target_yaw is not None
        required.update((columns.source_yaw, columns.target_yaw))

    missing = sorted(required.difference(df.columns))
    if missing:
        raise RegistrationError(f"CSV is missing required columns: {', '.join(missing)}")
    if len(df) < 5:
        raise RegistrationError(f"CSV needs at least 5 rows; got {len(df)}")

    checked = df.copy()
    for column in required:
        checked[column] = pd.to_numeric(checked[column], errors="coerce")
        values = checked[column].to_numpy(dtype=float)
        if not np.isfinite(values).all():
            bad_count = int((~np.isfinite(values)).sum())
            raise RegistrationError(f"column '{column}' has {bad_count} non-finite values")
    return checked


def split_indices(df: pd.DataFrame, columns: ColumnSpec, config: SplitConfig) -> dict[str, np.ndarray]:
    config.validate()
    total = len(df)
    train_end = int(total * config.train_ratio)
    validation_end = int(total * (config.train_ratio + config.validation_ratio))
    if train_end < 2 or validation_end <= train_end or validation_end >= total:
        raise RegistrationError("split ratios produce an empty or undersized partition")

    if config.mode == "time":
        order = np.argsort(df[columns.timestamp].to_numpy(dtype=float), kind="stable")
    else:
        order = np.random.default_rng(config.random_seed).permutation(total)
    return {
        "train": order[:train_end],
        "validation": order[train_end:validation_end],
        "test": order[validation_end:],
    }


def _extract_positions(df: pd.DataFrame, columns: ColumnSpec, indices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    source = df.iloc[indices][[columns.source_x, columns.source_z]].to_numpy(dtype=float)
    target = df.iloc[indices][[columns.target_x, columns.target_z]].to_numpy(dtype=float)
    return source, target


def fit_candidate(
    model_type: str,
    source_xz: np.ndarray,
    target_xz: np.ndarray,
    columns: ColumnSpec,
    ransac: RansacConfig,
    rbf: RbfConfig,
    source_yaw_deg: np.ndarray | None = None,
    target_yaw_deg: np.ndarray | None = None,
) -> tuple[RegistrationModel, np.ndarray]:
    if model_type not in MODEL_TYPES:
        raise RegistrationError(f"unsupported candidate: {model_type}")
    mask = ransac_inliers(source_xz, target_xz, ransac)
    transformation = fit_rigid_xz(source_xz[mask], target_xz[mask])

    control_points = None
    residuals = None
    if model_type.startswith("rbf"):
        control_mask = np.ones(len(source_xz), dtype=bool) if model_type == "rbf_all" else mask
        rigid_control = apply_rigid_xz(source_xz[control_mask], transformation)
        control_points = rigid_control
        residuals = target_xz[control_mask] - rigid_control
        # Construct once during fit so invalid geometry fails before evaluation/artifact creation.
        neighbors = rbf.neighbors
        if neighbors is not None:
            neighbors = min(neighbors, len(control_points))
        for axis in range(2):
            RBFInterpolator(
                control_points,
                residuals[:, axis],
                kernel=rbf.kernel,
                smoothing=rbf.smoothing,
                neighbors=neighbors,
            )

    yaw_offset = None
    if source_yaw_deg is not None and target_yaw_deg is not None:
        yaw_offset = fit_yaw_offset_rad(source_yaw_deg[mask], target_yaw_deg[mask])

    return (
        RegistrationModel(
            model_type=model_type,
            transformation=transformation,
            columns=columns,
            rbf_config=rbf,
            control_points_xz=control_points,
            residuals_xz=residuals,
            yaw_offset_rad=yaw_offset,
        ),
        mask,
    )


def evaluate_model(
    model: RegistrationModel,
    source_xz: np.ndarray,
    target_xz: np.ndarray,
    source_yaw_deg: np.ndarray | None = None,
    target_yaw_deg: np.ndarray | None = None,
) -> Metrics:
    predicted = model.transform_points(source_xz)
    predicted_yaw = None
    if source_yaw_deg is not None:
        predicted_yaw = model.transform_yaw_deg(source_yaw_deg)
    return calculate_metrics(target_xz, predicted, target_yaw_deg, predicted_yaw)


def _yaw_values(
    df: pd.DataFrame,
    columns: ColumnSpec,
    indices: np.ndarray,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    if not columns.has_yaw:
        return None, None
    assert columns.source_yaw is not None and columns.target_yaw is not None
    return (
        df.iloc[indices][columns.source_yaw].to_numpy(dtype=float),
        df.iloc[indices][columns.target_yaw].to_numpy(dtype=float),
    )


def train_v5(
    df: pd.DataFrame,
    columns: ColumnSpec,
    split: SplitConfig,
    ransac: RansacConfig,
    rbf: RbfConfig,
    min_model_improvement_m: float = 0.0001,
) -> tuple[RegistrationModel, dict[str, Any], dict[str, np.ndarray]]:
    checked = validate_dataframe(df, columns, require_timestamp=split.mode == "time")
    split.validate()
    ransac.validate()
    rbf.validate()
    if not math.isfinite(min_model_improvement_m) or min_model_improvement_m < 0:
        raise RegistrationError("minimum model improvement must be non-negative and finite")
    indices = split_indices(checked, columns, split)
    if ransac.enabled and len(indices["train"]) < max(ransac.min_inliers, ransac.sample_size):
        raise RegistrationError("training split is too small for configured RANSAC")

    train_source, train_target = _extract_positions(checked, columns, indices["train"])
    validation_source, validation_target = _extract_positions(checked, columns, indices["validation"])
    train_source_yaw, train_target_yaw = _yaw_values(checked, columns, indices["train"])
    validation_source_yaw, validation_target_yaw = _yaw_values(checked, columns, indices["validation"])

    validation_metrics: dict[str, dict[str, Any]] = {}
    candidate_failures: dict[str, str] = {}
    for model_type in MODEL_TYPES:
        try:
            candidate, mask = fit_candidate(
                model_type,
                train_source,
                train_target,
                columns,
                ransac,
                rbf,
                train_source_yaw,
                train_target_yaw,
            )
            metrics = evaluate_model(
                candidate,
                validation_source,
                validation_target,
                validation_source_yaw,
                validation_target_yaw,
            )
            validation_metrics[model_type] = {
                **metrics.as_dict(),
                "train_inliers": int(mask.sum()),
                "train_points": len(mask),
            }
        except Exception as exc:  # Keep viable candidates while recording exact failure.
            candidate_failures[model_type] = f"{type(exc).__name__}: {exc}"

    if not validation_metrics:
        raise RegistrationError(f"all candidate models failed: {candidate_failures}")
    lowest_rmse_type = min(
        validation_metrics,
        key=lambda name: validation_metrics[name]["overall_rmse_m"],
    )
    selected_type = lowest_rmse_type
    if "svd" in validation_metrics and lowest_rmse_type != "svd":
        improvement = (
            validation_metrics["svd"]["overall_rmse_m"]
            - validation_metrics[lowest_rmse_type]["overall_rmse_m"]
        )
        if improvement < min_model_improvement_m:
            selected_type = "svd"

    fit_indices = np.concatenate((indices["train"], indices["validation"]))
    fit_source, fit_target = _extract_positions(checked, columns, fit_indices)
    fit_source_yaw, fit_target_yaw = _yaw_values(checked, columns, fit_indices)
    final_model, final_mask = fit_candidate(
        selected_type,
        fit_source,
        fit_target,
        columns,
        ransac,
        rbf,
        fit_source_yaw,
        fit_target_yaw,
    )

    test_source, test_target = _extract_positions(checked, columns, indices["test"])
    test_source_yaw, test_target_yaw = _yaw_values(checked, columns, indices["test"])
    test_metrics = evaluate_model(
        final_model,
        test_source,
        test_target,
        test_source_yaw,
        test_target_yaw,
    )

    audit = {
        "selected_model": selected_type,
        "lowest_validation_rmse_model": lowest_rmse_type,
        "minimum_nonlinear_improvement_m": min_model_improvement_m,
        "validation_metrics": validation_metrics,
        "candidate_failures": candidate_failures,
        "test_metrics": test_metrics.as_dict(),
        "split": {
            "mode": split.mode,
            "train_ratio": split.train_ratio,
            "validation_ratio": split.validation_ratio,
            "test_ratio": 1.0 - split.train_ratio - split.validation_ratio,
            "random_seed": split.random_seed if split.mode == "random" else None,
            "train_count": len(indices["train"]),
            "validation_count": len(indices["validation"]),
            "test_count": len(indices["test"]),
        },
        "final_fit": {
            "point_count": len(fit_indices),
            "inlier_count": int(final_mask.sum()),
        },
    }
    return final_model, audit, indices


def _default_output_dir() -> Path:
    timestamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    return Path(__file__).resolve().parent.parent / "results" / "v5" / f"run_{timestamp}"


def _fit_command(args: argparse.Namespace) -> int:
    columns = ColumnSpec(
        source_x=args.source_x,
        source_z=args.source_z,
        target_x=args.target_x,
        target_z=args.target_z,
        timestamp=args.timestamp_col,
        source_yaw=args.source_yaw_col,
        target_yaw=args.target_yaw_col,
    )
    split = SplitConfig(args.split_mode, args.train_ratio, args.validation_ratio, args.split_seed)
    ransac = RansacConfig(
        enabled=not args.disable_ransac,
        sample_size=args.ransac_sample_size,
        min_inliers=args.ransac_min_inliers,
        iterations=args.ransac_iterations,
        threshold_m=args.ransac_threshold,
        random_seed=args.ransac_seed,
    )
    rbf = RbfConfig(args.rbf_kernel, args.rbf_smoothing, args.rbf_neighbors)

    input_csv = Path(args.csv).expanduser().resolve()
    if not input_csv.is_file():
        raise RegistrationError(f"input CSV not found: {input_csv}")
    output_dir = Path(args.output_dir).expanduser().resolve() if args.output_dir else _default_output_dir()
    if output_dir.exists():
        raise RegistrationError(f"output directory already exists: {output_dir}")

    df = pd.read_csv(input_csv)
    model, audit, indices = train_v5(
        df,
        columns,
        split,
        ransac,
        rbf,
        min_model_improvement_m=args.model_selection_min_improvement_mm / 1000.0,
    )
    target_rmse_m = args.target_rmse_mm / 1000.0
    test_rmse_m = float(audit["test_metrics"]["overall_rmse_m"])
    metadata = {
        "created_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "source_csv": str(input_csv),
        "scale_factor": args.scale_factor,
        "target_rmse_mm": args.target_rmse_mm,
        "real_world_equivalent_cm": test_rmse_m * args.scale_factor * 100.0,
        "position_only": not columns.has_yaw,
        "evaluation": audit,
        "success": test_rmse_m <= target_rmse_m,
        "configuration": {
            "ransac": {
                "enabled": ransac.enabled,
                "sample_size": ransac.sample_size,
                "min_inliers": ransac.min_inliers,
                "iterations": ransac.iterations,
                "threshold_m": ransac.threshold_m,
                "random_seed": ransac.random_seed,
            },
            "rbf": {
                "kernel": rbf.kernel,
                "smoothing": rbf.smoothing,
                "neighbors": rbf.neighbors,
            },
            "model_selection_min_improvement_mm": args.model_selection_min_improvement_mm,
        },
    }
    model.save(output_dir, metadata)
    np.savez_compressed(output_dir / "split_indices.npz", **indices)

    summary = [
        "Vive Tracker Registration V5",
        f"selected_model: {model.model_type}",
        f"split_mode: {split.mode}",
        f"test_rmse_mm: {test_rmse_m * 1000.0:.6f}",
        f"target_rmse_mm: {args.target_rmse_mm:.6f}",
        f"success: {test_rmse_m <= target_rmse_m}",
        f"yaw_calibrated: {model.yaw_offset_rad is not None}",
        f"artifact_dir: {output_dir}",
    ]
    (output_dir / "summary.txt").write_text("\n".join(summary) + "\n", encoding="utf-8")
    print("\n".join(summary))
    return 0 if test_rmse_m <= target_rmse_m else 3


def _apply_command(args: argparse.Namespace) -> int:
    artifact_dir = Path(args.artifact_dir).expanduser().resolve()
    input_csv = Path(args.csv).expanduser().resolve()
    output_csv = Path(args.output_csv).expanduser().resolve()
    if not input_csv.is_file():
        raise RegistrationError(f"input CSV not found: {input_csv}")
    if output_csv.exists() and not args.overwrite:
        raise RegistrationError(f"output CSV already exists: {output_csv}")

    model, _ = RegistrationModel.load(artifact_dir)
    df = pd.read_csv(input_csv)
    required = [model.columns.source_x, model.columns.source_z]
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise RegistrationError(f"apply input is missing columns: {', '.join(missing)}")
    source = df[required].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(source).all():
        raise RegistrationError("apply source columns contain non-finite values")
    transformed = model.transform_points(source)
    result = df.copy()
    result[args.output_x_col] = transformed[:, 0]
    result[args.output_z_col] = transformed[:, 1]

    if model.yaw_offset_rad is not None:
        source_yaw_col = args.source_yaw_col or model.columns.source_yaw
        if source_yaw_col is None or source_yaw_col not in result.columns:
            raise RegistrationError("yaw-calibrated artifact requires a source yaw column")
        result[args.output_yaw_col] = model.transform_yaw_deg(result[source_yaw_col].to_numpy())

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_csv, index=False)
    print(f"wrote: {output_csv} rows={len(result)} model={model.model_type}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Vive Tracker fifth-generation registration")
    subparsers = parser.add_subparsers(dest="command", required=True)

    fit = subparsers.add_parser("fit", help="fit, select, evaluate, and save a V5 artifact")
    fit.add_argument("csv", help="paired tracker/laser CSV")
    fit.add_argument("--output-dir", help="new artifact directory; default is results/v5/run_<timestamp>")
    fit.add_argument("--source-x", default="tracker_x")
    fit.add_argument("--source-z", default="tracker_z")
    fit.add_argument("--target-x", default="laser_x")
    fit.add_argument("--target-z", default="laser_z")
    fit.add_argument("--timestamp-col", default="timestamp")
    fit.add_argument("--source-yaw-col")
    fit.add_argument("--target-yaw-col")
    fit.add_argument("--split-mode", choices=("time", "random"), default="time")
    fit.add_argument("--train-ratio", type=float, default=0.6)
    fit.add_argument("--validation-ratio", type=float, default=0.2)
    fit.add_argument("--split-seed", type=int, default=42)
    fit.add_argument("--disable-ransac", action="store_true")
    fit.add_argument("--ransac-sample-size", type=int, default=3)
    fit.add_argument("--ransac-min-inliers", type=int, default=20)
    fit.add_argument("--ransac-iterations", type=int, default=1000)
    fit.add_argument("--ransac-threshold", type=float, default=0.04, help="meters")
    fit.add_argument("--ransac-seed", type=int, default=42)
    fit.add_argument("--rbf-kernel", default="thin_plate_spline")
    fit.add_argument("--rbf-smoothing", type=float, default=0.001)
    fit.add_argument("--rbf-neighbors", type=int, default=64)
    fit.add_argument(
        "--model-selection-min-improvement-mm",
        type=float,
        default=0.1,
        help="minimum validation improvement required for RBF to replace SVD",
    )
    fit.add_argument("--scale-factor", type=float, default=32.0)
    fit.add_argument("--target-rmse-mm", type=float, default=4.0)
    fit.set_defaults(func=_fit_command)

    apply_parser = subparsers.add_parser("apply", help="apply a saved V5 artifact to a CSV")
    apply_parser.add_argument("artifact_dir")
    apply_parser.add_argument("csv")
    apply_parser.add_argument("output_csv")
    apply_parser.add_argument("--output-x-col", default="aligned_x")
    apply_parser.add_argument("--output-z-col", default="aligned_z")
    apply_parser.add_argument("--source-yaw-col")
    apply_parser.add_argument("--output-yaw-col", default="aligned_yaw")
    apply_parser.add_argument("--overwrite", action="store_true")
    apply_parser.set_defaults(func=_apply_command)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if getattr(args, "scale_factor", 1.0) <= 0:
            raise RegistrationError("scale factor must be positive")
        if getattr(args, "target_rmse_mm", 1.0) <= 0:
            raise RegistrationError("target RMSE must be positive")
        return int(args.func(args))
    except (RegistrationError, OSError, ValueError, KeyError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
