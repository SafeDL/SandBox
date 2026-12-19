# Vive Tracker Registration V5

V5 is an independent successor to the fourth-generation
`release/ransac_svd_nl_img_release.py`. The V4 files are intentionally left
unchanged.

## Main differences from V4

- Defaults to contiguous time-based train/validation/test splits.
- Uses validation data to select among SVD, SVD+RBF(all points), and
  SVD+RBF(RANSAC inliers); the test split is used once for final evaluation.
- Refits the selected model on train+validation before testing.
- Includes the SVD baseline in model selection.
- Keeps SVD unless a nonlinear candidate improves validation RMSE by at least
  0.1 mm (configurable with `--model-selection-min-improvement-mm`).
- Saves a reconstructable numeric artifact (`manifest.json` and
  `model_arrays.npz`) rather than only saving the SVD matrix.
- Supports applying the saved artifact to another CSV.
- Uses a consistent default scale factor of 32.
- Returns exit code `2` for invalid inputs/failures and `3` when registration
  completes but misses the requested RMSE target.
- Optionally calibrates a circular yaw offset when both source and target yaw
  columns are provided. Without both columns the artifact declares itself
  position-only.

## Fit

The [V5 implementation](../../../../../external/vive_tracker/Iteratively_process_data/v5/) requires a locally collected input CSV. The sample paths below refer to the source tree.

From the repository root:

```bash
export MMRHP=${MMRHP:-$(git rev-parse --show-toplevel)}
python3 "$MMRHP/external/vive_tracker/Iteratively_process_data/v5/registration_v5.py" fit \
  "$MMRHP/external/vive_tracker/Iteratively_process_data/data/final_coordinates.csv"
```

Or use the SG wrapper without copying the input into a fixed shared path:

```bash
python3 "$MMRHP/external/vive_tracker/release/sg/run_step3_registration_v5.py" \
  "$MMRHP/external/vive_tracker/release/processed_data/final_coordinates.csv" \
  --split-mode time --scale-factor 32
```

The default artifact directory is:

```text
$MMRHP/external/vive_tracker/Iteratively_process_data/results/v5/run_<timestamp>/
```

Important files:

- `manifest.json`: configuration, selected model, validation metrics, untouched
  test metrics, coordinate policy, and success state.
- `model_arrays.npz`: rigid matrix plus RBF control points/residuals when the
  selected model is nonlinear.
- `split_indices.npz`: exact train/validation/test indices for auditability.
- `summary.txt`: concise human-readable outcome.

To calibrate yaw as well as position, provide paired yaw columns:

```bash
python3 registration_v5.py fit final_coordinates.csv \
  --source-yaw-col tracker_yaw --target-yaw-col reference_yaw
```

## Apply an artifact

```bash
python3 registration_v5.py apply \
  /path/to/v5/artifact \
  /path/to/input.csv \
  /path/to/aligned.csv
```

The output adds `aligned_x` and `aligned_z`. A yaw-calibrated artifact also
adds `aligned_yaw`.

## Tests

```bash
python3 -m pytest \
  "$MMRHP/external/vive_tracker/Iteratively_process_data/v5/test_registration_v5.py"
```
