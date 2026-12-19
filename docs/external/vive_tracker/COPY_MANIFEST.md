# vive_tracker Copy Manifest

> This manifest describes the original local copy. The published repository keeps documentation under `docs/external/vive_tracker/` and omits recordings, local calibration data and generated reports.

## Source

- Source directory: `$MMRHP/../1_vive_tracker`
- Destination directory: `$MMRHP/external/vive_tracker`
- Copy date: 2026-07-08
- Copy mode: trimmed runtime/reference copy

The source directory was left unchanged. This copy is intended to keep the
tracker source code, configuration, documentation, calibration references, and
lightweight data needed for development inside `MMRHP_open`.

The upstream source still uses the original `1_vive_tracker` directory name.
The vendored copy in `MMRHP_open` intentionally drops the `1_` prefix.

## Included

- Runtime and calibration source directories:
  - `scripts/`
  - `auto_pose/`
  - `auto_tracker_app/`
  - `tracker_data_process/`
  - `compensation_area/`
  - `arduino/`
- Lightweight data and calibration inputs:
  - `data/`
  - `Affine_Transform/data/`
  - `Iteratively_process_data/data/`
- Release source/configuration files, excluding bulky raw and processed data.
- Top-level Markdown and PDF documentation.

## Excluded

- Python caches: `__pycache__/`, `*.pyc`
- Runtime logs: `logs/`, `*/log/`
- Zip archives: `*.zip`
- Large generated result directories:
  - `Affine_Transform/results*`
  - `Iteratively_process_data/results*`
- Large offline artifacts:
  - `sg_collect/processed_data`
  - `sg_collect/results`
  - `sg_collect/visualization_output`
  - `sg_collect/paper_figures`
  - `release/raw_data`
  - `release/processed_data*`
  - `release/sg/processed_data*`

## Notes

- The existing legacy package copy under `external/packages/` was not modified.
- If future tracker runs generate new logs, caches, archives, or result
  directories inside this copy, keep them untracked unless they are explicitly
  needed as source/reference material.
