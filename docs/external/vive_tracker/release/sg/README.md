# sg pipeline usage

Two common workflows:

**A) Single run (3 steps)**
1) `collect_data.py`: collect raw LiDAR + Vive Tracker data into one `.npz`.
2) `process_data_enhanced3.py`: process that `.npz` and produce `final_coordinates.csv`.
3) `Iteratively_process_data/release/ransac_svd_nl_img_release.py`: compute translation/registration (RANSAC + SVD + deformation).

**B) Normal + crossed (recommended; 5 steps)**
1) Collect **normal** → `normal.npz`
2) Collect **crossed** → `crossed.npz`
3) Process `normal.npz` → `final_coordinates_normal.csv`
4) Process `crossed.npz` → `final_coordinates_crossed.csv`
5) Merge the two CSVs by timestamp → `final_coordinates.csv`, then run Step-3 registration

## What each script does

### `collect_data.py` (pure collection)
- Connects to:
  - A69 LiDAR via serial (default `/dev/ttyUSB0`, 9600 baud)
  - Vive Tracker via `ViveTrackerModule` (OpenVR)
- Runs three threads:
  - LiDAR polling (target Hz)
  - tracker polling (target Hz)
  - queue aggregation into in-memory lists
- Saves one compressed NPZ containing:
  - `lidar_data`: structured array with fields:
    - `timestamp` (float seconds, `time.time()`)
    - `request_time`
    - `distance_2`, `distance_3` (meters)
    - `latency_ms`
  - `tracker_data`: structured array with fields:
    - `timestamp` (float seconds, `time.time()`)
    - `request_time`
    - `x`, `y`, `z` (meters)
    - `roll`, `pitch`, `yaw` (**degrees**, see “Angle units”)
    - `latency_ms`
  - `metadata`: dict (start/end time, duration, sample counts, config snapshot)

Keyboard controls:
- `s`: start collection
- `e`: end collection and save
- `t`: print status
- `q` or `Esc`: quit

### `process_data_enhanced3.py` (processing)
Main steps inside `IndustrialDataProcessor.process()`:
1. **Preprocess LiDAR**: remove stationary windows (state-machine based)
2. **Synchronize** LiDAR ↔ tracker by timestamp tolerance
   - position: linear interpolation
   - angles: nearest-neighbor if `disable_angle_interpolation=true`
3. **Median filter** (optional): de-spike key channels
4. **Pose stability filter** (optional): keep points whose angles are near the dominant bin mean
5. **Segmentation** by time gaps
6. **Savitzky–Golay filtering** per segment
7. **Physical correction + coordinate transform** (optional)
8. **Save CSVs + plots + report** into a timestamped output directory

Outputs are written to:
- `${output.output_dir}/run_<timestamp>/`

By default, `output.output_dir` is `processed_data` **relative to where you launch the command**.
The provided example configs set it to `processed_data_normal` / `processed_data_crossed`.

Typical outputs (inside the run directory):
- `processing.log`
- `synchronized_data.csv` (optional)
- `filtered_data.csv` (optional)
- `final_coordinates.csv` (if physical correction enabled)
- `*.png` plots and `interactive_enhanced_results.html` (if enabled)
- `comprehensive_analysis_report.txt`

## Configuration

### Collection config: `config.json`
Used by `collect_data.py`.
- `serial_port`, `baud_rate`
- `tracker_name` (e.g. `tracker_1`)
- `lidar_target_hz`, `tracker_target_hz`
- `output_dir` (where `.npz` is saved)

Note: `collection_timeout` exists but is not enforced by the script.

### Processing config (IMPORTANT)
Used by `process_data_enhanced3.py` via `-c/--config`.

Config path resolution:
- If you pass an absolute path, it is used directly.
- If you pass a relative path, it is resolved **relative to your current working directory first**; if not found, it falls back to the script directory.

To avoid confusion, always pass an explicit config path.

The [SG source directory](../../../../../external/vive_tracker/release/sg/) includes both example configurations.
- `sg/process_config_normal.json`
- `sg/process_config_crossed.json`

Normal vs crossed definition (Sandbox 摆放/数据映射约定):
- See [Normal vs Crossed](normal_vs_crossed.md).

Key groups (same schema as the script’s defaults):
- `preprocessing.*`
- `synchronization.*`
- `pose_filtering.*`
- `segmentation.*`
- `filtering.*`
- `physical_correction.*`
- `visualization.*`
- `output.*`

## Angle units

`ViveTrackerModule` in this repo returns Euler angles in **degrees**:
- `get_pose_euler()` → `convert_to_euler()` uses `180/pi * atan2(...)`.

Therefore:
- `collect_data.py` stores `roll/pitch/yaw` in **degrees**.
- `process_data_enhanced3.py` expects degrees when it does `np.radians(df['yaw'])`.

So: **No rad/deg mismatch** is expected *as long as you import the repo’s `vive_tracker.py` implementation*.

## How to run

## Convenience shell scripts

These scripts live in `sg/` and are meant to be run from anywhere (they `cd` into `release/` internally):

```bash
# Step1+Step2 (normal)
bash sg/normal.sh

# Step1+Step2 (crossed)
bash sg/crossed.sh

# Merge (and optionally Step3)
bash sg/merge.sh
bash sg/merge.sh --step3
```

### 1) Collect raw data
From a shell, run in a way that `vive_tracker.py` is importable. One simple approach is to run from `$MMRHP/external/vive_tracker/release/` so `vive_tracker.py` is on the module path.

```bash
export MMRHP=${MMRHP:-$(git rev-parse --show-toplevel)}
cd "$MMRHP/external/vive_tracker/release"
python3 -u sg/collect_data.py
```

- Edit `sg/config.json` first if needed.
- Press `s` to start, `e` to stop and write an NPZ into `output_dir` (default: `raw_data/`).

### 2) Process an NPZ (single run)
```bash
export MMRHP=${MMRHP:-$(git rev-parse --show-toplevel)}
cd "$MMRHP/external/vive_tracker/release"
python3 -u sg/process_data_enhanced3.py raw_data/raw_data_YYYYmmdd_HHMMSS.npz
```

Optional config (recommended):
```bash
python3 -u sg/process_data_enhanced3.py raw_data/raw_data_YYYYmmdd_HHMMSS.npz -c sg/process_config_normal.json
```

### 2') Process NPZ twice (normal + crossed)

```bash
export MMRHP=${MMRHP:-$(git rev-parse --show-toplevel)}
cd "$MMRHP/external/vive_tracker/release"

# normal
python3 -u sg/process_data_enhanced3.py raw_data/normal.npz \
  -c sg/process_config_normal.json

# crossed
python3 -u sg/process_data_enhanced3.py raw_data/crossed.npz \
  -c sg/process_config_crossed.json
```

Each run creates its own output folder (the provided configs write into different output dirs). Copy/rename the produced CSVs so you can merge them:

```bash
# Replace run_... with your real folders
cp processed_data_normal/run_YYYYmmdd_HHMMSS/final_coordinates.csv processed_data/final_coordinates_normal.csv
cp processed_data_crossed/run_YYYYmmdd_HHMMSS/final_coordinates.csv processed_data/final_coordinates_crossed.csv
```

### 2'') Merge `final_coordinates_*.csv` into one `final_coordinates.csv`

If you used the correct normal/crossed configs above, **no column swap** should be needed.

```bash
python3 - <<'PY'
import pandas as pd

normal = 'processed_data/final_coordinates_normal.csv'
crossed = 'processed_data/final_coordinates_crossed.csv'
out = 'processed_data/final_coordinates.csv'

df = pd.concat([pd.read_csv(normal), pd.read_csv(crossed)], ignore_index=True)
df = df.sort_values('timestamp', ascending=True)
df.to_csv(out, index=False)
print('Wrote:', out, 'rows=', len(df))
PY
```

Alternatively, use the [merge script](../../../../../external/vive_tracker/release/sg/merge_final_coordinates.py).

```bash
export MMRHP=${MMRHP:-$(git rev-parse --show-toplevel)}
cd "$MMRHP/external/vive_tracker/release"
python3 -u sg/merge_final_coordinates.py \
  processed_data/final_coordinates_normal.csv \
  processed_data/final_coordinates_crossed.csv \
  -o processed_data/final_coordinates.csv
```

### 3) Compute translation / registration (RANSAC + SVD + deformation)

`ransac_svd_nl_img_release.py` reads:
- `$MMRHP/external/vive_tracker/Iteratively_process_data/data/final_coordinates.csv`

So you need to copy the Step-2 output `final_coordinates.csv` into that location, then run the script.

Manual way:
```bash
# Example: suppose Step-2 output is processed_data/run_YYYYmmdd_HHMMSS/final_coordinates.csv
export MMRHP=${MMRHP:-$(git rev-parse --show-toplevel)}
cd "$MMRHP/external/vive_tracker"
cp release/processed_data/run_YYYYmmdd_HHMMSS/final_coordinates.csv Iteratively_process_data/data/final_coordinates.csv

# normal+crossed merged case (if you produced release/processed_data/final_coordinates.csv)
# cp release/processed_data/final_coordinates.csv Iteratively_process_data/data/final_coordinates.csv

python3 -u Iteratively_process_data/release/ransac_svd_nl_img_release.py
```

Outputs:
- A new folder under `$MMRHP/external/vive_tracker/Iteratively_process_data/results/` named like:
  - `Enhanced_RANSAC_SVD_Deformation_<timestamp>_..._final_coordinates.csv/`
  - containing `log/tracker_process.log`, `enhanced_registration_summary.txt`, `results/` (matrices/summaries), etc.

Note: older docs mentioned a helper script `sg/run_step3_compute_translate.py`, but it is not present in this folder.

Instead, use:

```bash
export MMRHP=${MMRHP:-$(git rev-parse --show-toplevel)}
cd "$MMRHP/external/vive_tracker/release"
python3 -u sg/run_step3_registration.py processed_data/final_coordinates.csv
```

Or run the whole normal+crossed pipeline (Step2→merge→Step3) in one command:

```bash
export MMRHP=${MMRHP:-$(git rev-parse --show-toplevel)}
cd "$MMRHP/external/vive_tracker/release"
python3 -u sg/run_pipeline_normal_crossed.py raw_data/normal.npz raw_data/crossed.npz
```

## Dependencies (runtime)

Typical Python packages:
- collection: `numpy`, `pyserial`, `pynput`
- processing: `numpy`, `scipy`, `pandas`, `matplotlib`, `plotly`
- tracker: `openvr` and a working SteamVR/OpenVR runtime

Hardware/runtime prerequisites:
- LiDAR available at the configured serial port
- Vive tracker visible to OpenVR and named like `tracker_1` in `ViveTrackerModule.devices`

## Known pitfalls (practical)

- **Config file path pitfall**: `-c process_config.json` is resolved relative to your current directory. Prefer `-c sg/process_config_normal.json` (or an absolute path).
- **Missing-config bug**: if the config file does not exist, current code may crash before logging is initialized (it calls `self.logger` too early). Workaround: ensure the config file exists before running.
- **Empty data edge cases**: if LiDAR or tracker arrays are empty, `synchronize_data()` can index `[0]` and crash.
- **Outlier logic**: `is_outlier()` checks only `[distance_2, distance_3]` at a single timestamp; it may reject valid points if the two channels differ a lot.
- **Repeated collections**: `start_collection()` clears lists but does not explicitly clear queues; small cross-run mixing is possible if previous run left items queued.
