#!/usr/bin/env bash
set -euo pipefail

# Run Step1 (collect) for NORMAL, rename newest NPZ, then run Step2 and export final_coordinates_normal.csv

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RELEASE_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

RAW_DIR="$RELEASE_DIR/raw_data"
OUT_DIR_NORMAL="$RELEASE_DIR/processed_data_normal"
EXPORT_DIR="$RELEASE_DIR/processed_data"

mkdir -p "$RAW_DIR" "$OUT_DIR_NORMAL" "$EXPORT_DIR"

echo "[normal] Step1: collecting... (press 's' to start, 'e' to end+save, then quit)"

before_latest=""
if ls -1t "$RAW_DIR"/*.npz >/dev/null 2>&1; then
  before_latest="$(ls -1t "$RAW_DIR"/*.npz | head -n 1)"
fi

cd "$RELEASE_DIR"
python3 -u sg/collect_data.py

after_latest=""
if ls -1t "$RAW_DIR"/*.npz >/dev/null 2>&1; then
  after_latest="$(ls -1t "$RAW_DIR"/*.npz | head -n 1)"
fi

if [[ -z "$after_latest" ]]; then
  echo "[normal] ERROR: no .npz found under $RAW_DIR"
  exit 2
fi

if [[ -n "$before_latest" && "$after_latest" == "$before_latest" ]]; then
  echo "[normal] WARNING: newest npz did not change; using: $after_latest"
fi

normal_npz="$RAW_DIR/normal.npz"
if [[ -e "$normal_npz" ]]; then
  ts="$(date +%Y%m%d_%H%M%S)"
  mv -v "$normal_npz" "$RAW_DIR/normal_${ts}.npz"
fi
mv -v "$after_latest" "$normal_npz"

echo "[normal] Step2: processing $normal_npz"
python3 -u sg/process_data_enhanced3.py "$normal_npz" -c "$SCRIPT_DIR/process_config_normal.json"

latest_run="$(ls -1dt "$OUT_DIR_NORMAL"/run_* 2>/dev/null | head -n 1 || true)"
if [[ -z "$latest_run" || ! -f "$latest_run/final_coordinates.csv" ]]; then
  echo "[normal] ERROR: cannot find $OUT_DIR_NORMAL/run_*/final_coordinates.csv"
  exit 2
fi

cp -v "$latest_run/final_coordinates.csv" "$EXPORT_DIR/final_coordinates_normal.csv"

echo "[normal] OK: wrote $EXPORT_DIR/final_coordinates_normal.csv"
