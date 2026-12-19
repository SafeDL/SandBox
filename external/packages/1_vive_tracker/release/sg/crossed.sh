#!/usr/bin/env bash
set -euo pipefail

# Run Step1 (collect) for CROSSED, rename newest NPZ, then run Step2 and export final_coordinates_crossed.csv

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RELEASE_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

RAW_DIR="$RELEASE_DIR/raw_data"
OUT_DIR_CROSSED="$RELEASE_DIR/processed_data_crossed"
EXPORT_DIR="$RELEASE_DIR/processed_data"

mkdir -p "$RAW_DIR" "$OUT_DIR_CROSSED" "$EXPORT_DIR"

echo "[crossed] Step1: collecting... (press 's' to start, 'e' to end+save, then quit)"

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
  echo "[crossed] ERROR: no .npz found under $RAW_DIR"
  exit 2
fi

if [[ -n "$before_latest" && "$after_latest" == "$before_latest" ]]; then
  echo "[crossed] WARNING: newest npz did not change; using: $after_latest"
fi

crossed_npz="$RAW_DIR/crossed.npz"
if [[ -e "$crossed_npz" ]]; then
  ts="$(date +%Y%m%d_%H%M%S)"
  mv -v "$crossed_npz" "$RAW_DIR/crossed_${ts}.npz"
fi
mv -v "$after_latest" "$crossed_npz"

echo "[crossed] Step2: processing $crossed_npz"
python3 -u sg/process_data_enhanced3.py "$crossed_npz" -c "$SCRIPT_DIR/process_config_crossed.json"

latest_run="$(ls -1dt "$OUT_DIR_CROSSED"/run_* 2>/dev/null | head -n 1 || true)"
if [[ -z "$latest_run" || ! -f "$latest_run/final_coordinates.csv" ]]; then
  echo "[crossed] ERROR: cannot find $OUT_DIR_CROSSED/run_*/final_coordinates.csv"
  exit 2
fi

cp -v "$latest_run/final_coordinates.csv" "$EXPORT_DIR/final_coordinates_crossed.csv"

echo "[crossed] OK: wrote $EXPORT_DIR/final_coordinates_crossed.csv"
