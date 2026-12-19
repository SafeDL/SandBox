#!/usr/bin/env bash
set -euo pipefail

# Merge exported final_coordinates_normal/crossed.csv.
# Optional: run Step3 after merge.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RELEASE_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

NORMAL_CSV_DEFAULT="$RELEASE_DIR/processed_data/final_coordinates_normal.csv"
CROSSED_CSV_DEFAULT="$RELEASE_DIR/processed_data/final_coordinates_crossed.csv"
OUT_DEFAULT="$RELEASE_DIR/processed_data/final_coordinates.csv"

run_step3=0
normal_csv="$NORMAL_CSV_DEFAULT"
crossed_csv="$CROSSED_CSV_DEFAULT"
out_csv="$OUT_DEFAULT"

usage() {
  cat <<EOF
Usage:
  sg/merge.sh [--normal <csv>] [--crossed <csv>] [-o <out.csv>] [--step3]

Defaults:
  --normal   $NORMAL_CSV_DEFAULT
  --crossed  $CROSSED_CSV_DEFAULT
  -o         $OUT_DEFAULT

Options:
  --step3    After merge, run Step3 registration (copies to Iteratively_process_data/data/final_coordinates.csv)
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --normal)
      normal_csv="$2"; shift 2;;
    --crossed)
      crossed_csv="$2"; shift 2;;
    -o|--output)
      out_csv="$2"; shift 2;;
    --step3)
      run_step3=1; shift;;
    -h|--help)
      usage; exit 0;;
    *)
      echo "Unknown arg: $1"; usage; exit 2;;
  esac
done

cd "$RELEASE_DIR"

python3 -u sg/merge_final_coordinates.py "$normal_csv" "$crossed_csv" -o "$out_csv"

if [[ $run_step3 -eq 1 ]]; then
  python3 -u sg/run_step3_registration.py "$out_csv"
fi
