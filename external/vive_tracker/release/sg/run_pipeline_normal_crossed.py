#!/usr/bin/env python3
import argparse
import glob
import os
import subprocess
import sys


def _find_latest_run_dir(base_dir: str) -> str:
    runs = sorted(glob.glob(os.path.join(base_dir, "run_*")))
    if not runs:
        raise FileNotFoundError(f"no run_* folders under: {base_dir}")
    return runs[-1]


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Step2 for normal+crossed, merge final_coordinates, then run Step3")
    parser.add_argument("normal_npz", help="normal NPZ")
    parser.add_argument("crossed_npz", help="crossed NPZ")
    parser.add_argument(
        "--cfg-normal",
        default="process_config_normal.json",
        help="Config for normal (relative to sg/ by default)",
    )
    parser.add_argument(
        "--cfg-crossed",
        default="process_config_crossed.json",
        help="Config for crossed (relative to sg/ by default)",
    )
    parser.add_argument(
        "--merged-out",
        default="processed_data/final_coordinates.csv",
        help="Merged output CSV path",
    )
    args = parser.parse_args()

    sg_dir = os.path.dirname(os.path.abspath(__file__))
    release_dir = os.path.dirname(sg_dir)
    step2_script = os.path.join(sg_dir, "process_data_enhanced3.py")
    merge_script = os.path.join(sg_dir, "merge_final_coordinates.py")
    step3_wrapper = os.path.join(sg_dir, "run_step3_registration.py")

    cfg_normal = args.cfg_normal if os.path.isabs(args.cfg_normal) else os.path.join(sg_dir, args.cfg_normal)
    cfg_crossed = args.cfg_crossed if os.path.isabs(args.cfg_crossed) else os.path.join(sg_dir, args.cfg_crossed)

    def run(cmd):
        print("Running:", " ".join(cmd))
        return subprocess.run(cmd, check=True, cwd=release_dir)

    run([sys.executable, "-u", step2_script, args.normal_npz, "-c", cfg_normal])
    run([sys.executable, "-u", step2_script, args.crossed_npz, "-c", cfg_crossed])

    # The example configs write into processed_data_normal/ and processed_data_crossed/
    normal_run_dir = _find_latest_run_dir(os.path.join(release_dir, "processed_data_normal"))
    crossed_run_dir = _find_latest_run_dir(os.path.join(release_dir, "processed_data_crossed"))

    normal_csv = os.path.join(normal_run_dir, "final_coordinates.csv")
    crossed_csv = os.path.join(crossed_run_dir, "final_coordinates.csv")

    os.makedirs(os.path.dirname(args.merged_out) or ".", exist_ok=True)
    run([sys.executable, "-u", merge_script, normal_csv, crossed_csv, "-o", args.merged_out])

    run([sys.executable, "-u", step3_wrapper, args.merged_out])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
