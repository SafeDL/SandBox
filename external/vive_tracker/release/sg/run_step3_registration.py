#!/usr/bin/env python3
import argparse
import os
import shutil
import subprocess
import sys


def main() -> int:
    parser = argparse.ArgumentParser(description="Copy final_coordinates.csv into Iteratively_process_data and run Step3 registration")
    parser.add_argument("final_csv", help="Path to merged final_coordinates.csv")
    parser.add_argument(
        "--step3-script",
        default="ransac_svd_nl_img_release.py",
        help="Step3 script filename under Iteratively_process_data/release/",
    )
    args = parser.parse_args()

    script_dir = os.path.dirname(os.path.abspath(__file__))
    release_dir = os.path.abspath(os.path.join(script_dir, ".."))
    vive_pkg_dir = os.path.abspath(os.path.join(release_dir, ".."))
    iter_dir = os.path.join(vive_pkg_dir, "Iteratively_process_data")

    dst_csv = os.path.join(iter_dir, "data", "final_coordinates.csv")
    step3_script = os.path.join(iter_dir, "release", args.step3_script)

    if not os.path.exists(args.final_csv):
        print(f"ERROR: input CSV not found: {args.final_csv}")
        return 2
    if not os.path.exists(step3_script):
        print(f"ERROR: step3 script not found: {step3_script}")
        return 2

    os.makedirs(os.path.dirname(dst_csv), exist_ok=True)
    shutil.copy2(args.final_csv, dst_csv)
    print(f"Copied to: {dst_csv}")

    cmd = [sys.executable, "-u", step3_script]
    print("Running:", " ".join(cmd))
    completed = subprocess.run(cmd)
    return completed.returncode


if __name__ == "__main__":
    raise SystemExit(main())
