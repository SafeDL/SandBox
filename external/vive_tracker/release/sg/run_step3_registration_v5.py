#!/usr/bin/env python3
"""Run V5 registration directly on a merged final_coordinates CSV."""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys


def main() -> int:
    parser = argparse.ArgumentParser(description="Run fifth-generation Vive Tracker registration")
    parser.add_argument("final_csv", help="merged final_coordinates.csv")
    parser.add_argument("--output-dir", help="new V5 artifact directory")
    args, extra = parser.parse_known_args()

    script_dir = Path(__file__).resolve().parent
    vive_tracker_dir = script_dir.parent.parent
    v5_script = vive_tracker_dir / "Iteratively_process_data" / "v5" / "registration_v5.py"
    final_csv = Path(args.final_csv).expanduser().resolve()
    if not final_csv.is_file():
        print(f"ERROR: input CSV not found: {final_csv}", file=sys.stderr)
        return 2
    if not v5_script.is_file():
        print(f"ERROR: V5 script not found: {v5_script}", file=sys.stderr)
        return 2

    command = [sys.executable, "-u", str(v5_script), "fit", str(final_csv)]
    if args.output_dir:
        command.extend(("--output-dir", str(Path(args.output_dir).expanduser().resolve())))
    command.extend(extra)
    print("Running:", " ".join(command), flush=True)
    return subprocess.run(command).returncode


if __name__ == "__main__":
    raise SystemExit(main())
