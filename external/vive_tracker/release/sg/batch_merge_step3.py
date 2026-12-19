#!/usr/bin/env python3
import argparse
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

import pandas as pd


RMSE_RE = re.compile(r"Final RMSE \(All Data Model\):\s*([0-9.]+)mm")
INLIER_RE = re.compile(r"Training inliers:\s*(\d+)\s*\(([^)]+)\)")


@dataclass(frozen=True)
class TransformSpec:
    name: str
    description: str


def _swap_pair(df: pd.DataFrame, a: str, b: str) -> None:
    if a in df.columns and b in df.columns:
        df[[a, b]] = df[[b, a]]


def _apply_transform(df: pd.DataFrame, spec: TransformSpec) -> pd.DataFrame:
    df = df.copy()

    if spec.name == "orig":
        return df

    if spec.name in {"swap_laser", "swap_both"}:
        for a, b in [
            ("laser_x", "laser_z"),
            ("laser_x_distance", "laser_z_distance"),
            ("laser_x_corrected", "laser_z_corrected"),
            ("world_x", "world_z"),
        ]:
            _swap_pair(df, a, b)

    if spec.name in {"swap_tracker", "swap_both"}:
        for a, b in [
            ("tracker_x", "tracker_z"),
            ("x", "z"),
        ]:
            _swap_pair(df, a, b)

    raise_value = {"orig", "swap_laser", "swap_tracker", "swap_both"}
    if spec.name not in raise_value:
        raise ValueError(f"Unknown transform: {spec.name}")

    return df


def _run_step3(base_dir: Path, step3_script: Path, merged_csv: Path) -> dict:
    cmd = ["python3", str(step3_script), str(merged_csv)]
    proc = subprocess.run(cmd, cwd=str(base_dir), capture_output=True, text=True)
    out = (proc.stdout or "") + "\n" + (proc.stderr or "")

    rmse_m = RMSE_RE.search(out)
    inlier_m = INLIER_RE.search(out)
    return {
        "returncode": proc.returncode,
        "rmse_mm": float(rmse_m.group(1)) if rmse_m else None,
        "training_inliers": int(inlier_m.group(1)) if inlier_m else None,
        "training_inliers_pct": inlier_m.group(2) if inlier_m else None,
        "output_tail": "\n".join(out.splitlines()[-30:]),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Batch: transform normal/crossed CSVs, merge, run Step3, summarize RMSE"
    )
    parser.add_argument(
        "--normal",
        default="processed_data/final_coordinates_normal.csv",
        help="Normal final_coordinates CSV (relative to release/)",
    )
    parser.add_argument(
        "--crossed",
        default="processed_data/final_coordinates_crossed.csv",
        help="Crossed final_coordinates CSV (relative to release/)",
    )
    parser.add_argument(
        "--out-dir",
        default="processed_data/batch_merge_step3",
        help="Output folder under release/ to store merged variants",
    )
    parser.add_argument(
        "--step3-script",
        default="../Iteratively_process_data/release/ransac_svd_nl_img_release.py",
        help="Step3 script path (relative to release/)",
    )
    parser.add_argument(
        "--cases",
        nargs="*",
        default=[
            "orig+orig",
            "swap_laser+orig",
            "orig+swap_laser",
            "swap_laser+swap_laser",
        ],
        help=(
            "List of cases as '<normalTransform>+<crossedTransform>'. "
            "Transforms: orig, swap_laser, swap_tracker, swap_both"
        ),
    )
    args = parser.parse_args()

    release_dir = Path(__file__).resolve().parent.parent
    normal_csv = (release_dir / args.normal).resolve()
    crossed_csv = (release_dir / args.crossed).resolve()
    out_dir = (release_dir / args.out_dir).resolve()
    step3_script = (release_dir / args.step3_script).resolve()

    if not normal_csv.exists():
        raise SystemExit(f"normal csv not found: {normal_csv}")
    if not crossed_csv.exists():
        raise SystemExit(f"crossed csv not found: {crossed_csv}")
    if not step3_script.exists():
        raise SystemExit(f"step3 script not found: {step3_script}")

    out_dir.mkdir(parents=True, exist_ok=True)

    transforms = {
        "orig": TransformSpec("orig", "不变"),
        "swap_laser": TransformSpec(
            "swap_laser",
            "仅交换 LiDAR/laser 轴: laser_x<->laser_z (并同步 world_*, laser_*_distance, laser_*_corrected)",
        ),
        "swap_tracker": TransformSpec(
            "swap_tracker",
            "仅交换 Tracker 轴: tracker_x<->tracker_z (并同步 x<->z)",
        ),
        "swap_both": TransformSpec(
            "swap_both",
            "同时交换 laser 与 tracker 的 X/Z 轴(两边都交换)",
        ),
    }

    df_normal_src = pd.read_csv(normal_csv)
    df_crossed_src = pd.read_csv(crossed_csv)

    summary = []
    for case in args.cases:
        if "+" not in case:
            raise SystemExit(f"bad case format: {case} (expected A+B)")
        n_name, c_name = case.split("+", 1)
        if n_name not in transforms or c_name not in transforms:
            raise SystemExit(f"unknown transforms in case: {case}")

        n_spec = transforms[n_name]
        c_spec = transforms[c_name]

        case_dir = out_dir / f"normal_{n_name}__crossed_{c_name}"
        case_dir.mkdir(parents=True, exist_ok=True)

        df_n = _apply_transform(df_normal_src, n_spec)
        df_c = _apply_transform(df_crossed_src, c_spec)

        normal_out = case_dir / "final_coordinates_normal.csv"
        crossed_out = case_dir / "final_coordinates_crossed.csv"
        merged_out = case_dir / "final_coordinates.csv"
        df_n.to_csv(normal_out, index=False)
        df_c.to_csv(crossed_out, index=False)

        merged = pd.concat([df_n, df_c], ignore_index=True)
        if "timestamp" not in merged.columns:
            raise SystemExit(f"missing timestamp in merged columns: {merged.columns.tolist()}")
        merged = merged.sort_values("timestamp", ascending=True)
        merged.to_csv(merged_out, index=False)

        result = _run_step3(release_dir.parent, step3_script, merged_out)
        summary.append(
            {
                "case": case,
                "normal": n_name,
                "crossed": c_name,
                "rmse_mm": result["rmse_mm"],
                "returncode": result["returncode"],
                "training_inliers": result["training_inliers"],
                "training_inliers_pct": result["training_inliers_pct"],
                "merged_csv": str(merged_out),
                "normal_desc": n_spec.description,
                "crossed_desc": c_spec.description,
                "output_tail": result["output_tail"],
            }
        )

    # Print a compact report
    print("\n=== Batch results (All Data Model RMSE) ===")
    for row in summary:
        print(
            f"case={row['case']}  rmse_mm={row['rmse_mm']}  "
            f"inliers={row['training_inliers']}({row['training_inliers_pct']})  "
            f"code={row['returncode']}"
        )
        print(f"  normal:  {row['normal']} -> {row['normal_desc']}")
        print(f"  crossed: {row['crossed']} -> {row['crossed_desc']}")
        print(f"  merged:  {row['merged_csv']}")
        if row["returncode"] != 0:
            print("  ---- output tail ----")
            print(row["output_tail"])
            print("  ---------------------")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
