#!/usr/bin/env python3
import argparse
import pandas as pd


def _swap_distance_columns(df: pd.DataFrame) -> pd.DataFrame:
    if "distance_2" in df.columns and "distance_3" in df.columns:
        df = df.copy()
        df[["distance_2", "distance_3"]] = df[["distance_3", "distance_2"]]
    return df


def main() -> int:
    parser = argparse.ArgumentParser(description="Merge two final_coordinates CSVs and sort by timestamp")
    parser.add_argument("csv_a", help="First CSV (e.g., normal)")
    parser.add_argument("csv_b", help="Second CSV (e.g., crossed)")
    parser.add_argument("-o", "--output", default="final_coordinates.csv", help="Output CSV path")
    parser.add_argument(
        "--swap-b-distance2-3",
        action="store_true",
        help="Swap distance_2/distance_3 columns for csv_b before merging (legacy mode)",
    )
    args = parser.parse_args()

    df_a = pd.read_csv(args.csv_a)
    df_b = pd.read_csv(args.csv_b)
    if args.swap_b_distance2_3:
        df_b = _swap_distance_columns(df_b)

    merged = pd.concat([df_a, df_b], ignore_index=True)
    if "timestamp" not in merged.columns:
        raise SystemExit(f"missing 'timestamp' column; columns={merged.columns.tolist()}")

    merged = merged.sort_values("timestamp", ascending=True)
    merged.to_csv(args.output, index=False)
    print(f"Wrote: {args.output} rows={len(merged)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
