#!/usr/bin/env python3
# r2v_analyzer.py
#
# Dedicated analyzer for R2V three-part latency:
#   ΔT_ingest = τ_write_tail − τ_G
#   ΔT_adv    = τ_frame_start − τ_write_tail
#   ΔT_sense  = τ_SENSE − τ_frame_start
#   ΔT_R2V    = τ_SENSE − τ_G  (closure check)
#
# Input CSV schema (support either):
#   A) Raw endpoints (ns): Tau_G_ns, Tau_WriteTail_ns, Tau_FrameStart_ns, Tau_SENSE_ns
#   B) Derived metrics (ms): DeltaT_ingest_ms, DeltaT_adv_ms, DeltaT_sense_ms, DeltaT_R2V_ms
#
# Optional helpful columns if present will be carried through:
#   Correlation_ID, Carla_Frame_ID, Match_Quality, Notes
#
# Outputs:
#   - statistics JSON
#   - textual report
#   - plots: stacked composition, distributions, time series
#   - exported CSV for control/CTE analysis with r2v_advancing_ms and r2v_total_latency_ms

import argparse
import os
import sys
import json
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# Default thresholds (tunable)
DEFAULT_THRESHOLDS = {
    'total_p99_ms': 120.0,   # P99 of total (R2V)
    'ingest_mean_ms': 40.0,  # mean of ΔT_ingest
    'adv_p95_ms': 60.0,      # P95 of ΔT_adv (核心：推进耗时)
    'sense_mean_ms': 40.0,   # mean of ΔT_sense
    'closure_abs_max_ms': 0.5  # 绝对闭合误差上限（ms）
}


def ensure_dirs():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    results_dir = os.path.join(base_dir, "results")
    analysis_dir = os.path.join(results_dir, f"r2v_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
    os.makedirs(analysis_dir, exist_ok=True)
    return base_dir, results_dir, analysis_dir


def detect_schema(cols: set):
    raw = {'Tau_G_ns', 'Tau_WriteTail_ns', 'Tau_FrameStart_ns', 'Tau_SENSE_ns'}
    derived = {'DeltaT_ingest_ms', 'DeltaT_adv_ms', 'DeltaT_sense_ms', 'DeltaT_R2V_ms'}
    if raw.issubset(cols):
        return 'raw'
    if derived.issubset(cols):
        return 'derived'
    return 'unknown'


def derive_from_raw(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d['DeltaT_ingest_ms'] = (d['Tau_WriteTail_ns']  - d['Tau_G_ns'])         / 1e6
    d['DeltaT_adv_ms']    = (d['Tau_FrameStart_ns'] - d['Tau_WriteTail_ns']) / 1e6
    d['DeltaT_sense_ms']  = (d['Tau_SENSE_ns']      - d['Tau_FrameStart_ns'])/ 1e6
    d['DeltaT_R2V_ms']    = (d['Tau_SENSE_ns']      - d['Tau_G_ns'])         / 1e6
    d['Closure_Error_ms'] = d['DeltaT_R2V_ms'] - (d['DeltaT_ingest_ms'] + d['DeltaT_adv_ms'] + d['DeltaT_sense_ms'])
    # Basic ordering validity
    d['Sequence_Valid'] = (d['Tau_G_ns'] < d['Tau_WriteTail_ns']) & (d['Tau_WriteTail_ns'] < d['Tau_FrameStart_ns']) & (d['Tau_FrameStart_ns'] < d['Tau_SENSE_ns'])
    return d


def ensure_metrics(df: pd.DataFrame) -> pd.DataFrame:
    cols = set(df.columns)
    schema = detect_schema(cols)
    if schema == 'unknown':
        raise ValueError("Input CSV is not recognized as R2V schema. Need Tau_*_ns or DeltaT_*_ms columns.")
    if schema == 'raw':
        df2 = derive_from_raw(df)
    else:
        df2 = df.copy()
        # If closure not present and raw endpoints exist, compute closure
        if 'Closure_Error_ms' not in df2.columns and {'Tau_G_ns', 'Tau_WriteTail_ns', 'Tau_FrameStart_ns', 'Tau_SENSE_ns'}.issubset(cols):
            tmp = derive_from_raw(df2)
            df2['Closure_Error_ms'] = tmp['Closure_Error_ms']
        # If Sequence_Valid missing, assume True (no raw endpoints to verify strictly)
        if 'Sequence_Valid' not in df2.columns:
            df2['Sequence_Valid'] = True
    # Standard aliases for plotting
    df2['R2V_Total_ms'] = df2['DeltaT_R2V_ms']
    df2['Advancing_ms'] = df2['DeltaT_adv_ms']
    df2['Ingest_ms']    = df2['DeltaT_ingest_ms']
    df2['Sense_ms']     = df2['DeltaT_sense_ms']
    return df2


def compute_stats(series: pd.Series):
    s = series.dropna().astype(float)
    if len(s) == 0:
        return {k: np.nan for k in ['count','mean','median','std','min','max','p90','p95','p99']}
    return {
        'count': int(len(s)),
        'mean': float(s.mean()),
        'median': float(s.median()),
        'std': float(s.std(ddof=1)) if len(s) > 1 else 0.0,
        'min': float(s.min()),
        'max': float(s.max()),
        'p90': float(s.quantile(0.90)),
        'p95': float(s.quantile(0.95)),
        'p99': float(s.quantile(0.99))
    }


def summarize(df: pd.DataFrame, out_dir: str, thresholds: dict):
    stats = {
        'Ingest_ms':   compute_stats(df['Ingest_ms']),
        'Advancing_ms':compute_stats(df['Advancing_ms']),
        'Sense_ms':    compute_stats(df['Sense_ms']),
        'R2V_Total_ms':compute_stats(df['R2V_Total_ms']),
        'Closure_Error_ms': compute_stats(df['Closure_Error_ms']) if 'Closure_Error_ms' in df.columns else None
    }

    # Assessment
    checks = [
        ("Total P99", stats['R2V_Total_ms']['p99'] < thresholds['total_p99_ms'], stats['R2V_Total_ms']['p99'], thresholds['total_p99_ms'], "ms"),
        ("Ingest Mean", stats['Ingest_ms']['mean'] < thresholds['ingest_mean_ms'], stats['Ingest_ms']['mean'], thresholds['ingest_mean_ms'], "ms"),
        ("Advancing P95", stats['Advancing_ms']['p95'] < thresholds['adv_p95_ms'], stats['Advancing_ms']['p95'], thresholds['adv_p95_ms'], "ms"),
        ("Sense Mean", stats['Sense_ms']['mean'] < thresholds['sense_mean_ms'], stats['Sense_ms']['mean'], thresholds['sense_mean_ms'], "ms"),
    ]
    if 'Closure_Error_ms' in df.columns:
        checks.append(("Closure |abs|max", abs(stats['Closure_Error_ms']['max']) < thresholds['closure_abs_max_ms'],
                       abs(stats['Closure_Error_ms']['max']), thresholds['closure_abs_max_ms'], "ms"))

    passed = sum(1 for _, ok, _, _, _ in checks if ok)
    overall = f"{passed}/{len(checks)} passed"

    # Save JSON
    summary = {
        'generated_at': datetime.now().isoformat(),
        'records_total': int(len(df)),
        'records_valid_seq': int(df['Sequence_Valid'].sum()) if 'Sequence_Valid' in df.columns else int(len(df)),
        'stats': stats,
        'thresholds': thresholds,
        'assessment': {
            'items': [
                {'name': name, 'pass': bool(ok), 'value': float(val) if val == val else None, 'threshold': thr, 'unit': unit}
                for name, ok, val, thr, unit in checks
            ],
            'overall': overall
        }
    }
    with open(os.path.join(out_dir, "r2v_statistics.json"), 'w') as f:
        json.dump(summary, f, indent=2)

    # Save text report
    lines = []
    lines.append("="*80)
    lines.append("R2V Three-part Latency Report")
    lines.append("="*80)
    lines.append(f"Records: {len(df)} | Valid sequence: {summary['records_valid_seq']}")
    lines.append("")
    def fmt(name, st):
        return (f"{name:<18} mean={st['mean']:.2f}ms  median={st['median']:.2f}ms  std={st['std']:.2f}  "
                f"p90={st['p90']:.2f}ms  p95={st['p95']:.2f}ms  p99={st['p99']:.2f}ms  max={st['max']:.2f}ms")
    lines.append(fmt("ΔT_ingest", stats['Ingest_ms']))
    lines.append(fmt("ΔT_adv (Advancing)", stats['Advancing_ms']))
    lines.append(fmt("ΔT_sense", stats['Sense_ms']))
    lines.append(fmt("ΔT_R2V Total", stats['R2V_Total_ms']))
    if stats.get('Closure_Error_ms'):
        lines.append(fmt("Closure Error", stats['Closure_Error_ms']))
    lines.append("")
    lines.append("Assessment:")
    for name, ok, val, thr, unit in checks:
        status = "PASS" if ok else "FAIL"
        val_s = "n/a" if val != val else f"{val:.2f}{unit}"
        lines.append(f"  - {name:<18} {val_s:>12}  < {thr:.2f}{unit}  -> {status}")
    lines.append(f"Overall: {overall}")
    with open(os.path.join(out_dir, "r2v_report.txt"), 'w') as f:
        f.write("\n".join(lines))
    print("\n".join(lines))

    return stats


def make_plots(df: pd.DataFrame, out_dir: str):
    sns.set_palette("husl")
    plt.rcParams['figure.figsize'] = (12, 8)
    plt.rcParams['axes.grid'] = True
    plt.rcParams['grid.alpha'] = 0.3

    # 1) 堆叠构成（采样前 N 条）
    N = min(400, len(df))
    fig1, ax1 = plt.subplots(figsize=(14, 6))
    idx = np.arange(N)
    ax1.bar(idx, df['Ingest_ms'].iloc[:N], label='ΔT_ingest', color='#8ecae6')
    ax1.bar(idx, df['Advancing_ms'].iloc[:N], bottom=df['Ingest_ms'].iloc[:N], label='ΔT_adv (Advancing)', color='#219ebc')
    bottom2 = df['Ingest_ms'].iloc[:N] + df['Advancing_ms'].iloc[:N]
    ax1.bar(idx, df['Sense_ms'].iloc[:N], bottom=bottom2, label='ΔT_sense', color='#ffb703')
    ax1.set_title('R2V Latency Composition (stacked, first N samples)')
    ax1.set_xlabel('Sample Index')
    ax1.set_ylabel('Latency (ms)')
    ax1.legend()
    fig1.tight_layout()
    fig1.savefig(os.path.join(out_dir, "r2v_composition_stacked.png"), dpi=300)

    # 2) 分布图（直方+核密度）
    fig2, axes = plt.subplots(2, 2, figsize=(16, 12))
    metrics = [
        ('Ingest_ms', 'ΔT_ingest'),
        ('Advancing_ms', 'ΔT_adv (Advancing)'),
        ('Sense_ms', 'ΔT_sense'),
        ('R2V_Total_ms', 'ΔT_R2V Total')
    ]
    for ax, (col, label) in zip(axes.flat, metrics):
        data = df[col].dropna().astype(float)
        ax.hist(data, bins=50, alpha=0.7, color='steelblue', edgecolor='black')
        ax.set_title(f'Distribution: {label}')
        ax.set_xlabel('Latency (ms)')
        ax.set_ylabel('Frequency')
        if len(data) > 0:
            ax.axvline(data.mean(), color='red', linestyle='--', linewidth=1.5, label=f"Mean {data.mean():.2f}")
            ax.axvline(np.quantile(data, 0.95), color='orange', linestyle='--', linewidth=1.5, label=f"P95 {np.quantile(data, 0.95):.2f}")
            ax.legend()
    fig2.tight_layout()
    fig2.savefig(os.path.join(out_dir, "r2v_distributions.png"), dpi=300)

    # 3) 时间序列（滚动均值）
    fig3, ax3 = plt.subplots(figsize=(14, 6))
    df2 = df.reset_index(drop=True)
    ax3.plot(df2.index, df2['R2V_Total_ms'], color='black', alpha=0.4, label='Total')
    w = max(10, len(df2)//50)
    ax3.plot(df2.index, df2['R2V_Total_ms'].rolling(window=w).mean(), color='red', label=f'Total rolling mean (w={w})')
    ax3.set_title('R2V Total Latency Over Samples')
    ax3.set_xlabel('Sample Index')
    ax3.set_ylabel('Latency (ms)')
    ax3.legend()
    fig3.tight_layout()
    fig3.savefig(os.path.join(out_dir, "r2v_total_timeseries.png"), dpi=300)

    plt.close('all')


def export_simple_csv(df: pd.DataFrame, out_dir: str):
    # 导出给CTE/控制分析的简表
    cols = {}
    cols['r2v_advancing_ms'] = df['Advancing_ms'].astype(float).values
    cols['r2v_total_latency_ms'] = df['R2V_Total_ms'].astype(float).values
    # carry auxiliary IDs if present
    for k in ['Correlation_ID', 'Carla_Frame_ID']:
        if k in df.columns:
            cols[k] = df[k].values
    out = pd.DataFrame(cols)
    path = os.path.join(out_dir, "r2v_for_cte.csv")
    out.to_csv(path, index=False)
    print(f"Exported CTE-friendly CSV: {path}")
    return path


def main():
    parser = argparse.ArgumentParser(description="R2V three-part latency analyzer")
    parser.add_argument('csv_file', help='Path to R2V CSV file')
    parser.add_argument('--total-p99', type=float, default=DEFAULT_THRESHOLDS['total_p99_ms'])
    parser.add_argument('--ingest-mean', type=float, default=DEFAULT_THRESHOLDS['ingest_mean_ms'])
    parser.add_argument('--adv-p95', type=float, default=DEFAULT_THRESHOLDS['adv_p95_ms'])
    parser.add_argument('--sense-mean', type=float, default=DEFAULT_THRESHOLDS['sense_mean_ms'])
    parser.add_argument('--closure-max', type=float, default=DEFAULT_THRESHOLDS['closure_abs_max_ms'])
    parser.add_argument('--show-plots', action='store_true')
    args = parser.parse_args()

    if not os.path.exists(args.csv_file):
        print(f"Error: file not found: {args.csv_file}")
        sys.exit(1)

    base_dir, results_dir, analysis_dir = ensure_dirs()

    # Load
    try:
        df = pd.read_csv(args.csv_file)
        print(f"Loaded {len(df)} rows from {args.csv_file}")
    except Exception as e:
        print(f"Failed to read CSV: {e}")
        sys.exit(1)

    # Prepare
    try:
        df = ensure_metrics(df)
    except Exception as e:
        print(f"Schema error: {e}")
        sys.exit(1)

    # Filter valid sequences when available
    if 'Sequence_Valid' in df.columns:
        before = len(df)
        df = df[df['Sequence_Valid'] == True].copy()  # noqa: E712
        df.reset_index(drop=True, inplace=True)
        print(f"Valid-sequence filter: {len(df)}/{before}")

    # Thresholds
    thresholds = {
        'total_p99_ms': args.total_p99,
        'ingest_mean_ms': args.ingest_mean,
        'adv_p95_ms': args.adv_p95,
        'sense_mean_ms': args.sense_mean,
        'closure_abs_max_ms': args.closure_max
    }

    # Summaries
    stats = summarize(df, analysis_dir, thresholds)

    # Plots
    make_plots(df, analysis_dir)
    if args.show_plots:
        plt.show()

    # Export simplified CSV
    export_simple_csv(df, analysis_dir)

    print(f"All outputs saved to {analysis_dir}")
    return 0


if __name__ == '__main__':
    sys.exit(main())
