#!/usr/bin/env python3
# r2v_latency_analyzer.py (ROS-time unified, Scheme A)
#
# R2V 三段延迟分析与统一口径导出
#   ΔT_ingest = τ_write_tail − τ_G
#   ΔT_adv    = τ_frame_start − τ_write_tail
#   ΔT_sense  = τ_SENSE − τ_frame_start
#   ΔT_R2V    = τ_SENSE − τ_G  (closure check)
#
# python3 r2v_latency_analyzer.py ../data/20250820_193054/raw/r2v_latency_raw_20250820_193152.csv 
#
# 支持的输入列模式（至少满足一种）：
#   1) 原始端点（ns 或 sec/nsec）：
#      - ns: Tau_G_ns, Tau_WriteTail_ns, Tau_FrameStart_ns, Tau_SENSE_ns
#      - 或 sec/nsec: G_sec,G_nsec, WriteTail_sec,WriteTail_nsec, FrameStart_sec,FrameStart_nsec, SENSE_sec,SENSE_nsec
#   2) 已派生指标（ms）：DeltaT_ingest_ms, DeltaT_adv_ms, DeltaT_sense_ms, DeltaT_R2V_ms
#   3) 对齐时间（可选）：ros_time 或 t_sense_ros 或 t_effective_ros（秒）
#
# 统一输出（用于融合/对齐）：
#   - r2v_latency_{ts}.csv：列至少包含：
#       ros_time（秒，double；优先 τ_SENSE，缺失则 t_effective）
#       delta_r2v_ms（= ΔT_R2V，总延迟，毫秒）
#     可选附加：Advancing_ms/Ingest_ms/Sense_ms、端点时间、frame_index 等。
#
# 其他输出：
#   - r2v_statistics.json（统计）
#   - r2v_report.txt（文本报告）
#   - r2v_composition_stacked.png / r2v_distributions.png / r2v_total_timeseries.png（图）
#   - r2v_for_cte.csv（CTE友好简表：r2v_advancing_ms, r2v_total_latency_ms）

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
    'total_p99_ms': 120.0,    # P99 of total (R2V)
    'ingest_mean_ms': 40.0,   # mean of ΔT_ingest
    'adv_p95_ms': 60.0,       # P95 of ΔT_adv (推进耗时)
    'sense_mean_ms': 40.0,    # mean of ΔT_sense
    'closure_abs_max_ms': 0.5 # 绝对闭合误差上限（ms）
}


def ensure_dirs(outdir=None):
    base_dir = os.path.dirname(os.path.abspath(__file__))
    results_dir = os.path.join(base_dir, "results")
    if outdir:
        analysis_dir = outdir
    else:
        analysis_dir = os.path.join(results_dir, f"r2v_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
    os.makedirs(analysis_dir, exist_ok=True)
    return base_dir, results_dir, analysis_dir


def detect_schema(cols: set):
    raw_ns = {'Tau_G_ns', 'Tau_WriteTail_ns', 'Tau_FrameStart_ns', 'Tau_SENSE_ns'}
    raw_sec = {'G_sec','G_nsec','WriteTail_sec','WriteTail_nsec','FrameStart_sec','FrameStart_nsec','SENSE_sec','SENSE_nsec'}
    derived = {'DeltaT_ingest_ms', 'DeltaT_adv_ms', 'DeltaT_sense_ms', 'DeltaT_R2V_ms'}
    if raw_ns.issubset(cols):
        return 'raw_ns'
    if raw_sec.issubset(cols):
        return 'raw_sec'
    if derived.issubset(cols):
        return 'derived'
    return 'unknown'


def derive_from_raw_ns(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d['DeltaT_ingest_ms'] = (d['Tau_WriteTail_ns']  - d['Tau_G_ns'])         / 1e6
    d['DeltaT_adv_ms']    = (d['Tau_FrameStart_ns'] - d['Tau_WriteTail_ns']) / 1e6
    d['DeltaT_sense_ms']  = (d['Tau_SENSE_ns']      - d['Tau_FrameStart_ns'])/ 1e6
    d['DeltaT_R2V_ms']    = (d['Tau_SENSE_ns']      - d['Tau_G_ns'])         / 1e6
    d['Closure_Error_ms'] = d['DeltaT_R2V_ms'] - (d['DeltaT_ingest_ms'] + d['DeltaT_adv_ms'] + d['DeltaT_sense_ms'])
    d['Sequence_Valid'] = (d['Tau_G_ns'] < d['Tau_WriteTail_ns']) & (d['Tau_WriteTail_ns'] < d['Tau_FrameStart_ns']) & (d['Tau_FrameStart_ns'] < d['Tau_SENSE_ns'])
    # 推导 ros_time（若无现成对齐时间）：优先 τ_SENSE
    d['ros_time'] = d.get('ros_time', pd.Series(index=d.index, dtype=float))
    if d['ros_time'].isna().all():
        d['ros_time'] = d['Tau_SENSE_ns'] / 1e9
    return d


def derive_from_raw_sec(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    # 组合为秒/纳秒再转 ns
    def to_ns(prefix):
        return (d[f'{prefix}_sec'] * 1e9 + d[f'{prefix}_nsec'])
    tau_g = to_ns('G')
    tau_w = to_ns('WriteTail')
    tau_f = to_ns('FrameStart')
    tau_s = to_ns('SENSE')

    d['DeltaT_ingest_ms'] = (tau_w - tau_g) / 1e6
    d['DeltaT_adv_ms']    = (tau_f - tau_w) / 1e6
    d['DeltaT_sense_ms']  = (tau_s - tau_f) / 1e6
    d['DeltaT_R2V_ms']    = (tau_s - tau_g) / 1e6
    d['Closure_Error_ms'] = d['DeltaT_R2V_ms'] - (d['DeltaT_ingest_ms'] + d['DeltaT_adv_ms'] + d['DeltaT_sense_ms'])
    d['Sequence_Valid'] = (tau_g < tau_w) & (tau_w < tau_f) & (tau_f < tau_s)
    # 推导 ros_time（优先 τ_SENSE）
    d['ros_time'] = d.get('ros_time', pd.Series(index=d.index, dtype=float))
    if d['ros_time'].isna().all():
        d['ros_time'] = tau_s / 1e9
    return d


def ensure_metrics(df: pd.DataFrame) -> pd.DataFrame:
    cols = set(df.columns)
    schema = detect_schema(cols)
    if schema == 'unknown':
        raise ValueError("Input CSV not recognized as R2V schema. Need Tau_*_ns or (sec/nsec) or DeltaT_*_ms columns.")

    if schema == 'raw_ns':
        df2 = derive_from_raw_ns(df)
    elif schema == 'raw_sec':
        df2 = derive_from_raw_sec(df)
    else:
        # derived
        df2 = df.copy()
        if 'Closure_Error_ms' not in df2.columns and {'Tau_G_ns', 'Tau_WriteTail_ns', 'Tau_FrameStart_ns', 'Tau_SENSE_ns'}.issubset(cols):
            tmp = derive_from_raw_ns(df2)
            df2['Closure_Error_ms'] = tmp['Closure_Error_ms']
            df2['Sequence_Valid'] = tmp['Sequence_Valid']
        elif 'Sequence_Valid' not in df2.columns:
            df2['Sequence_Valid'] = True

        # 规范化对齐时间列：优先 ros_time，其次 t_sense_ros / t_effective_ros
        if 'ros_time' not in df2.columns:
            if 't_sense_ros' in df2.columns:
                df2['ros_time'] = df2['t_sense_ros']
            elif 't_effective_ros' in df2.columns:
                df2['ros_time'] = df2['t_effective_ros']
            else:
                # 无法推导，留空（下游可发出告警）
                df2['ros_time'] = np.nan

    # 标准别名便于绘图/导出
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


def summarize(df: pd.DataFrame, out_dir: str, thresholds: dict, note_lines: list = None, title_suffix: str = ""):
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
                {'name': name, 'pass': bool(ok), 'value': (None if (val != val) else float(val)), 'threshold': thr, 'unit': unit}
                for name, ok, val, thr, unit in checks
            ],
            'overall': overall
        }
    }
    with open(os.path.join(out_dir, f"r2v_statistics{title_suffix}.json"), 'w') as f:
        json.dump(summary, f, indent=2)

    # Save text report
    lines = []
    lines.append("="*80)
    lines.append(f"R2V Three-part Latency Report{title_suffix}")
    lines.append("="*80)
    lines.append(f"Records: {len(df)} | Valid sequence: {summary['records_valid_seq']}")
    if note_lines:
        lines.extend(note_lines)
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
    with open(os.path.join(out_dir, f"r2v_report{title_suffix}.txt"), 'w') as f:
        f.write("\n".join(lines))
    print("\n".join(lines))

    return stats


def make_plots(df: pd.DataFrame, out_dir: str, title_suffix: str = ""):
    # Seaborn palette first
    sns.set_palette("husl")

    # Global font/weight settings (bold + larger)
    plt.rcParams['figure.figsize'] = (12, 8)
    plt.rcParams['axes.grid'] = True
    plt.rcParams['grid.alpha'] = 0.3

    # Use bold fonts globally
    plt.rcParams['font.weight'] = 'bold'
    plt.rcParams['axes.titleweight'] = 'bold'
    plt.rcParams['axes.labelweight'] = 'bold'
    plt.rcParams['legend.fontsize'] = 20
    plt.rcParams['legend.title_fontsize'] = 20

    # 1) 堆叠构成（采样前 N 条）
    N = min(400, len(df))
    fig1, ax1 = plt.subplots(figsize=(14, 6))
    idx = np.arange(N)
    ax1.bar(idx, df['Ingest_ms'].iloc[:N], label='ΔT_ingest', color='#8ecae6')
    ax1.bar(idx, df['Advancing_ms'].iloc[:N], bottom=df['Ingest_ms'].iloc[:N], label='ΔT_adv (Advancing)', color='#219ebc')
    bottom2 = df['Ingest_ms'].iloc[:N] + df['Advancing_ms'].iloc[:N]
    ax1.bar(idx, df['Sense_ms'].iloc[:N], bottom=bottom2, label='ΔT_sense', color='#ffb703')
    ax1.set_title('R2V Latency Composition (stacked, first N samples)' + title_suffix, fontsize=20, fontweight='bold')
    ax1.set_xlabel('Sample Index', fontsize=20, fontweight='bold')
    ax1.set_ylabel('Latency (ms)', fontsize=20, fontweight='bold')
    ax1.tick_params(axis='both', labelsize=14)
    leg1 = ax1.legend()
    for text in leg1.get_texts():
        text.set_fontweight('bold')
        text.set_fontsize(20)
    fig1.tight_layout()
    fig1.savefig(os.path.join(out_dir, f"r2v_composition_stacked{title_suffix}.png"), dpi=300)

    # 2) 分布图（直方）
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
        ax.set_title(f'Distribution: {label}{title_suffix}', fontsize=20, fontweight='bold')
        ax.set_xlabel('Latency (ms)', fontsize=20, fontweight='bold')
        ax.set_ylabel('Frequency', fontsize=20, fontweight='bold')
        ax.tick_params(axis='both', labelsize=14)
        if len(data) > 0:
            mean_val = data.mean()
            p95_val = np.quantile(data, 0.95)
            ax.axvline(mean_val, color='red', linestyle='--', linewidth=1.5, label=f"Mean {mean_val:.2f}")
            ax.axvline(p95_val, color='orange', linestyle='--', linewidth=1.5, label=f"P95 {p95_val:.2f}")
            leg = ax.legend()
            for text in leg.get_texts():
                text.set_fontweight('bold')
                text.set_fontsize(20)
    fig2.tight_layout()
    fig2.savefig(os.path.join(out_dir, f"r2v_distributions{title_suffix}.png"), dpi=300)

    # 3) 时间序列（滚动均值）
    fig3, ax3 = plt.subplots(figsize=(14, 6))
    df2 = df.reset_index(drop=True)
    ax3.plot(df2.index, df2['R2V_Total_ms'], color='black', alpha=0.4, label='Total')
    w = max(10, len(df2)//50)
    ax3.plot(df2.index, df2['R2V_Total_ms'].rolling(window=w).mean(), color='red', label=f'Total rolling mean (w={w})')
    ax3.set_title('R2V Total Latency Over Samples' + title_suffix, fontsize=20, fontweight='bold')
    ax3.set_xlabel('Sample Index', fontsize=20, fontweight='bold')
    ax3.set_ylabel('Latency (ms)', fontsize=20, fontweight='bold')
    ax3.tick_params(axis='both', labelsize=14)
    leg3 = ax3.legend()
    for text in leg3.get_texts():
        text.set_fontweight('bold')
        text.set_fontsize(20)
    fig3.tight_layout()
    fig3.savefig(os.path.join(out_dir, f"r2v_total_timeseries{title_suffix}.png"), dpi=300)

    plt.close('all')


def export_r2v_latency_csv(df: pd.DataFrame, out_dir: str, timestamp_hint: str = None, suffix: str = ""):
    """导出统一口径 r2v_latency_{ts}.csv：ros_time + delta_r2v_ms (+ 可选列)"""
    ts = timestamp_hint or datetime.now().strftime('%Y%m%d_%H%M%S')
    out_path = os.path.join(out_dir, f"r2v_latency_{ts}{suffix}.csv")

    df_out = pd.DataFrame()
    # 确保 ros_time
    if 'ros_time' in df.columns:
        df_out['ros_time'] = df['ros_time'].astype(float)
    elif 't_sense_ros' in df.columns:
        df_out['ros_time'] = df['t_sense_ros'].astype(float)
    elif 't_effective_ros' in df.columns:
        df_out['ros_time'] = df['t_effective_ros'].astype(float)
    else:
        # 尽力从 raw_sec 推导
        if {'SENSE_sec','SENSE_nsec'}.issubset(set(df.columns)):
            df_out['ros_time'] = df['SENSE_sec'] + df['SENSE_nsec'] * 1e-9
        else:
            df_out['ros_time'] = np.nan

    # 统一 delta_r2v_ms
    if 'DeltaT_R2V_ms' in df.columns:
        df_out['delta_r2v_ms'] = df['DeltaT_R2V_ms'].astype(float)
    elif 'R2V_Total_ms' in df.columns:
        df_out['delta_r2v_ms'] = df['R2V_Total_ms'].astype(float)
    else:
        raise RuntimeError("Missing total R2V latency column (DeltaT_R2V_ms).")

    # 可选附带三段
    for col_src, col_dst in [('Advancing_ms','delta_adv_ms'),
                             ('Ingest_ms','delta_ingest_ms'),
                             ('Sense_ms','delta_sense_ms')]:
        if col_src in df.columns:
            df_out[col_dst] = df[col_src].astype(float)

    # 附带辅助 ID（若有）
    for k in ['Correlation_ID','Carla_Frame_ID','frame_index','Match_Quality','Notes']:
        if k in df.columns:
            df_out[k] = df[k]

    df_out.to_csv(out_path, index=False)
    print(f"Exported unified R2V latency CSV: {out_path}")
    return out_path


def export_simple_csv(df: pd.DataFrame, out_dir: str, suffix: str = ""):
    # 导出给 CTE/控制分析的简表
    cols = {}
    cols['r2v_advancing_ms'] = df['Advancing_ms'].astype(float).values
    cols['r2v_total_latency_ms'] = df['R2V_Total_ms'].astype(float).values
    # carry auxiliary IDs if present
    for k in ['Correlation_ID', 'Carla_Frame_ID', 'frame_index']:
        if k in df.columns:
            cols[k] = df[k].values
    out = pd.DataFrame(cols)
    path = os.path.join(out_dir, f"r2v_for_cte{suffix}.csv")
    out.to_csv(path, index=False)
    print(f"Exported CTE-friendly CSV: {path}")
    return path


def main():
    parser = argparse.ArgumentParser(description="R2V three-part latency analyzer (ROS-time unified)")
    parser.add_argument('csv_file', help='Path to R2V CSV file (raw endpoints or derived metrics)')
    parser.add_argument('--outdir', default=None, help='Output directory (default: results/r2v_YYYYmmdd_HHMMSS)')
    parser.add_argument('--timestamp', default=None, help='Timestamp hint for r2v_latency_{ts}.csv')
    parser.add_argument('--total-p99', type=float, default=DEFAULT_THRESHOLDS['total_p99_ms'])
    parser.add_argument('--ingest-mean', type=float, default=DEFAULT_THRESHOLDS['ingest_mean_ms'])
    parser.add_argument('--adv-p95', type=float, default=DEFAULT_THRESHOLDS['adv_p95_ms'])
    parser.add_argument('--sense-mean', type=float, default=DEFAULT_THRESHOLDS['sense_mean_ms'])
    parser.add_argument('--closure-max', type=float, default=DEFAULT_THRESHOLDS['closure_abs_max_ms'])
    # 新增硬性剔除阈值（默认 1000ms）
    parser.add_argument('--max-ms', type=float, default=200.0, help='Drop samples with R2V total latency > this (ms)')
    parser.add_argument('--max-adv-ms', type=float, default=200.0, help='Drop samples with Advancing latency > this (ms)')
    parser.add_argument('--show-plots', action='store_true')
    args = parser.parse_args()

    if not os.path.exists(args.csv_file):
        print(f"Error: file not found: {args.csv_file}")
        sys.exit(1)

    base_dir, results_dir, analysis_dir = ensure_dirs(args.outdir)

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

    # 硬性剔除：total 或 adv 超过阈值的配对
    before_hard = len(df)
    mask_ok = (df['R2V_Total_ms'].astype(float) <= args.max_ms) & (df['Advancing_ms'].astype(float) <= args.max_adv_ms)
    df = df[mask_ok].copy()
    removed = before_hard - len(df)
    removed_pct = (removed / before_hard * 100.0) if before_hard > 0 else 0.0
    print(f"Hard filter: drop if total>{args.max_ms}ms or adv>{args.max_adv_ms}ms -> removed {removed}/{before_hard} ({removed_pct:.2f}%)")

    # Thresholds
    thresholds = {
        'total_p99_ms': args.total_p99,
        'ingest_mean_ms': args.ingest_mean,
        'adv_p95_ms': args.adv_p95,
        'sense_mean_ms': args.sense_mean,
        'closure_abs_max_ms': args.closure_max
    }

    # 备注行写入报告
    note_lines = [
        f"Hard filter rule: total<={args.max_ms}ms AND adv<={args.max_adv_ms}ms",
        f"Removed by hard filter: {removed}/{before_hard} rows ({removed_pct:.2f}%)"
    ]

    # Summaries（过滤后的数据）
    stats = summarize(df, analysis_dir, thresholds, note_lines=note_lines, title_suffix=" (filtered)")

    # Plots（过滤后的数据）
    make_plots(df, analysis_dir, title_suffix="_filtered")
    if args.show_plots:
        plt.show()

    # Export simplified CSV for CTE（过滤后的）
    export_simple_csv(df, analysis_dir, suffix="_filtered")

    # Export unified r2v_latency_{ts}.csv（过滤后的：含 ros_time + delta_r2v_ms）
    export_r2v_latency_csv(df, analysis_dir, timestamp_hint=args.timestamp, suffix="_filtered")

    print(f"All outputs saved to {analysis_dir}")
    return 0


if __name__ == '__main__':
    sys.exit(main())