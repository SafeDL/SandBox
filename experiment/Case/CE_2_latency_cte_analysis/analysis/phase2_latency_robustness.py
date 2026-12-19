#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Phase 2: Robustness boundary analysis (Figure 5.2 a/b)
No resampling; timestamped outputs; bar charts; no titles on images.

Updates:
- Composite Fig 5.2(a) uses 3 grouped bars per latency:
  * CTE RMSE (left axis, blue)
  * GT distance (right axis, orange, semi-transparent)
  * R2V mean latency (left axis, purple)
- Add trend lines connecting bar tops for CTE (blue, left axis) and GT (orange, right axis).
- Put value labels on top of every bar.
- Increase figure height and place legend outside (upper right) to avoid overlap.
- Exclude 100 ms latency during data collection.
"""

import os
import re
import glob
import yaml
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime
from scipy.spatial import cKDTree
import pathlib

# --------------------------
# I/O and parsing utilities
# --------------------------

def find_file(patterns):
    for pat in patterns:
        files = glob.glob(pat)
        if files:
            return sorted(files)[0]
    return None

def load_yaml_stream(path):
    msgs = []
    with open(path, 'r') as f:
        docs = yaml.load_all(f, Loader=yaml.CLoader)
        for d in docs:
            if d:
                msgs.append(d)
    return msgs

def load_path_points(path_file):
    msgs = load_yaml_stream(path_file)
    segments = []
    for msg in msgs:
        try:
            pts = []
            for p in msg.get('points', []):
                pos = p['pose']['position']
                pts.append([float(pos['x']), float(pos['y'])])
            if len(pts) >= 2:
                segments.append(np.asarray(pts, dtype=float))
        except Exception:
            continue
    if not segments:
        return np.zeros((0,2), dtype=float)
    path = segments[0]
    for seg in segments[1:]:
        path = np.vstack([path, seg])
    return path

def load_pose_points(pose_file):
    msgs = load_yaml_stream(pose_file)
    pts = []
    for msg in msgs:
        try:
            pos = msg['pose']['pose']['position']
            pts.append([float(pos['x']), float(pos['y'])])
        except Exception:
            continue
    return np.asarray(pts, dtype=float) if pts else np.zeros((0,2), dtype=float)

# --------------------------
# Path cleaning (no resampling)
# --------------------------

def remove_duplicates(points, threshold=0.1):
    if len(points) < 2:
        return points
    out = [points[0]]
    for i in range(1, len(points)):
        if np.linalg.norm(points[i] - out[-1]) > threshold:
            out.append(points[i])
    return np.asarray(out, dtype=float)

def remove_outliers_by_step(points, factor=3.0):
    if len(points) < 3:
        return points
    d = np.linalg.norm(np.diff(points, axis=0), axis=1)
    med = np.median(d)
    mad = np.median(np.abs(d - med)) + 1e-9
    thr = med + factor * mad
    keep = np.ones(len(points), dtype=bool)
    bad = np.where(d > thr)[0]
    for idx in bad:
        if 0 <= idx+1 < len(points):
            keep[idx+1] = False
    return points[keep]

def clean_path(points, dup_th=0.1, outlier_factor=3.0):
    p = points.copy()
    if len(p) == 0:
        return p
    p = remove_duplicates(p, threshold=dup_th)
    p = remove_outliers_by_step(p, factor=outlier_factor)
    if len(p) >= 2:
        return p
    return points

# --------------------------
# CTE computation (Path → Pose)
# --------------------------

def segment_signed_cte(point_xy, seg_a, seg_b):
    p = np.asarray(point_xy, float)
    a = np.asarray(seg_a, float)
    b = np.asarray(seg_b, float)
    v = b - a
    lv2 = float(np.dot(v, v))
    if lv2 < 1e-12:
        return np.linalg.norm(p - a)
    t = np.clip(np.dot(p - a, v) / lv2, 0.0, 1.0)
    proj = a + t * v
    cross_z = v[0]*(p[1]-a[1]) - v[1]*(p[0]-a[0])
    sign = 1.0 if cross_z >= 0 else -1.0
    return sign * np.linalg.norm(p - proj)

def cte_for_clean_path_vs_pose(clean_path_xy, pose_xy, max_match_dist=None):
    if len(clean_path_xy) < 2 or len(pose_xy) == 0:
        return pd.DataFrame(columns=['idx','path_x','path_y','pose_x','pose_y','cte'])
    tree = cKDTree(pose_xy)
    rows = []
    n = len(clean_path_xy)
    for i in range(n):
        a, b = (clean_path_xy[i], clean_path_xy[i+1]) if i < n-1 else (clean_path_xy[i-1], clean_path_xy[i])
        pth = clean_path_xy[i]
        dist, j = tree.query(pth, k=1)
        if (max_match_dist is not None) and (dist > max_match_dist):
            rows.append((i, pth[0], pth[1], np.nan, np.nan, np.nan))
            continue
        q = pose_xy[j]
        cte_val = segment_signed_cte(q, a, b)
        rows.append((i, pth[0], pth[1], q[0], q[1], cte_val))
    return pd.DataFrame(rows, columns=['idx','path_x','path_y','pose_x','pose_y','cte'])

# --------------------------
# Extra metrics
# --------------------------

def compute_path_length(xy):
    if len(xy) < 2:
        return 0.0
    return float(np.sum(np.linalg.norm(np.diff(xy, axis=0), axis=1)))

def read_r2v_metrics(run_dir,
                     file_glob='r2v_latency_*.csv',
                     col='DeltaT_R2V_ms',
                     hi_ms=150.0,
                     lo_ms=1.0,
                     ok_only=True):
    """
    读取 r2v_latency_*.csv 的 DeltaT_R2V_ms，并清理异常：
      - 仅保留 lo_ms <= value <= hi_ms（默认上限 150 ms）
      - ok_only: 仅保留 Match_Quality==frame_hint_ok 或 Notes 为空
    同时返回原始与清洗后统计，主图建议用清洗后 mean_ms。
    """
    path = find_file([os.path.join(run_dir, file_glob)])
    if not path:
        return {'mean_ms': np.nan, 'p95_ms': np.nan, 'std_ms': np.nan, 'jitter_mean_ms': np.nan, 'n': 0,
                'mean_ms_raw': np.nan, 'p95_ms_raw': np.nan, 'std_ms_raw': np.nan, 'n_raw': 0}
    df = pd.read_csv(path)

    if col not in df.columns:
        return {'mean_ms': np.nan, 'p95_ms': np.nan, 'std_ms': np.nan, 'jitter_mean_ms': np.nan, 'n': 0,
                'mean_ms_raw': np.nan, 'p95_ms_raw': np.nan, 'std_ms_raw': np.nan, 'n_raw': 0}

    y_raw = pd.to_numeric(df[col], errors='coerce').dropna()
    n_raw = int(len(y_raw))
    if n_raw == 0:
        return {'mean_ms': np.nan, 'p95_ms': np.nan, 'std_ms': np.nan, 'jitter_mean_ms': np.nan, 'n': 0,
                'mean_ms_raw': np.nan, 'p95_ms_raw': np.nan, 'std_ms_raw': np.nan, 'n_raw': 0}

    # 原始统计
    jitter_raw = y_raw.diff().abs().dropna()
    stats_raw = {
        'mean_ms_raw': float(y_raw.mean()),
        'p95_ms_raw': float(y_raw.quantile(0.95)),
        'std_ms_raw': float(y_raw.std(ddof=1)) if n_raw > 1 else 0.0,
        'jitter_mean_ms_raw': float(jitter_raw.mean()) if len(jitter_raw) > 0 else 0.0,
        'n_raw': n_raw
    }

    # 过滤：质量标记 + 合理范围
    mask = pd.Series(True, index=y_raw.index)
    if ok_only:
        ok_mask = pd.Series(True, index=df.index)
        if 'Match_Quality' in df.columns:
            ok_mask &= df['Match_Quality'].astype(str).eq('frame_hint_ok')
        if 'Notes' in df.columns:
            ok_mask |= df['Notes'].isna() | (df['Notes'].astype(str).str.strip() == '')
        mask &= ok_mask.loc[y_raw.index]

    if lo_ms is not None:
        mask &= y_raw >= lo_ms
    if hi_ms is not None:
        mask &= y_raw <= hi_ms

    y = y_raw[mask].dropna()
    n = int(len(y))
    if n == 0:
        # 若清洗后为空，退回原始统计
        return {**stats_raw, 'mean_ms': stats_raw['mean_ms_raw'], 'p95_ms': stats_raw['p95_ms_raw'],
                'std_ms': stats_raw['std_ms_raw'], 'jitter_mean_ms': stats_raw['jitter_mean_ms_raw'], 'n': stats_raw['n_raw']}

    jitter = y.diff().abs().dropna()
    return {**stats_raw,
            'mean_ms': float(y.mean()),
            'p95_ms': float(y.quantile(0.95)),
            'std_ms': float(y.std(ddof=1)) if n > 1 else 0.0,
            'jitter_mean_ms': float(jitter.mean()) if len(jitter) > 0 else 0.0,
            'n': n}

# --------------------------
# Directory traversal
# --------------------------

def parse_latency_from_dirname(name):
    m = re.match(r'^(\d+)_', name)
    if m:
        return int(m.group(1))
    try:
        return int(name)
    except Exception:
        return None

def collect_runs(base_dir):
    base_dir = pathlib.Path(base_dir).resolve()
    root = base_dir / 'data' / '250904'
    if not root.is_dir():
        raise FileNotFoundError(f"Not found: {root}")
    runs = []
    for d in sorted(os.listdir(root)):
        full = root / d
        if not full.is_dir():
            continue
        latency = parse_latency_from_dirname(d)
        if latency is None or latency == 100:
            continue
        path_file = find_file([str(full / 'path_*.log')])
        pose_file = find_file([str(full / 'transformed_pose_*.log')])
        if path_file and pose_file:
            runs.append({'latency_ms': latency, 'dir': str(full),
                         'path_file': path_file, 'pose_file': pose_file})
    runs.sort(key=lambda x: x['latency_ms'])
    return runs

# --------------------------
# Plot helpers (bar charts + trend lines, no titles)
# --------------------------

def _add_bar_labels(ax, bars, fmt='{:.1f}', color='#333333', dy=6):
    for b in bars:
        h = b.get_height()
        if not np.isfinite(h):
            continue
        x = b.get_x() + b.get_width()/2.0
        ax.annotate(fmt.format(h), (x, h), textcoords='offset points', xytext=(0, dy),
                    ha='center', va='bottom', fontsize=9, color=color, clip_on=False)

def plot_cte_vs_latency_bar(summary_df, out_path):
    # 单轴柱状图：CTE RMSE
    x = summary_df['latency_ms'].values
    y = summary_df['cte_rmse'].values
    ok = summary_df['success_flag'].values.astype(bool)

    fig, ax = plt.subplots(figsize=(9,5.6))
    xpos = np.arange(len(x))
    colors = np.where(ok, '#1f77b4', '#d62728')
    edgec = np.where(ok, '#1f77b4', '#d62728')
    bars = ax.bar(xpos, y, color=colors, edgecolor=edgec, linewidth=1.5, alpha=0.9)

    _add_bar_labels(ax, bars, fmt='{:.2f}', color='#1f77b4', dy=6)

    ax.set_xticks(xpos)
    ax.set_xticklabels([str(int(v)) for v in x])
    ax.set_xlabel('Injected latency (ms)')
    ax.set_ylabel('CTE RMSE (m)')
    ax.grid(True, axis='y', alpha=0.3)

    # 图例（更大更清晰）
    from matplotlib.patches import Patch
    legend_elems = [
        Patch(facecolor='#1f77b4', edgecolor='#1f77b4', label='CTE RMSE (success)'),
        Patch(facecolor='#d62728', edgecolor='#d62728', label='CTE RMSE (failure)')
    ]
    leg = ax.legend(
        handles=legend_elems,
        loc='upper right',
        bbox_to_anchor=(1.02, 1.02),
        frameon=True,
        fontsize=12,
        handlelength=2.2,
        handletextpad=0.6,
        borderpad=0.6
    )
    for lh in leg.legend_handles:
        try:
            lh.set_linewidth(2.0)
        except Exception:
            pass

def plot_cte_vs_latency_composite_bar(df_sum, out_path,
                                      annotate='auto',  # 'auto'|'all'|'none'
                                      headroom_left=0.10, headroom_right=0.12):
    """
    优化版复合图（论文风）：
      - 三元素：CTE（蓝柱+蓝线，左轴）、R2V mean（紫柱+紫线，左轴）、GT 距离（橙柱+橙线，右轴）
      - 更紧凑的分组柱；折线与柱色一致；失败档位用红色空心圆标记在蓝线顶点
      - 图例放底部水平排列；顶部留白；轻网格
    参数：
      - annotate: 'auto' 仅标注每组最高柱的数值；'all' 标注全部；'none' 不标注
      - headroom_left/right: 两侧 y 轴顶部留白比例
    """
    # 数据
    x_lat = df_sum['latency_ms'].values
    xpos = np.arange(len(x_lat))
    y_cte = df_sum['cte_rmse'].values
    y_v2r = df_sum['v2r_mean_ms'].values
    y_gt  = df_sum['gt_path_len_m'].values
    ok = df_sum['success_flag'].values.astype(bool)

    # 画布
    fig, ax1 = plt.subplots(figsize=(10.5, 6.8))  # 稍矮宽一些，适合论文双栏
    ax2 = ax1.twinx()

    # 柱分组参数
    total_w = 0.78
    bar_w = total_w / 3.0
    off_cte = -bar_w     # 左
    off_v2r = 0.0        # 中
    off_gt  = +bar_w     # 右

    # 配色
    c_cte = '#1f77b4'    # 蓝
    c_v2r = '#7f3c8d'    # 紫
    c_gt  = '#ff7f0e'    # 橙

    # 柱子
    bars_cte = ax1.bar(xpos + off_cte, y_cte, width=bar_w, color=c_cte, alpha=0.88,
                       edgecolor=c_cte, linewidth=1.0, label='CTE RMSE (m)')
    bars_v2r = ax1.bar(xpos + off_v2r, y_v2r, width=bar_w, color=c_v2r, alpha=0.80,
                       edgecolor=c_v2r, linewidth=1.0, label='R2V mean latency (ms)')
    bars_gt  = ax2.bar(xpos + off_gt,  y_gt,  width=bar_w, color=c_gt,  alpha=0.38,
                       edgecolor=c_gt, linewidth=1.0, label='GT distance (m)')

    # 折线（连各自柱中心）
    ax1.plot(xpos + off_cte, y_cte, color=c_cte, lw=2.0, marker='o', ms=4, alpha=0.95)
    ax1.plot(xpos + off_v2r, y_v2r, color=c_v2r, lw=1.8, marker='o', ms=4, alpha=0.95)
    ax2.plot(xpos + off_gt,  y_gt,  color=c_gt,  lw=2.0, marker='o', ms=4, alpha=0.95)

    # 失败档位标识：在 CTE 折线上叠加红色空心圆
    for xi, yi, ok_i in zip(xpos + off_cte, y_cte, ok):
        if not ok_i and np.isfinite(yi):
            ax1.plot(xi, yi, marker='o', ms=8, mfc='white', mec='#d62728', mew=2)

    # 轴标签与网格
    ax1.set_xlabel('Injected latency (ms)')
    ax1.set_ylabel('CTE RMSE (m) / R2V mean latency (ms)', color='#3d3d3d')
    ax2.set_ylabel('GT distance (m)', color=c_gt)
    ax1.grid(True, axis='y', alpha=0.25, linestyle='--', linewidth=0.8)
    ax1.set_axisbelow(True)

    # 刻度
    ax1.set_xticks(xpos)
    ax1.set_xticklabels([str(int(v)) for v in x_lat])

    # 顶部留白
    def _set_headroom(ax, data, ratio):
        if len(data) == 0 or np.all(~np.isfinite(data)):
            return
        ymax = float(np.nanmax(data))
        ymin = 0.0
        ax.set_ylim(ymin, ymax * (1.0 + ratio if ymax > 0 else 1.05))

    _set_headroom(ax1, np.nanmax(np.vstack([y_cte, y_v2r]), axis=0), headroom_left)
    _set_headroom(ax2, y_gt, headroom_right)

    # 数值标注策略
    def _annotate_bars(ax, bars, fmt, color, dy=6, lite=False):
        for b in bars:
            h = b.get_height()
            if not np.isfinite(h):
                continue
            x = b.get_x() + b.get_width()/2
            ax.annotate(fmt.format(h),
                        (x, h), textcoords='offset points', xytext=(0, dy),
                        ha='center', va='bottom',
                        fontsize=9 if not lite else 8,
                        color=color if not lite else '#666666',
                        clip_on=False)
    if annotate != 'none':
        if annotate == 'all':
            _annotate_bars(ax1, bars_cte, '{:.2f}', c_cte, dy=6)
            _annotate_bars(ax1, bars_v2r, '{:.1f}', c_v2r, dy=6)
            _annotate_bars(ax2, bars_gt,  '{:.0f}', c_gt,  dy=6)
        else:  # auto：每组最高柱标注，其他用浅色小号
            for i in range(len(xpos)):
                vals_left = [y_cte[i], y_v2r[i]]
                bars_left = [bars_cte[i], bars_v2r[i]]
                max_idx = int(np.nanargmax(vals_left))
                for j, (b, v, fmt, col) in enumerate(zip(
                        bars_left, vals_left, ['{:.2f}','{:.1f}'], [c_cte, c_v2r])):
                    _annotate_bars(ax1, [b], fmt, col, dy=6, lite=(j != max_idx))
                _annotate_bars(ax2, [bars_gt[i]], '{:.0f}', c_gt, dy=6, lite=True)

    # 图例：底部水平排列（更大更清晰）
    handles1, labels1 = ax1.get_legend_handles_labels()
    handles2, labels2 = ax2.get_legend_handles_labels()
    handles = handles1 + handles2
    labels  = labels1 + labels2
    leg = fig.legend(
        handles,
        labels,
        loc='lower center',
        ncols=3,
        frameon=True,
        bbox_to_anchor=(0.5, -0.06),
        fontsize=12,
        handlelength=2.4,
        handletextpad=0.8,
        borderpad=0.7,
        markerscale=1.2
    )
    # 统一加粗线条/边
    for h in leg.legend_handles:
        try:
            h.set_linewidth(2.2)
        except Exception:
            pass
    # 为底部图例留更大空间
    plt.tight_layout(rect=[0.04, 0.10, 0.98, 0.98])

def plot_trajectory_overlay(run_samples, out_path):
    plt.figure(figsize=(9.5, 8.0))
    for rs in run_samples:
        xy = rs['pose_xy']
        if len(xy) == 0:
            continue
        plt.plot(
            xy[:, 0], xy[:, 1],
            '-', lw=2.2,  # 略加粗
            color=rs.get('color', '#333333'),
            alpha=0.9,
            label=f"{rs['label']}"
        )
    plt.xlabel('X (m)')
    plt.ylabel('Y (m)')
    plt.grid(True, alpha=0.3)
    plt.axis('equal')

    # 更大更清晰的图例
    leg = plt.legend(
        loc='center', #upper right
        frameon=True,
        fontsize=16,        # 放大字体
        handlelength=2.4,   # 增加句柄长度
        handletextpad=0.8,  # 句柄与文字间距
        borderpad=0.7,      # 图例内边距
        markerscale=1.5     # 线/点在图例中的缩放
    )
    # 统一加粗图例中线条（若句柄是线）
    for h in leg.legend_handles:
        try:
            h.set_linewidth(2.4)
        except Exception:
            pass

    # 为较大的图例留出空间
    plt.tight_layout()

    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {out_path}")

# --------------------------
# Success criteria
# --------------------------

def judge_success(cte_rmse, rmse_fail_threshold=1.0):
    if np.isnan(cte_rmse):
        return False
    return bool(cte_rmse <= rmse_fail_threshold)

# --------------------------
# Main
# --------------------------

def main():
    parser = argparse.ArgumentParser(description='Phase 2 robustness boundary: 3-bar composite + trend lines, no titles')
    default_base = str(pathlib.Path(__file__).resolve().parent.parent)
    parser.add_argument('--base_dir', default=default_base,
                        help='project root that contains data/250904/')
    # parser.add_argument('--base_dir', default='.', help='base_dir that contains data/250904/')
    parser.add_argument('--results_root', default='./results', help='root output directory')
    parser.add_argument('--dup_th', type=float, default=0.10, help='duplicate removal threshold (m)')
    parser.add_argument('--outlier_factor', type=float, default=3.0, help='step MAD factor for path outlier removal')
    parser.add_argument('--rmse_fail_threshold', type=float, default=1.0, help='failure RMSE threshold (m)')
    parser.add_argument('--max_match_dist', type=float, default=None,
                        help='max allowed distance (m) from path point to nearest GT; beyond -> NaN CTE')
    args = parser.parse_args()

    # Timestamped output dir
    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    out_dir = os.path.join(args.results_root, f'phase2_{ts}')
    os.makedirs(out_dir, exist_ok=True)
    print(f'Output directory: {out_dir}')

    runs = collect_runs(args.base_dir)
    if not runs:
        print("No runs found.")
        return 1

    summary_rows = []
    overlay_samples = []

    palette = {0:'#1f77b4', 10:'#2ca02c', 20:'#9467bd', 40:'#ff7f0e', 60:'#8c564b', 80:'#17becf', 100:'#d62728'}

    for run in runs:
        lat = run['latency_ms']
        print(f"\n== Processing latency {lat} ms ==")

        raw_path = load_path_points(run['path_file'])
        if len(raw_path) == 0:
            print("  Empty path. Skip.")
            continue

        clean = clean_path(raw_path, dup_th=args.dup_th, outlier_factor=args.outlier_factor)

        # Debug: step check
        if len(clean) >= 2:
            step_d = np.linalg.norm(np.diff(clean, axis=0), axis=1)
            if len(step_d) and float(np.max(step_d)) > 10.0:
                print(f"  [warn] large step in clean path: max_step={float(np.max(step_d)):.2f} m")

        pose_xy = load_pose_points(run['pose_file'])
        if len(pose_xy) == 0:
            print("  Empty pose. Skip.")
            continue

        # CTE per point
        df_cte = cte_for_clean_path_vs_pose(clean, pose_xy, max_match_dist=args.max_match_dist)
        cte_csv = os.path.join(out_dir, f'cte_per_point_{lat}.csv')
        df_cte.to_csv(cte_csv, index=False)
        print(f"  Saved CTE per-point: {cte_csv}  (cte_rows={len(df_cte)} ; clean_path_pts={len(clean)} ; pose_pts={len(pose_xy)})")

        cte_vals = df_cte['cte'].astype(float).to_numpy()
        cte_rmse = float(np.sqrt(np.nanmean(cte_vals**2))) if len(cte_vals) > 0 else np.nan
        cte_mean_abs = float(np.nanmean(np.abs(cte_vals))) if len(cte_vals) > 0 else np.nan
        cte_median = float(np.nanmedian(cte_vals)) if len(cte_vals) > 0 else np.nan
        cte_std = float(np.nanstd(cte_vals)) if len(cte_vals) > 1 else 0.0

        # GT distance
        gt_len_m = compute_path_length(pose_xy)

        # V2R KPIs
        v2r = read_r2v_metrics(run['dir'])

        success_flag = judge_success(cte_rmse, rmse_fail_threshold=args.rmse_fail_threshold)

        summary_rows.append({
            'latency_ms': lat,
            'cte_rmse': cte_rmse,
            'cte_mean_abs': cte_mean_abs,
            'cte_median': cte_median,
            'cte_std': cte_std,
            'n_path_points': len(clean),
            'n_pose_points': len(pose_xy),
            'gt_path_len_m': gt_len_m,
            'v2r_mean_ms': v2r['mean_ms'],
            'v2r_p95_ms': v2r['p95_ms'],
            'v2r_std_ms': v2r['std_ms'],
            'v2r_jitter_mean_ms': v2r['jitter_mean_ms'],
            'v2r_n_recv': v2r['n'],
            'success_flag': success_flag
        })

        overlay_samples.append({
            'latency_ms': lat,
            'pose_xy': pose_xy,
            'color': palette.get(lat, None),
            'label': f'{lat} ms'
        })

    df_sum = pd.DataFrame(summary_rows).sort_values('latency_ms').reset_index(drop=True)
    summary_csv = os.path.join(out_dir, 'phase2_summary.csv')
    df_sum.to_csv(summary_csv, index=False)
    print(f"\nSaved summary: {summary_csv}\n")
    print(df_sum)

    # Figure 5.2(a) - pure CTE (bar)
    fig52a = os.path.join(out_dir, 'fig_5_2a_cte_vs_latency.png')
    plot_cte_vs_latency_bar(df_sum, fig52a)

    # Figure 5.2(a) - composite (3 bars + trend lines; mandatory)
    fig52a_comp = os.path.join(out_dir, 'fig_5_2a_cte_vs_latency_composite.png')
    plot_cte_vs_latency_composite_bar(df_sum, fig52a_comp)

    # Figure 5.2(b) - trajectories overlay
    overlay_samples.sort(key=lambda x: x['latency_ms'])
    fig52b = os.path.join(out_dir, 'fig_5_2b_trajectory_overlay.png')
    plot_trajectory_overlay(overlay_samples, fig52b)

    print("\nDone. Generated:")
    print(f" - {fig52a}")
    print(f" - {fig52a_comp}")
    print(f" - {fig52b}")
    print(f" - {summary_csv}")
    print(" - cte_per_point_{latency}.csv for each latency level")
    print(f"All outputs under: {out_dir}")
    return 0

if __name__ == '__main__':
    raise SystemExit(main())