#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
对齐与诊断扩展版：
- 共同覆盖裁剪（短向长靠齐）
- V2R 事件合并（RECEIVED 优先，SENT 兜底）
- 微调对齐（±2s）
- 三种 CTE：
  1) tracking 自举参考轨: CTE_tracking（tracking 对自身平滑轨）
  2) pose 相对 path: CTE_pose_path
  3) trajectory 相对 path: CTE_traj_path
- 每种 CTE 与 TOTAL 延迟的同时间轴叠加图（命中率≥60%才绘制叠加，否则图中提示）
- R2V 三个组分随时间的曲线（total 与 moving 两种）
- 输出健康度报告/覆盖图/残差图及各类统计

请根据你的数据路径修改 FILES。
"""

import os, json, math
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.signal import savgol_filter
from scipy.stats import pearsonr

# ----------------- 配置 -----------------
BASE_DIR = "./data/20250820_193054"
OUT_ROOT = "./results/diag_20250820_193054_unified_epoch"
OUT_DIR = os.path.join(OUT_ROOT, "moving_only_extended")
os.makedirs(OUT_DIR, exist_ok=True)

FILES = {
    'pose_csv':       os.path.join(BASE_DIR, "transformed_pose_20250820_192918.csv"),
    'r2v_csv':        os.path.join(BASE_DIR, "r2v_latency_20250820_193152.csv"),
    'planner_csv':    os.path.join(BASE_DIR, "planner_timing_20250820_193152.csv"),
    'v2r_csv':        os.path.join(BASE_DIR, "transceiver_latency_20250820_193054.csv"),
    'tracking_csv':   os.path.join(BASE_DIR, "tracking_error_20250820_193152.csv"),
    'path_csv':       os.path.join(BASE_DIR, "path_20250820_193152.csv"),
    'trajectory_csv': os.path.join(BASE_DIR, "trajectory_20250820_193152.csv"),
}

# 运行参数
WINDOW_MS = 300.0
MICRO_SCAN = True
MICRO_SCAN_RANGE = 2.0
MICRO_SCAN_STEP = 0.01

# 运动阈值
USE_MOVING_MASK = True
V_THRESH = 0.08
DISP_THRESH = 0.015

# V2R 事件策略
V2R_EVENT_STRATEGY = "MERGE_PREF_RECEIVED"   # RECEIVED_ONLY | SENT_ONLY | MERGE_PREF_RECEIVED
SENT_EVENT = "CMD_SENT_BY_NRF"
RECV_EVENT = "CMD_RECEIVED"

# 基准时间下采样（0 表示不栅格化）
BASE_GRID_MS = 0  # 若你的 pose 为主并不过密，建议 0；若过密可改为 25 贴近 40Hz

# 参考轨平滑
SMOOTH_WIN = 31
POLY_STRIDE = 3

# 统计与图参数
GAP_THRESH_S = 1.0
ROLL_W_S = 3.0
ROLL_S_S = 0.3
MIN_N = 10
LAG_SCAN_MAX_S = 1.5
LAG_SCAN_STEP_S = 0.05

HIT_THRESH_FOR_OVERLAY = 0.60  # 叠加图的对齐率阈值

sns.set_theme(style="whitegrid", font_scale=1.0)
COLORS = {'R2V':'#1f77b4', 'PLN':'#ff7f0e', 'V2R':'#2ca02c', 'TOTAL':'#9467bd',
          'R2V_adv':'#4c78a8','R2V_ingest':'#72b7b2','R2V_sense':'#a1c9f4',
          'CTE':'#e15759', 'CTE2':'#d62728', 'CTE3':'#c44e52'}

def log(msg): print(msg, flush=True)

# ----------------- 工具 -----------------
def nearest_join(base_times, other_times, other_values, window_ms):
    base_times = np.asarray(base_times, float)
    other_times = np.asarray(other_times, float)
    other_values = np.asarray(other_values, float)
    res = np.full(base_times.size, np.nan, float)
    if other_times.size == 0: return res
    idxs = np.searchsorted(other_times, base_times)
    max_dt = window_ms/1000.0
    for i, t in enumerate(base_times):
        cand = []
        if idxs[i] < other_times.size: cand.append(idxs[i])
        if idxs[i] > 0: cand.append(idxs[i]-1)
        if not cand: continue
        j = min(cand, key=lambda k: abs(other_times[k]-t))
        dt = abs(other_times[j]-t)
        if dt <= max_dt:
            res[i] = other_values[j]
    return res

def describe(name, t):
    t = np.asarray(t, float); t = t[np.isfinite(t)]
    if t.size == 0: return f"{name}: N=0"
    return f"{name}: N={t.size}, range=[{t.min():.3f},{t.max():.3f}] span={t.max()-t.min():.3f}s"

def is_epoch_seconds(arr):
    arr = np.asarray(arr, float); arr = arr[np.isfinite(arr)]
    if arr.size == 0: return False
    q50 = float(np.nanmedian(arr)); return 1e9 <= q50 <= 2e9

def segment_indices(t, valid_mask, gap_thresh):
    idx = np.where(valid_mask)[0]
    if idx.size == 0: return []
    segs = []; s = idx[0]
    for k in range(1, idx.size):
        if (t[idx[k]] - t[idx[k-1]]) > gap_thresh:
            segs.append((s, idx[k-1])); s = idx[k]
    segs.append((s, idx[-1])); return segs

def grid_time(t, grid_ms):
    if grid_ms <= 0: return np.array(t, float)
    t = np.asarray(t, float)
    t0 = float(t.min()); step = grid_ms/1000.0
    n = int(math.floor((t.max()-t0)/step))+1
    return t0 + np.arange(n)*step

def qstats(arr):
    arr = np.asarray(arr, float); arr = arr[np.isfinite(arr)]
    if arr.size == 0: return {'N':0}
    return {'N':int(arr.size),'mean':float(np.mean(arr)),'p50':float(np.percentile(arr,50)),
            'p90':float(np.percentile(arr,90)),'p95':float(np.percentile(arr,95)),'p99':float(np.percentile(arr,99))}

# ----------------- CTE 相关 -----------------
def point_to_segment_distance_and_cte(point, seg_start, seg_end):
    p = np.asarray(point, float); a = np.asarray(seg_start, float); b = np.asarray(seg_end, float)
    ab = b - a; ab2 = float(np.dot(ab, ab))
    if ab2 < 1e-12:
        d = float(np.linalg.norm(p - a)); return 0.0, d, 0.0
    ap = p - a; t = float(np.clip(np.dot(ap, ab)/ab2, 0, 1))
    proj = a + t*ab; v = p - proj; d = float(np.linalg.norm(v))
    cross_z = ab[0]*(p[1]-a[1]) - ab[1]*(p[0]-a[0]); cte = float(np.sign(cross_z) * d)
    return cte, d, t

def calculate_cte_to_polyline(point, poly):
    if poly.shape[0] < 2: return np.nan
    best = 1e18; best_cte = np.nan
    for i in range(poly.shape[0]-1):
        cte, dist, _ = point_to_segment_distance_and_cte(point, poly[i], poly[i+1])
        if dist < best: best = dist; best_cte = cte
    return best_cte

def build_reference_path_from_series(x, y, smooth_win=31, poly_stride=3):
    pts = np.column_stack([x, y]).astype(float)
    pts = pts[np.isfinite(pts).all(axis=1)]
    if pts.shape[0] < 5: return pts
    try:
        win = smooth_win
        while win >= 5 and win % 2 == 1:
            if win < pts.shape[0]:
                xs = savgol_filter(pts[:,0], win, 2, mode='interp')
                ys = savgol_filter(pts[:,1], win, 2, mode='interp')
                pts = np.column_stack([xs, ys]); break
            win -= 2
    except Exception:
        pass
    if poly_stride > 1: pts = pts[::poly_stride]
    return pts

# ----------------- 数据加载与桥接 -----------------
def load_pose():
    df = pd.read_csv(FILES['pose_csv'])
    if 'ros_time_epoch_s' not in df.columns:
        raise RuntimeError("pose_csv 需包含 ros_time_epoch_s")
    t = pd.to_numeric(df['ros_time_epoch_s'], errors='coerce').to_numpy(float)
    return df, t

def compute_moving_mask(df_pose):
    t = pd.to_numeric(df_pose['ros_time_epoch_s'], errors='coerce').to_numpy(float)
    if {'vx_mps','vy_mps'}.issubset(df_pose.columns):
        vx = pd.to_numeric(df_pose['vx_mps'], errors='coerce').to_numpy(float)
        vy = pd.to_numeric(df_pose['vy_mps'], errors='coerce').to_numpy(float)
        v = np.sqrt(vx*vx + vy*vy); moving = (v >= V_THRESH)
    elif {'x','y'}.issubset(df_pose.columns):
        x = pd.to_numeric(df_pose['x'], errors='coerce').to_numpy(float)
        y = pd.to_numeric(df_pose['y'], errors='coerce').to_numpy(float)
        disp = np.hypot(np.diff(x), np.diff(y)); disp = np.r_[disp[:1], disp]
        moving = (disp >= DISP_THRESH)
    else:
        moving = np.ones_like(t, dtype=bool)
    return moving

def load_v2r_epoch():
    df = pd.read_csv(FILES['v2r_csv'], comment='#')
    # 提取 SENT/RECEIVED 两类
    if 'event_type' in df.columns:
        df_sent = df[df['event_type']==SENT_EVENT].copy()
        df_recv = df[df['event_type']==RECV_EVENT].copy()
    else:
        df_sent = df.copy(); df_recv = pd.DataFrame(columns=df.columns)

    def pick_time(df_):
        if 'wall_time' in df_.columns:
            return pd.to_numeric(df_['wall_time'], errors='coerce').to_numpy(float)
        elif 'ros_time_epoch_s' in df_.columns:
            return pd.to_numeric(df_['ros_time_epoch_s'], errors='coerce').to_numpy(float)
        else:
            return np.array([])

    def pick_latency(df_):
        for c in ['serial_latency_ms','e2e_latency_ms','delay_ms','v2r_latency_ms']:
            if c in df_.columns: return pd.to_numeric(df_[c], errors='coerce').to_numpy(float)
        return np.array([])

    # 按 sequence_id 去重，保留最后一条
    def dedup_by_seq(df_):
        if 'sequence_id' in df_.columns and 'wall_time' in df_.columns:
            df_ = df_.sort_values(['sequence_id','wall_time']).drop_duplicates('sequence_id', keep='last')
        return df_

    df_sent = dedup_by_seq(df_sent)
    df_recv = dedup_by_seq(df_recv)

    t_sent = pick_time(df_sent); lat_sent = pick_latency(df_sent)
    t_recv = pick_time(df_recv); lat_recv = pick_latency(df_recv)

    # 根据策略输出主序列
    if V2R_EVENT_STRATEGY == "RECEIVED_ONLY":
        t, lat = t_recv, lat_recv; src = "RECEIVED"
    elif V2R_EVENT_STRATEGY == "SENT_ONLY":
        t, lat = t_sent, lat_sent; src = "SENT"
    else:
        # MERGE_PREF_RECEIVED
        if t_recv.size > 0:
            t, lat = t_recv, lat_recv; src = "MERGE(pref=RECEIVED)"
        elif t_sent.size > 0:
            t, lat = t_sent, lat_sent; src = "MERGE(fallback=SENT)"
        else:
            t, lat, src = np.array([]), np.array([]), "EMPTY"

    m = np.isfinite(t) & np.isfinite(lat)
    t, lat = t[m], lat[m]
    idx = np.argsort(t); t, lat = t[idx], lat[idx]

    return {'t': t, 'lat': lat, 'src': src,
            't_sent': t_sent, 'lat_sent': lat_sent, 't_recv': t_recv, 'lat_recv': lat_recv}

def load_planner_epoch(v2r_epoch_median):
    df = pd.read_csv(FILES['planner_csv'])
    if 'ros_time' not in df.columns:
        return np.array([]), np.array([])
    pln_247 = pd.to_numeric(df['ros_time'], errors='coerce').to_numpy(float)
    col = next((c for c in ['delta_planner_ms','planner_delay_ms','planner_latency_ms','latency_ms'] if c in df.columns), None)
    if col is None: return np.array([]), np.array([])
    lat = pd.to_numeric(df[col], errors='coerce').to_numpy(float)
    m = np.isfinite(pln_247) & np.isfinite(lat)
    pln_247, lat = pln_247[m], lat[m]
    if pln_247.size == 0: return np.array([]), np.array([])
    shift = float(v2r_epoch_median - np.nanmedian(pln_247))
    t = pln_247 + shift
    idx = np.argsort(t); t, lat = t[idx], lat[idx]
    log(f"[bridge] PLN shift={shift:.6f} -> "+describe("PLN(epoch)", t))
    return t, lat

def load_r2v_epoch(v2r_epoch_median):
    df = pd.read_csv(FILES['r2v_csv'])
    # 时间列自动识别并桥接
    if 'ros_time_epoch_s' in df.columns:
        t_raw = pd.to_numeric(df['ros_time_epoch_s'], errors='coerce').to_numpy(float)
    elif 'ros_time_fixed' in df.columns:
        t_raw = pd.to_numeric(df['ros_time_fixed'], errors='coerce').to_numpy(float)
    elif 'ros_time' in df.columns:
        t_raw = pd.to_numeric(df['ros_time'], errors='coerce').to_numpy(float)
    else:
        raise RuntimeError("R2V 缺少时间列")
    if not is_epoch_seconds(t_raw):
        shift = float(v2r_epoch_median - np.nanmedian(t_raw))
        t = t_raw + shift
        log(f"[bridge] R2V shift={shift:.6f}")
    else:
        t = t_raw; log("[bridge] R2V already epoch")

    must = ['delta_r2v_ms','delta_adv_ms','delta_ingest_ms','delta_sense_ms']
    for c in must:
        if c not in df.columns: raise RuntimeError(f"R2V 缺少列: {c}")
    r2v_total = pd.to_numeric(df['delta_r2v_ms'], errors='coerce').to_numpy(float)
    r2v_adv   = pd.to_numeric(df['delta_adv_ms'], errors='coerce').to_numpy(float)
    r2v_ing   = pd.to_numeric(df['delta_ingest_ms'], errors='coerce').to_numpy(float)
    r2v_sen   = pd.to_numeric(df['delta_sense_ms'], errors='coerce').to_numpy(float)

    m = np.isfinite(t) & np.isfinite(r2v_total)
    t, r2v_total, r2v_adv, r2v_ing, r2v_sen = t[m], r2v_total[m], r2v_adv[m], r2v_ing[m], r2v_sen[m]
    idx = np.argsort(t)
    return t[idx], r2v_total[idx], r2v_adv[idx], r2v_ing[idx], r2v_sen[idx]

def micro_scan_shift(base_t, other_t, window_ms, scan_range=2.0, step=0.01):
    if len(other_t) == 0 or len(base_t) == 0: return 0.0, 0.0
    shifts = np.arange(-scan_range, scan_range + 1e-12, step)
    best_shift, best_hit = 0.0, -1.0
    ones = np.ones_like(other_t, float)
    for s in shifts:
        hit = 1.0 - float(np.mean(np.isnan(nearest_join(base_t, other_t + s, ones, window_ms))))
        if hit > best_hit:
            best_hit, best_shift = hit, s
    return float(best_shift), float(best_hit)

def crop_to_intersection(base_t, ts_list):
    # 求交集窗口 [tmin, tmax]，返回裁剪后的 base_t 以及窗口
    finite_ranges = [(np.nanmin(t), np.nanmax(t)) for t in ts_list if t.size > 0 and np.isfinite(t).any()]
    if len(finite_ranges) == 0:
        return base_t, (np.nan, np.nan)
    tmin = max(r[0] for r in finite_ranges)
    tmax = min(r[1] for r in finite_ranges)
    if not np.isfinite(tmin) or not np.isfinite(tmax) or tmax <= tmin:
        return base_t, (np.nan, np.nan)
    base_t_c = base_t[(base_t >= tmin) & (base_t <= tmax)]
    return base_t_c, (tmin, tmax)

# ----------------- 参考轨与 CTE 计算 -----------------
def load_xy(df, candx, candy):
    cx = next((c for c in candx if c in df.columns), None)
    cy = next((c for c in candy if c in df.columns), None)
    if not cx or not cy: return None, None
    x = pd.to_numeric(df[cx], errors='coerce').to_numpy(float)
    y = pd.to_numeric(df[cy], errors='coerce').to_numpy(float)
    return x, y

def bridge_247_to_epoch(df, v2r_epoch_median):
    if 'ros_time_epoch_s' in df.columns:
        t_raw = pd.to_numeric(df['ros_time_epoch_s'], errors='coerce').to_numpy(float)
    elif 'ros_time' in df.columns:
        t_raw = pd.to_numeric(df['ros_time'], errors='coerce').to_numpy(float)
    else:
        return np.array([])
    if not is_epoch_seconds(t_raw):
        shift = float(v2r_epoch_median - np.nanmedian(t_raw))
        t = t_raw + shift
        return t
    return t_raw

def compute_cte_series(points_x, points_y, ref_poly):
    pts = np.column_stack([points_x, points_y]).astype(float)
    pts = pts[np.isfinite(pts).all(axis=1)]
    cte = np.array([calculate_cte_to_polyline(p, ref_poly) for p in pts], float)
    return cte

# ----------------- 画图辅助 -----------------
def plot_segments(ax, x, y, color, label, t0):
    valid = np.isfinite(y); segs = segment_indices(x, valid, GAP_THRESH_S)
    if not segs:
        ax.text(0.5,0.5,f'no data: {label}', transform=ax.transAxes, ha='center', va='center', color=color); return
    for a,b in segs: ax.plot(x[a:b+1]-t0, y[a:b+1], color=color, lw=1.1, alpha=0.9, label=label if (a,b)==segs[0] else None)

def overlay_cte_with_total_png(fname, base_t, total_ms, cte, title, tlabel="time since start (s)"):
    fig,ax1 = plt.subplots(figsize=(12,4))
    t0 = base_t[0]
    plot_segments(ax1, base_t, total_ms, COLORS['TOTAL'], 'TOTAL', t0)
    ax1.set_xlabel(tlabel); ax1.set_ylabel('latency (ms)', color=COLORS['TOTAL']); ax1.tick_params(axis='y', labelcolor=COLORS['TOTAL'])
    ax2 = ax1.twinx()
    validC = np.isfinite(cte); segsC = segment_indices(base_t, validC, GAP_THRESH_S)
    if not segsC:
        ax2.text(0.5, 0.5, 'no CTE data', transform=ax2.transAxes, ha='center', va='center', color=COLORS['CTE'])
    else:
        for a,b in segsC: ax2.plot(base_t[a:b+1]-t0, cte[a:b+1], color=COLORS['CTE'], lw=1.0, alpha=0.85, label='CTE' if (a,b)==segsC[0] else None)
    ax2.set_ylabel('CTE (m)', color=COLORS['CTE']); ax2.tick_params(axis='y', labelcolor=COLORS['CTE'])
    lines,labels = ax1.get_legend_handles_labels(); lines2,labels2 = ax2.get_legend_handles_labels()
    if lines or lines2: ax1.legend(lines+lines2, labels+labels2, ncol=2, loc='upper right', fontsize=9)
    ax1.set_title(title)
    fig.tight_layout(); fig.savefig(fname, dpi=300); plt.close(fig)

# ----------------- 主流程 -----------------
def main():
    # 基础：pose 作为初始 base 轴
    df_pose, base_t_raw = load_pose()
    log(describe("BASE (epoch)", base_t_raw))

    # V2R
    v2r_all = load_v2r_epoch()
    t_v2r, lat_v2r = v2r_all['t'], v2r_all['lat']
    log(f"V2R source: {v2r_all['src']}")
    log(describe("V2R(epoch)", t_v2r))
    if t_v2r.size == 0: raise RuntimeError("V2R 时间为空，无法桥接其他流")

    # Planner
    t_pln, lat_pln = load_planner_epoch(np.nanmedian(t_v2r))

    # R2V
    t_r2v, r2v_total, r2v_adv, r2v_ing, r2v_sen = load_r2v_epoch(np.nanmedian(t_v2r))
    log(describe("R2V(epoch)", t_r2v))

    # 微调（相对于 base 轴，先使用 pose 的 base_t_raw；后续我们会裁剪）
    base_t_for_scan = base_t_raw
    if MICRO_SCAN:
        s_r2v, h_r2v = micro_scan_shift(base_t_for_scan, t_r2v, WINDOW_MS, MICRO_SCAN_RANGE, MICRO_SCAN_STEP)
        s_pln, h_pln = micro_scan_shift(base_t_for_scan, t_pln, WINDOW_MS, MICRO_SCAN_RANGE, MICRO_SCAN_STEP) if t_pln.size>0 else (0.0,0.0)
        s_v2r, h_v2r = micro_scan_shift(base_t_for_scan, t_v2r, WINDOW_MS, MICRO_SCAN_RANGE, MICRO_SCAN_STEP)
        t_r2v += s_r2v; t_pln += s_pln; t_v2r += s_v2r
        log(f"[micro-scan] shifts(s): R2V={s_r2v:+.3f} (hit={h_r2v:.2%}), PLN={s_pln:+.3f} (hit={h_pln:.2%}), V2R={s_v2r:+.3f} (hit={h_v2r:.2%})")

    # 共同覆盖裁剪：以短对长（基于 R2V/PLN/V2R/pose）
    streams_for_intersection = [t_r2v, t_v2r]
    if t_pln.size>0: streams_for_intersection.append(t_pln)
    base_t = np.array(base_t_raw, float)
    base_t, (tmin, tmax) = crop_to_intersection(base_t, streams_for_intersection + [base_t])
    log(f"[crop] intersection window: [{tmin:.3f}, {tmax:.3f}], base after crop: "+describe("BASE_cropped", base_t))

    # 可选：基准时间栅格化（避免 base 远密于事件）
    if BASE_GRID_MS > 0 and base_t.size>0:
        base_t_grid = grid_time(base_t, BASE_GRID_MS)
        # 只保留交集窗口内的格点
        base_t = base_t_grid[(base_t_grid >= tmin) & (base_t_grid <= tmax)]
        log(describe("BASE_gridded", base_t))

    # moving 掩码（基于 pose）
    moving_pose_mask_series = compute_moving_mask(df_pose) if USE_MOVING_MASK else np.ones_like(base_t_raw, dtype=bool)
    # 对齐 moving mask 到裁剪后的 base_t
    t_pose_series = pd.to_numeric(df_pose['ros_time_epoch_s'], errors='coerce').to_numpy(float)
    moving_on_base = nearest_join(base_t, t_pose_series, moving_pose_mask_series.astype(float), window_ms=1000.0) > 0.5
    log(f"[moving] fraction on cropped base = {moving_on_base.mean():.2%}")

    # 对齐 R2V/PLN/V2R 到 base_t（裁剪后）
    def align_and_hit(name, t_src, y_src):
        y = nearest_join(base_t, t_src, y_src, WINDOW_MS)
        hit = float(np.isfinite(y).mean())
        log(f"[align] {name} hit={hit:.2%} (N={len(y)})")
        return y, hit
    aligned_r2v, hit_r2v = align_and_hit("R2V_total", t_r2v, r2v_total)
    aligned_r2v_adv, _ = align_and_hit("R2V_adv", t_r2v, r2v_adv)
    aligned_r2v_ing, _ = align_and_hit("R2V_ing", t_r2v, r2v_ing)
    aligned_r2v_sen, _ = align_and_hit("R2V_sense", t_r2v, r2v_sen)
    aligned_pln, hit_pln = align_and_hit("PLN", t_pln, lat_pln) if t_pln.size>0 else (np.full(base_t.size, np.nan), 0.0)
    aligned_v2r, hit_v2r = align_and_hit("V2R", t_v2r, lat_v2r)

    # total 与 moving 两种
    total_all = aligned_r2v + aligned_pln + aligned_v2r
    if USE_MOVING_MASK:
        r2v_m     = np.where(moving_on_base, aligned_r2v,     np.nan)
        r2v_adv_m = np.where(moving_on_base, aligned_r2v_adv, np.nan)
        r2v_ing_m = np.where(moving_on_base, aligned_r2v_ing, np.nan)
        r2v_sen_m = np.where(moving_on_base, aligned_r2v_sen, np.nan)
        pln_m     = np.where(moving_on_base, aligned_pln,     np.nan)
        v2r_m     = np.where(moving_on_base, aligned_v2r,     np.nan)
        total_m   = r2v_m + pln_m + v2r_m
    else:
        r2v_m, r2v_adv_m, r2v_ing_m, r2v_sen_m = aligned_r2v, aligned_r2v_adv, aligned_r2v_ing, aligned_r2v_sen
        pln_m, v2r_m, total_m = aligned_pln, aligned_v2r, total_all

    # ----------------- 三种 CTE 计算 -----------------
    # 读取 tracking（时间桥接到 epoch）
    df_tr = pd.read_csv(FILES['tracking_csv'])
    if 'ros_time' in df_tr.columns:
        tr_raw_t = pd.to_numeric(df_tr['ros_time'], errors='coerce').to_numpy(float)
    elif 'ros_time_fixed' in df_tr.columns:
        tr_raw_t = pd.to_numeric(df_tr['ros_time_fixed'], errors='coerce').to_numpy(float)
    elif 'timestamp_monotonic_ns' in df_tr.columns:
        tr_raw_t = pd.to_numeric(df_tr['timestamp_monotonic_ns'], errors='coerce').to_numpy(float) * 1e-9
    else:
        tr_raw_t = np.array([])
    if tr_raw_t.size > 0 and not is_epoch_seconds(tr_raw_t):
        shift_trk = float(np.nanmedian(t_v2r) - np.nanmedian(tr_raw_t))
        t_tr = tr_raw_t + shift_trk; log(f"[bridge] TRK shift={shift_trk:.6f}")
    else:
        t_tr = tr_raw_t; log("[bridge] TRK already epoch" if tr_raw_t.size>0 else "[bridge] TRK time missing")
    col_x = next((c for c in ['vehicle_x','x','pos_x'] if c in df_tr.columns), None)
    col_y = next((c for c in ['vehicle_y','y','pos_y'] if c in df_tr.columns), None)
    tr_x = pd.to_numeric(df_tr[col_x], errors='coerce').to_numpy(float) if col_x else np.array([])
    tr_y = pd.to_numeric(df_tr[col_y], errors='coerce').to_numpy(float) if col_y else np.array([])

    # 读取 path（epoch 桥接）
    df_path = pd.read_csv(FILES['path_csv']) if os.path.exists(FILES['path_csv']) else pd.DataFrame()
    t_path = bridge_247_to_epoch(df_path, np.nanmedian(t_v2r)) if not df_path.empty else np.array([])
    path_x, path_y = (load_xy(df_path, ['x','pos_x','path_x'], ['y','pos_y','path_y']) if not df_path.empty else (None, None))

    # 读取 trajectory（epoch 桥接）
    df_traj = pd.read_csv(FILES['trajectory_csv']) if os.path.exists(FILES['trajectory_csv']) else pd.DataFrame()
    t_traj = bridge_247_to_epoch(df_traj, np.nanmedian(t_v2r)) if not df_traj.empty else np.array([])
    traj_x, traj_y = (load_xy(df_traj, ['x','pos_x','traj_x'], ['y','pos_y','traj_y']) if not df_traj.empty else (None, None))

    # 读取 pose 坐标
    pose_x, pose_y = load_xy(df_pose, ['x'], ['y']) if not df_pose.empty else (None, None)

    # 构建参考 polyline
    # A) tracking 自举参考
    ref_track_poly = build_reference_path_from_series(tr_x, tr_y, SMOOTH_WIN, POLY_STRIDE) if tr_x.size>0 and tr_y.size>0 else np.empty((0,2))
    # B) path poly
    ref_path_poly = build_reference_path_from_series(path_x, path_y, SMOOTH_WIN, POLY_STRIDE) if path_x is not None and path_y is not None else np.empty((0,2))

    # 计算三类 CTE 的原始序列与时间
    cte_tracking_series = np.array([calculate_cte_to_polyline([x,y], ref_track_poly) for x,y in np.column_stack([tr_x, tr_y])], float) if ref_track_poly.shape[0]>=2 else np.array([])
    cte_pose_path_series = np.array([calculate_cte_to_polyline([x,y], ref_path_poly) for x,y in np.column_stack([pose_x, pose_y])], float) if ref_path_poly.shape[0]>=2 and pose_x is not None else np.array([])
    cte_traj_path_series = np.array([calculate_cte_to_polyline([x,y], ref_path_poly) for x,y in np.column_stack([traj_x, traj_y])], float) if ref_path_poly.shape[0]>=2 and traj_x is not None else np.array([])

    # 对齐到裁剪后的 base_t（注意：pose_path 的 CTE 可以“用 pose 的时间为基准”）
    # 1) tracking-based CTE 用 tracking 时间对齐
    cte_tracking_on_base = nearest_join(base_t, t_tr, cte_tracking_series, window_ms=max(200.0, WINDOW_MS)) if t_tr.size>0 else np.full(base_t.size, np.nan)
    hit_cte_tracking = float(np.isfinite(cte_tracking_on_base).mean())

    # 2) pose_path CTE：我们用 pose 的“原始时序”t_pose_series 直接对齐到裁剪后的 base_t
    cte_pose_path_on_base = nearest_join(base_t, t_pose_series, cte_pose_path_series, window_ms=max(200.0, WINDOW_MS)) if cte_pose_path_series.size>0 else np.full(base_t.size, np.nan)
    hit_cte_pose_path = float(np.isfinite(cte_pose_path_on_base).mean())

    # 3) traj_path CTE：用 trajectory 的时间对齐
    cte_traj_path_on_base = nearest_join(base_t, t_traj, cte_traj_path_series, window_ms=max(200.0, WINDOW_MS)) if t_traj.size>0 else np.full(base_t.size, np.nan)
    hit_cte_traj_path = float(np.isfinite(cte_traj_path_on_base).mean())

    log(f"[align] CTE_tracking hit={hit_cte_tracking:.2%}, CTE_pose_path hit={hit_cte_pose_path:.2%}, CTE_traj_path hit={hit_cte_traj_path:.2%}")

    # 叠加图：当与 TOTAL 的共同命中 ≥60% 时绘制
    def overlay_if_hit(cte_arr, name, filename):
        both = np.isfinite(cte_arr) & np.isfinite(total_m)
        rate = float(both.mean())
        title = f"{name} vs TOTAL (cropped base) hit={rate*100:.1f}%"
        if rate >= HIT_THRESH_FOR_OVERLAY:
            overlay_cte_with_total_png(os.path.join(OUT_DIR, filename), base_t, total_m, cte_arr, title)
        else:
            # 绘制提示命中不足的空图
            fig,ax = plt.subplots(figsize=(10,2.8))
            ax.text(0.5,0.5,f"{title}\ninsufficient hit (<{int(HIT_THRESH_FOR_OVERLAY*100)}%)", ha='center', va='center')
            ax.axis('off'); fig.tight_layout(); fig.savefig(os.path.join(OUT_DIR, filename), dpi=200); plt.close(fig)

    overlay_if_hit(cte_tracking_on_base, "CTE_tracking", "cte_overlay_tracking.png")
    overlay_if_hit(cte_pose_path_on_base, "CTE_pose_path", "cte_overlay_pose_path.png")
    overlay_if_hit(cte_traj_path_on_base, "CTE_traj_path", "cte_overlay_traj_path.png")

    # R2V 三组分随时间曲线（total 与 moving 两种）
    def plot_r2v_components(fname, r2v_total_y, r2v_adv_y, r2v_ing_y, r2v_sen_y, pln_y, v2r_y, ttl_y, title):
        fig,ax = plt.subplots(figsize=(12,4))
        t0 = base_t[0]
        for arr, name in [(r2v_total_y,'R2V_total'), (r2v_adv_y,'R2V_adv'), (r2v_ing_y,'R2V_ingest'), (r2v_sen_y,'R2V_sense'),
                          (pln_y,'PLN'), (v2r_y,'V2R'), (ttl_y,'TOTAL')]:
            color = COLORS['R2V'] if name=='R2V_total' else COLORS.get(name, '#777')
            plot_segments(ax, base_t, arr, color, name, t0)
        ax.set_xlabel('time since start (s)'); ax.set_ylabel('latency (ms)')
        ax.set_title(title); ax.grid(True, alpha=0.3); ax.legend(ncol=4, fontsize=9)
        fig.tight_layout(); fig.savefig(os.path.join(OUT_DIR, fname), dpi=280); plt.close(fig)

    plot_r2v_components("r2v_components_total.png", aligned_r2v, aligned_r2v_adv, aligned_r2v_ing, aligned_r2v_sen, aligned_pln, aligned_v2r, total_all,
                        "Latency components (TOTAL, no moving mask)")
    plot_r2v_components("r2v_components_moving.png", r2v_m, r2v_adv_m, r2v_ing_m, r2v_sen_m, pln_m, v2r_m, total_m,
                        "Latency components (MOVING only)")

    # 导出 CSV
    out_csv = os.path.join(OUT_DIR, "aligned_components_detailed.csv")
    pd.DataFrame({
        'ros_time_epoch_s': base_t,
        'R2V_total_ms': aligned_r2v,
        'R2V_adv_ms': aligned_r2v_adv,
        'R2V_ingest_ms': aligned_r2v_ing,
        'R2V_sense_ms': aligned_r2v_sen,
        'PLN_ms': aligned_pln,
        'V2R_ms': aligned_v2r,
        'TOTAL_ms': total_all,
        'TOTAL_moving_ms': total_m,
        'CTE_tracking_m': cte_tracking_on_base,
        'CTE_pose_path_m': cte_pose_path_on_base,
        'CTE_traj_path_m': cte_traj_path_on_base,
        'is_moving': np.where(moving_on_base, 1, 0)
    }).to_csv(out_csv, index=False)
    log(f"[SAVE] {out_csv}")

    # 简要健康度报告
    def nearest_dt_residuals(base_t, t_src):
        # 返回匹配时间差分布（带符号：src最近点时间 - base）
        base = np.asarray(base_t, float); src = np.asarray(t_src, float)
        if src.size == 0 or base.size == 0: return np.array([])
        idxs = np.searchsorted(src, base)
        res = np.full(base.size, np.nan, float); max_dt = WINDOW_MS/1000.0
        for i,t in enumerate(base):
            cand = []
            if idxs[i] < src.size: cand.append(idxs[i])
            if idxs[i] > 0: cand.append(idxs[i]-1)
            if not cand: continue
            j = min(cand, key=lambda k: abs(src[k]-t))
            dt = src[j]-t
            if abs(dt) <= max_dt: res[i] = dt
        return res

    dt_r2v = nearest_dt_residuals(base_t, t_r2v)
    dt_pln = nearest_dt_residuals(base_t, t_pln)
    dt_v2r = nearest_dt_residuals(base_t, t_v2r)

    report = {
        'base': {'N': int(base_t.size), 'tmin': float(base_t.min()) if base_t.size else None, 'tmax': float(base_t.max()) if base_t.size else None},
        'coverage': {
            'R2V': {'N': int(t_r2v.size), 'tmin': float(np.nanmin(t_r2v)) if t_r2v.size else None, 'tmax': float(np.nanmax(t_r2v)) if t_r2v.size else None},
            'PLN': {'N': int(t_pln.size), 'tmin': float(np.nanmin(t_pln)) if t_pln.size else None, 'tmax': float(np.nanmax(t_pln)) if t_pln.size else None},
            'V2R': {'N': int(t_v2r.size), 'tmin': float(np.nanmin(t_v2r)) if t_v2r.size else None, 'tmax': float(np.nanmax(t_v2r)) if t_v2r.size else None},
            'intersection_window': {'tmin': float(tmin) if np.isfinite(tmin) else None, 'tmax': float(tmax) if np.isfinite(tmax) else None}
        },
        'hits_on_base': {'R2V_total': float(hit_r2v), 'PLN': float(hit_pln), 'V2R': float(hit_v2r),
                         'CTE_tracking': float(hit_cte_tracking), 'CTE_pose_path': float(hit_cte_pose_path), 'CTE_traj_path': float(hit_cte_traj_path)},
        'dt_residuals_ms': {
            'R2V': qstats(dt_r2v*1000.0),
            'PLN': qstats(dt_pln*1000.0),
            'V2R': qstats(dt_v2r*1000.0)
        },
        'micro_scan': {'range_s': MICRO_SCAN_RANGE, 'step_s': MICRO_SCAN_STEP}
    }
    with open(os.path.join(OUT_DIR, "alignment_report.json"), "w") as f:
        json.dump(report, f, indent=2)
    log("[SAVE] alignment_report.json")

    # 残差直方图
    plt.figure(figsize=(10,3.6))
    for dt, lbl, color in [(dt_r2v, 'R2V', COLORS['R2V']), (dt_pln, 'PLN', COLORS['PLN']), (dt_v2r, 'V2R', COLORS['V2R'])]:
        arr = dt[np.isfinite(dt)]*1000.0
        if arr.size>0: sns.kdeplot(arr, label=lbl, fill=True, alpha=0.18, color=color)
    plt.axvline(0, color='#444', lw=0.8)
    plt.xlabel('match residual dt (ms) [src_time - base_time]'); plt.ylabel('density'); plt.title('Nearest-match time residuals')
    plt.legend(); plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR,'dt_residuals.png'), dpi=280); plt.close()

    # 覆盖条形图
    def coverage_timeline():
        rows = []
        def add_row(name, t):
            if t.size==0: return
            rows.append((name, float(t.min()), float(t.max())))
        add_row('BASE', base_t)
        add_row('R2V', t_r2v)
        if t_pln.size>0: add_row('PLN', t_pln)
        add_row('V2R', t_v2r)
        if len(rows)==0: return
        labels = [r[0] for r in rows]
        starts = [r[1] for r in rows]
        ends = [r[2] for r in rows]
        t0 = min(starts); span = max(ends)-t0
        fig,ax = plt.subplots(figsize=(10,0.6+0.5*len(labels)))
        for i,(s,e,lbl) in enumerate(zip(starts, ends, labels)):
            ax.hlines(i, s-t0, e-t0, colors='k', lw=6)
            ax.text(e-t0, i+0.1, lbl, fontsize=9)
        ax.set_xlabel('time since earliest (s)'); ax.set_yticks([]); ax.set_title('Coverage timeline')
        fig.tight_layout(); fig.savefig(os.path.join(OUT_DIR,'coverage_timeline.png'), dpi=260); plt.close(fig)
    coverage_timeline()

    log(f"[DONE] outputs in {OUT_DIR}")

if __name__ == "__main__":
    main()