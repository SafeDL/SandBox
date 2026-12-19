#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Alignment + Latency + CTE (Pose-level cleaned geometry, strict time-axis alignment)

What’s fixed versus previous version:
1) Strict time-axis alignment: latency and all CTE series are re-joined on a strict
   common time axis, ensuring identical start/end and one-to-one correspondence.
2) Naming: use "latency" in figures/legends instead of "TOTAL".
3) Output figures:
   - Two timeline chains (both total and moving):
       a) R2V internal chain (adv + ingest + sense = r2v_total)
       b) Latency chain (r2v_total + planner + v2r = latency)
   - Components vs latency scatter + trend bands
   - Three CTE overlays: tracking, pose–path, trajectory–path (only when hit≥60%).
4) CTE computation: point-to-polyline signed perpendicular distance via SegmentGrid.
5) Geometry: path/trajectory are downsampled at pose cadence first, then lightly cleaned.

Inputs are taken from FILES (CSV paths you provided).
"""

import os, json, math, time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import pearsonr, spearmanr

sns.set_theme(style="whitegrid", font_scale=1.0)

# ===================== 配置 =====================
BASE_DIR = "./data/20250820_193054"
OUT_ROOT = "./results/diag_20250820_193054_unified_epoch"
OUT_DIR = os.path.join(OUT_ROOT, "five_layer_pose_level_clean_fixed")
os.makedirs(OUT_DIR, exist_ok=True)

FILES = {
    'pose_csv':       os.path.join(BASE_DIR, "transformed_pose_20250820_192918.csv"),
    'r2v_csv':        os.path.join(BASE_DIR, "r2v_latency_20250820_193152.csv"),
    'planner_csv':    os.path.join(BASE_DIR, "planner_timing_20250820_193152.csv"),
    'v2r_csv':        os.path.join(BASE_DIR, "transceiver_latency_20250820_193054.csv"),
    'tracking_csv':   os.path.join(BASE_DIR, "tracking_error_20250820_193152.csv"),
    'path_csv':       os.path.join(BASE_DIR, "path_20250820_192918.csv"),
    'trajectory_csv': os.path.join(BASE_DIR, "trajectory_20250820_192918.csv"),
}

# 对齐/时间栅格
MICRO_SCAN = True
MICRO_RANGE_S = 2.0
MICRO_STEP_S  = 0.01
WINDOW_MS = 300.0           # 通用 join 窗口
WINDOW_MS_CTE = 150.0       # CTE join 窗口（更严格）
HIT_THRESH_FOR_OVERLAY = 0.50
BASE_GRID_MODE = "AUTO"     # AUTO | FIXED | NONE
BASE_FIXED_GRID_MS = 25

# pose-level 去重参数
POSE_ALIGN_WIN_S = 0.05     # path/traj 相对 pose 的时间窗口（秒）
POSE_ALIGN_MIN_DIST = 0.05  # 空间去重最小阈值（米）

# Clean path 轻量参数（pose 级之后再清理）
RDP_EPSILON_M = 0.05
RESAMPLE_STEP_M = 0.20
MAX_REF_POINTS = 6000

# CTE 索引与规模控制
GRID_CELL_M = 3.0
TRAJ_SAMPLE_STRIDE = 3
TRAJ_MAX_POINTS = 60000
USE_MOVING_ONLY_FOR_TRAJ = True

# moving 掩码
USE_MOVING_MASK = True
V_THRESH = 0.08
DISP_THRESH = 0.015

# V2R 事件
V2R_EVENT_STRATEGY = "MERGE_PREF_RECEIVED"
SENT_EVENT = "CMD_SENT_BY_NRF"
RECV_EVENT = "CMD_RECEIVED"

# SVD 粗对齐（诊断）
ENABLE_SVD_COARSE = True
SVD_SEARCH_RANGE_S = 10.0
SVD_SEARCH_STEP_S  = 0.02
SVD_MIN_POINTS = 200

# 绘图
GAP_THRESH_S = 1.0
COLORS = {
    'R2V_total':'#1f77b4','R2V_adv':'#4c78a8','R2V_ing':'#72b7b2','R2V_sen_ms':'#a1c9f4',
    'PLN':'#ff7f0e','V2R':'#2ca02c','LAT':'#9467bd','RESID':'#8c564b',
    'CTE':'#e15759'
}

CTE_MEDFILT_WIN = 5  # 奇数。设为 0 关闭 CTE 轻度去毛刺

def log(msg): print(msg, flush=True)

# ===================== 基础工具 =====================
def is_epoch_seconds(arr):
    arr = np.asarray(arr, float); arr = arr[np.isfinite(arr)]
    if arr.size == 0: return False
    med = float(np.nanmedian(arr))
    return 1e9 <= med <= 2e9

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
        if dt <= max_dt: res[i] = other_values[j]
    return res

def grid_time_auto(base_t, streams):
    intervals = []
    for t in streams:
        t = np.asarray(t, float)
        if t.size >= 3:
            d = np.diff(t); d = d[(d>0) & np.isfinite(d)]
            if d.size: intervals.append(np.median(d))
    if not intervals: return base_t
    step = float(np.max(intervals))
    t0 = float(base_t.min()); n = int(math.floor((base_t.max()-t0)/step))+1
    return t0 + np.arange(n)*step

def segment_indices(t, valid_mask, gap_thresh):
    idx = np.where(valid_mask)[0]
    if idx.size == 0: return []
    segs = []; s = idx[0]
    for k in range(1, idx.size):
        if (t[idx[k]] - t[idx[k-1]]) > gap_thresh:
            segs.append((s, idx[k-1])); s = idx[k]
    segs.append((s, idx[-1])); return segs

def plot_segments(ax, x, y, color, label, t0):
    v = np.isfinite(y)
    segs = segment_indices(x, v, GAP_THRESH_S)
    if not segs: return
    for a,b in segs:
        ax.plot(x[a:b+1]-t0, y[a:b+1], color=color, lw=1.2, alpha=0.9, label=label if (a,b)==segs[0] else None)

def qstats(arr):
    arr = np.asarray(arr, float); arr = arr[np.isfinite(arr)]
    if arr.size == 0: return {'N':0}
    return {'N':int(arr.size),'mean':float(np.mean(arr)),'p50':float(np.percentile(arr,50)),
            'p90':float(np.percentile(arr,90)),'p95':float(np.percentile(arr,95)),
            'p99':float(np.percentile(arr,99)),'min':float(np.min(arr)),'max':float(np.max(arr))}

# ===================== Clean（IQR/去重/RDP/再采样） =====================
def remove_duplicates(points, threshold=0.05):
    if len(points) < 2: return np.asarray(points, float)
    pts = np.asarray(points, float)
    keep = [0]
    for i in range(1, len(pts)):
        if np.linalg.norm(pts[i]-pts[keep[-1]]) >= threshold:
            keep.append(i)
    return pts[keep]

def remove_outliers_iqr(points, iqr_factor=1.5):
    pts = np.asarray(points, float)
    if len(pts) < 4: return pts, {'outliers_removed':0,'outlier_ratio':0.0}
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    if seg.size == 0: return pts, {'outliers_removed':0,'outlier_ratio':0.0}
    Q1, Q3 = np.percentile(seg,25), np.percentile(seg,75)
    IQR = Q3-Q1; thr = Q3 + iqr_factor*IQR
    mask = np.r_[True, seg<=thr]
    return pts[mask], {'outliers_removed': int((~mask).sum()), 'outlier_ratio': float((~mask).sum()/len(pts)), 'threshold': float(thr)}

def rdp_simplify(points, epsilon=0.05):
    pts = np.asarray(points, float)
    if len(pts) < 3: return pts
    def perp_dist(p,a,b):
        if np.allclose(a,b): return np.linalg.norm(p-a)
        return np.abs(np.cross(b-a, a-p))/np.linalg.norm(b-a)
    def rdp(P):
        if len(P) < 3: return P
        a, b = P[0], P[-1]; dmax, idx = 0.0, -1
        for i in range(1,len(P)-1):
            d = perp_dist(P[i], a, b)
            if d>dmax: dmax, idx = d, i
        if dmax > epsilon:
            L = rdp(P[:idx+1]); R = rdp(P[idx:])
            return np.vstack([L[:-1], R])
        else:
            return np.vstack([a,b])
    return rdp(pts)

def resample_by_arclength(points, step=0.2, max_points=6000):
    pts = np.asarray(points, float)
    if pts.shape[0] < 2: return pts
    d = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    total = d[-1]
    if total <= step: return pts[:2]
    n = int(min(max_points, math.floor(total/step)+1))
    s = np.linspace(0, total, n)
    x = np.interp(s, d, pts[:,0]); y = np.interp(s, d, pts[:,1])
    return np.column_stack([x,y])

def clean_path_after_pose_level(points, rdp_eps=RDP_EPSILON_M, step=RESAMPLE_STEP_M, max_points=MAX_REF_POINTS):
    stats = {}
    pts = np.asarray(points, float)
    stats['pose_level_input'] = int(len(pts))
    pts, st = remove_outliers_iqr(pts); stats['after_outlier_removal']=int(len(pts)); stats['outlier']=st
    before = len(pts); pts = remove_duplicates(pts, threshold=POSE_ALIGN_MIN_DIST); stats['after_dedup']=int(len(pts)); stats['dedup_removed']=int(before-len(pts))
    before = len(pts); pts = rdp_simplify(pts, epsilon=rdp_eps); stats['after_rdp']=int(len(pts)); stats['rdp_removed']=int(before-len(pts)); stats['rdp_epsilon']=float(rdp_eps)
    pts = resample_by_arclength(pts, step=step, max_points=max_points); stats['after_resample']=int(len(pts)); stats['resample_step']=float(step)
    return pts, stats

# ===================== Pose级对齐去重 =====================
def downsample_to_pose_times(t_pose, t_other, x_other, y_other, win_s=POSE_ALIGN_WIN_S, min_dist_m=POSE_ALIGN_MIN_DIST):
    t_pose = np.asarray(t_pose, float)
    t_other = np.asarray(t_other, float)
    x_other = np.asarray(x_other, float)
    y_other = np.asarray(y_other, float)
    ok = np.isfinite(t_other) & np.isfinite(x_other) & np.isfinite(y_other)
    t_other = t_other[ok]; x_other = x_other[ok]; y_other = y_other[ok]
    if t_pose.size == 0 or t_other.size == 0:
        return np.array([]), np.array([]), np.array([])
    idxs = np.searchsorted(t_other, t_pose)
    sel_idx = []
    half = float(win_s)
    for i, tp in enumerate(t_pose):
        cand = []
        j = idxs[i]
        if j < t_other.size: cand.append(j)
        if j > 0: cand.append(j-1)
        if j+1 < t_other.size: cand.append(j+1)
        if j-2 >= 0: cand.append(j-2)
        best = -1; best_dt = 1e9
        for k in cand:
            dt = abs(t_other[k] - tp)
            if dt <= half and dt < best_dt:
                best_dt = dt; best = k
        if best >= 0:
            sel_idx.append(best)
    if not sel_idx:
        return np.array([]), np.array([]), np.array([])
    sel_idx = np.array(sorted(set(sel_idx)))
    x_seq = x_other[sel_idx]; y_seq = y_other[sel_idx]; t_seq = t_other[sel_idx]
    if x_seq.size >= 2 and min_dist_m > 0:
        keep = [0]
        for i in range(1, x_seq.size):
            if np.hypot(x_seq[i]-x_seq[keep[-1]], y_seq[i]-y_seq[keep[-1]]) >= min_dist_m:
                keep.append(i)
        keep = np.array(keep, int)
        x_seq, y_seq, t_seq = x_seq[keep], y_seq[keep], t_seq[keep]
    return x_seq, y_seq, t_seq

# ===================== CTE + SegmentGrid =====================
def point_to_segment_cte(point, a, b):
    p = np.asarray(point, float); a = np.asarray(a, float); b = np.asarray(b, float)
    ab = b-a; ab2 = float(np.dot(ab,ab))
    if ab2 < 1e-12:
        d = float(np.linalg.norm(p-a))
        return 0.0, d
    t = float(np.clip(np.dot(p-a, ab)/ab2, 0, 1))
    proj = a + t*ab; v = p - proj; d = float(np.linalg.norm(v))
    cross_z = ab[0]*(p[1]-a[1]) - ab[1]*(p[0]-a[0])
    cte = float(np.sign(cross_z) * d)
    return cte, d

class SegmentGrid:
    def __init__(self, poly, cell=3.0):
        self.poly = np.asarray(poly, float)
        self.cell = float(cell)
        self.cells = {}
        if self.poly.shape[0] < 2: return
        for i in range(self.poly.shape[0]-1):
            a = self.poly[i]; b = self.poly[i+1]
            xmin = min(a[0], b[0]); xmax = max(a[0], b[0])
            ymin = min(a[1], b[1]); ymax = max(a[1], b[1])
            ix0 = int(math.floor(xmin / self.cell))-1; ix1 = int(math.floor(xmax / self.cell))+1
            iy0 = int(math.floor(ymin / self.cell))-1; iy1 = int(math.floor(ymax / self.cell))+1
            for ix in range(ix0, ix1+1):
                for iy in range(iy0, iy1+1):
                    self.cells.setdefault((ix,iy), []).append(i)

    def query_cte(self, point, max_cand=300):
        if self.poly.shape[0] < 2: return np.nan
        x, y = point
        ix = int(math.floor(x / self.cell)); iy = int(math.floor(y / self.cell))
        # 扩圈搜索（0..3）
        cand = []
        for r in range(0, 4):
            cand.clear()
            for dx in range(-r, r+1):
                for dy in range(-r, r+1):
                    cand.extend(self.cells.get((ix+dx, iy+dy), []))
            if cand:
                break
        if not cand: return np.nan
        if len(cand) > max_cand:
            cand = cand[:max_cand]
        best_d = 1e18; best_cte = np.nan
        for i in set(cand):
            a = self.poly[i]; b = self.poly[i+1]
            cte, d = point_to_segment_cte([x,y], a, b)
            if d < best_d: best_d, best_cte = d, cte
        return best_cte

def compute_cte_series_with_grid(x, y, ref_poly, grid_cell=GRID_CELL_M):
    if ref_poly.shape[0] < 2 or x is None or y is None or len(x)==0:
        return np.array([])
    grid = SegmentGrid(ref_poly, cell=grid_cell)
    pts = np.column_stack([x, y]).astype(float)
    pts = pts[np.isfinite(pts).all(axis=1)]
    out = np.empty(pts.shape[0], float); out.fill(np.nan)
    for i, p in enumerate(pts):
        out[i] = grid.query_cte(p)
    return out

def medfilt_nan(x, k):
    if k is None or k <= 1: return x
    x = x.copy()
    isn = ~np.isfinite(x)
    if (~isn).any():
        fillv = float(np.nanmedian(x[~isn]))
        xx = x.copy(); xx[isn] = fillv
    else:
        xx = x.copy()
    out = xx.copy()
    r = k//2
    for i in range(len(xx)):
        s = max(0, i-r); e = min(len(xx), i+r+1)
        out[i] = np.nanmedian(xx[s:e])
    out[isn] = np.nan
    return out

# ===================== 桥接/对齐（五层） =====================
def fit_linear_bridge(t_src, ref_median_epoch):
    t_src = np.asarray(t_src, float)
    if is_epoch_seconds(t_src):
        return t_src, 1.0, 0.0, True
    b = float(ref_median_epoch - np.nanmedian(t_src))
    return t_src + b, 1.0, b, False

def micro_scan_shift(base_t, other_t, window_ms, scan_range=2.0, step=0.01):
    if len(other_t) == 0 or len(base_t) == 0: return 0.0, 0.0
    shifts = np.arange(-scan_range, scan_range + 1e-12, step)
    ones = np.ones_like(other_t, float); best_shift = 0.0; best_hit = -1.0; best_p90 = 1e9
    for s in shifts:
        y = nearest_join(base_t, other_t + s, ones, window_ms)
        hit = 1.0 - float(np.mean(np.isnan(y)))
        dt = nearest_dt_residuals(base_t, other_t + s, window_ms)
        p90 = np.nanpercentile(np.abs(dt)*1000.0, 90) if np.isfinite(dt).any() else 1e9
        if hit > best_hit or (abs(hit-best_hit) < 1e-6 and p90 < best_p90):
            best_hit, best_shift, best_p90 = hit, s, p90
    return float(best_shift), float(best_hit)

def nearest_dt_residuals(base_t, t_src, window_ms):
    base = np.asarray(base_t, float); src = np.asarray(t_src, float)
    res = np.full(base.size, np.nan, float)
    if src.size == 0 or base.size == 0: return res
    idxs = np.searchsorted(src, base); max_dt = window_ms/1000.0
    for i,t in enumerate(base):
        cand = []
        if idxs[i] < src.size: cand.append(idxs[i])
        if idxs[i] > 0: cand.append(idxs[i]-1)
        if not cand: continue
        j = min(cand, key=lambda k: abs(src[k]-t))
        dt = src[j]-t
        if abs(dt) <= max_dt: res[i] = dt
    return res

def crop_to_intersection(base_t, ts_list):
    ranges = [(np.nanmin(t), np.nanmax(t)) for t in ts_list if t.size>0 and np.isfinite(t).any()]
    if not ranges: return base_t, (np.nan, np.nan)
    tmin = max(r[0] for r in ranges); tmax = min(r[1] for r in ranges)
    if not np.isfinite(tmin) or not np.isfinite(tmax) or tmax<=tmin:
        return base_t, (np.nan, np.nan)
    m = (base_t>=tmin) & (base_t<=tmax)
    return base_t[m], (tmin, tmax)

def strict_crop_on_all(base_t, sources_times):
    ranges = []
    for t in sources_times:
        t = np.asarray(t, float); t = t[np.isfinite(t)]
        if t.size: ranges.append((t.min(), t.max()))
    if not ranges: return base_t
    tmin = max(lo for lo,_ in ranges); tmax = min(hi for _,hi in ranges)
    if not (np.isfinite(tmin) and np.isfinite(tmax) and tmax>tmin):
        return base_t
    return base_t[(base_t >= tmin) & (base_t <= tmax)]

# ===================== 数据加载 =====================
def load_v2r():
    df = pd.read_csv(FILES['v2r_csv'], comment='#')
    if 'event_type' in df.columns:
        df_recv = df[df['event_type']==RECV_EVENT].copy()
        df_sent = df[df['event_type']==SENT_EVENT].copy()
    else:
        df_recv = pd.DataFrame(columns=df.columns); df_sent = df.copy()
    def pick_epoch_time(df_):
        for c in ['wall_time','ros_time','epoch_s','t_epoch','t']:
            if c in df_.columns:
                return pd.to_numeric(df_[c], errors='coerce').to_numpy(float)
        return np.array([])
    def pick_latency(df_):
        for c in ['serial_latency_ms','e2e_latency_ms','delay_ms','v2r_latency_ms']:
            if c in df_.columns:
                return pd.to_numeric(df_[c], errors='coerce').to_numpy(float)
        return np.array([])
    def dedup(df_):
        if 'sequence_id' in df_.columns and ('wall_time' in df_.columns or 'ros_time' in df_.columns):
            key = 'wall_time' if 'wall_time' in df_.columns else 'ros_time'
            return df_.sort_values(['sequence_id',key]).drop_duplicates('sequence_id', keep='last')
        return df_
    df_recv = dedup(df_recv); df_sent = dedup(df_sent)
    if V2R_EVENT_STRATEGY == "MERGE_PREF_RECEIVED" and not df_recv.empty:
        t = pick_epoch_time(df_recv); lat = pick_latency(df_recv); src = "MERGE(pref=RECEIVED)"
    elif V2R_EVENT_STRATEGY == "RECEIVED_ONLY":
        t = pick_epoch_time(df_recv); lat = pick_latency(df_recv); src = "RECEIVED_ONLY"
    elif V2R_EVENT_STRATEGY == "SENT_ONLY":
        t = pick_epoch_time(df_sent); lat = pick_latency(df_sent); src = "SENT_ONLY"
    else:
        t = pick_epoch_time(df_sent); lat = pick_latency(df_sent); src = "MERGE(fallback=SENT)"
    m = np.isfinite(t) & np.isfinite(lat); t, lat = t[m], lat[m]
    idx = np.argsort(t); t, lat = t[idx], lat[idx]
    log(f"[v2r] source={src}, N={t.size}, range=[{t.min() if t.size else np.nan:.3f},{t.max() if t.size else np.nan:.3f}]")
    return t, lat

def load_pose():
    df = pd.read_csv(FILES['pose_csv'])
    t = pd.to_numeric(df.get('ros_time_epoch_s', df.get('ros_time')), errors='coerce').to_numpy(float)
    x = pd.to_numeric(df.get('x'), errors='coerce').to_numpy(float)
    y = pd.to_numeric(df.get('y'), errors='coerce').to_numpy(float)
    return df, t, x, y

def load_planner(epoch_hint):
    df = pd.read_csv(FILES['planner_csv'])
    t_ros = pd.to_numeric(df.get('ros_time'), errors='coerce').to_numpy(float)
    t_epoch, a, b, was_epoch = fit_linear_bridge(t_ros, epoch_hint)
    lat = pd.to_numeric(df.get('planner_delay_ms', df.get('delta_planner_ms')), errors='coerce').to_numpy(float)
    m = np.isfinite(t_epoch) & np.isfinite(lat)
    t_epoch, lat = t_epoch[m], lat[m]
    idx = np.argsort(t_epoch); t_epoch, lat = t_epoch[idx], lat[idx]
    log(f"[planner] bridge: was_epoch={was_epoch}, a=1.0, b={(0.0 if was_epoch else b):.6f}, N={t_epoch.size}")
    return t_epoch, lat

def load_r2v(epoch_hint):
    df = pd.read_csv(FILES['r2v_csv'])
    t_raw = pd.to_numeric(df.get('ros_time_fixed', df.get('ros_time')), errors='coerce').to_numpy(float)
    t_epoch, a, b, was_epoch = fit_linear_bridge(t_raw, epoch_hint)
    r2v_total = pd.to_numeric(df.get('delta_r2v_ms', df.get('R2V_Total_ms')), errors='coerce').to_numpy(float)
    adv = pd.to_numeric(df.get('delta_adv_ms'), errors='coerce').to_numpy(float) if 'delta_adv_ms' in df.columns else np.full_like(r2v_total, np.nan)
    ing = pd.to_numeric(df.get('delta_ingest_ms'), errors='coerce').to_numpy(float) if 'delta_ingest_ms' in df.columns else np.full_like(r2v_total, np.nan)
    sen = pd.to_numeric(df.get('delta_sense_ms'), errors='coerce').to_numpy(float) if 'delta_sense_ms' in df.columns else np.full_like(r2v_total, np.nan)
    m = np.isfinite(t_epoch) & np.isfinite(r2v_total)
    t_epoch, r2v_total, adv, ing, sen = t_epoch[m], r2v_total[m], adv[m], ing[m], sen[m]
    idx = np.argsort(t_epoch); t_epoch, r2v_total, adv, ing, sen = t_epoch[idx], r2v_total[idx], adv[idx], ing[idx], sen[idx]
    log(f"[r2v] bridge: was_epoch={was_epoch}, a=1.0, b={(0.0 if was_epoch else b):.6f}, N={t_epoch.size}")
    return t_epoch, r2v_total, adv, ing, sen

def load_tracking(epoch_hint):
    df = pd.read_csv(FILES['tracking_csv'])
    if 'timestamp_monotonic_ns' in df.columns:
        t_mono = pd.to_numeric(df['timestamp_monotonic_ns'], errors='coerce').to_numpy(float)*1e-9
        t_epoch, a, b, was_epoch = fit_linear_bridge(t_mono, epoch_hint)
        used_col = 'timestamp_monotonic_ns'
    else:
        t_ros = pd.to_numeric(df.get('ros_time'), errors='coerce').to_numpy(float)
        t_epoch, a, b, was_epoch = fit_linear_bridge(t_ros, epoch_hint)
        used_col = 'ros_time'
    xcol = next((c for c in ['vehicle_x','x','pos_x'] if c in df.columns), None)
    ycol = next((c for c in ['vehicle_y','y','pos_y'] if c in df.columns), None)
    x = pd.to_numeric(df.get(xcol), errors='coerce').to_numpy(float) if xcol else np.array([])
    y = pd.to_numeric(df.get(ycol), errors='coerce').to_numpy(float) if ycol else np.array([])
    log(f"[tracking] time_col={used_col}, was_epoch={was_epoch}, b={(0.0 if was_epoch else b):.6f}, N={t_epoch.size}")
    return df, t_epoch, x, y

def load_path_and_traj(epoch_hint):
    dfp = pd.read_csv(FILES['path_csv'])
    path_t_raw = pd.to_numeric(dfp.get('ros_time_epoch_s', dfp.get('ros_time')), errors='coerce').to_numpy(float)
    if not is_epoch_seconds(path_t_raw):
        path_t = path_t_raw + (epoch_hint - np.nanmedian(path_t_raw)); was_epoch=False; b=(epoch_hint - np.nanmedian(path_t_raw))
    else:
        path_t = path_t_raw; was_epoch=True; b=0.0
    path_x = pd.to_numeric(dfp.get('x'), errors='coerce').to_numpy(float)
    path_y = pd.to_numeric(dfp.get('y'), errors='coerce').to_numpy(float)
    log(f"[path] bridge: was_epoch={was_epoch}, b={b:.6f}, N={path_t.size}")
    dft = pd.read_csv(FILES['trajectory_csv'])
    traj_t_raw = pd.to_numeric(dft.get('ros_time_epoch_s', dft.get('ros_time')), errors='coerce').to_numpy(float)
    if not is_epoch_seconds(traj_t_raw):
        traj_t = traj_t_raw + (epoch_hint - np.nanmedian(traj_t_raw)); was_epoch2=False; b2=(epoch_hint - np.nanmedian(traj_t_raw))
    else:
        traj_t = traj_t_raw; was_epoch2=True; b2=0.0
    traj_x = pd.to_numeric(dft.get('x'), errors='coerce').to_numpy(float)
    traj_y = pd.to_numeric(dft.get('y'), errors='coerce').to_numpy(float)
    log(f"[traj] bridge: was_epoch={was_epoch2}, b={b2:.6f}, N={traj_t.size}")
    return (dfp, path_t, path_x, path_y), (dft, traj_t, traj_x, traj_y)

# ===================== SVD/时间粗对齐（诊断） =====================
def procrustes_2d(A, B):
    A = np.asarray(A, float); B = np.asarray(B, float)
    muA = A.mean(axis=0); muB = B.mean(axis=0)
    Ac = A-muA; Bc = B-muB
    H = Ac.T @ Bc
    U,S,Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[1,:] *= -1
        R = Vt.T @ U.T
    t = muB - R @ muA
    return R, t

def coarse_time_offset_by_space(pose_t, pose_xy, other_t, other_xy, max_range_s=10.0, step_s=0.02, min_pts=200):
    if pose_xy.shape[0] < min_pts or other_xy.shape[0] < min_pts: return 0.0, np.nan, []
    nA = min(2000, pose_xy.shape[0]); nB = min(2000, other_xy.shape[0])
    A = pose_xy[np.linspace(0, pose_xy.shape[0]-1, nA).astype(int)]
    B = other_xy[np.linspace(0, other_xy.shape[0]-1, nB).astype(int)]
    R,t = procrustes_2d(B, A)
    B_al = (B @ R.T) + t
    A_idx = np.linspace(0, pose_t.size-1, nA).astype(int)
    B_idx = np.linspace(0, other_t.size-1, nB).astype(int)
    A_t = pose_t[A_idx]; A_pts = A
    B_t = other_t[B_idx]; B_pts = B_al
    taus = np.arange(-max_range_s, max_range_s + 1e-12, step_s)
    errs = []
    for tau in taus:
        j = np.searchsorted(A_t, B_t + tau)
        j0 = np.clip(j-1, 0, A_t.size-1); j1 = np.clip(j, 0, A_t.size-1)
        jpick = np.where(np.abs(A_t[j0]-(B_t+tau)) <= np.abs(A_t[j1]-(B_t+tau)), j0, j1)
        de = np.hypot(*(A_pts[jpick].T - B_pts.T))
        errs.append(np.nanmedian(de))
    errs = np.array(errs)
    k = int(np.nanargmin(errs))
    return float(taus[k]), float(errs[k]), list(zip(taus.tolist(), errs.tolist()))

# ===================== 主流程 =====================
def main():
    # 锚点
    t_v2r, lat_v2r = load_v2r()
    if t_v2r.size == 0: raise RuntimeError("V2R 为空，无法建立 epoch 锚点")
    epoch_hint = float(np.nanmedian(t_v2r))
    log(f"[anchor] epoch_hint={epoch_hint:.6f}")

    df_pose, t_pose, pose_x, pose_y = load_pose()
    t_pln, lat_pln = load_planner(epoch_hint)
    t_r2v, r2v_total, r2v_adv, r2v_ing, r2v_sen = load_r2v(epoch_hint)
    df_trk, t_trk, trk_x, trk_y = load_tracking(epoch_hint)
    (df_path, t_path, path_x, path_y), (df_traj, t_traj, traj_x, traj_y) = load_path_and_traj(epoch_hint)

    # Pose级去重/降采样
    path_x_pose, path_y_pose, t_path_pose = downsample_to_pose_times(t_pose, t_path, path_x, path_y)
    log(f"[pose-level] path -> {len(path_x_pose)} pts (from {np.isfinite(path_x).sum()})")
    traj_x_pose, traj_y_pose, t_traj_pose = downsample_to_pose_times(t_pose, t_traj, traj_x, traj_y)
    log(f"[pose-level] traj -> {len(traj_x_pose)} pts (from {np.isfinite(traj_x).sum()})")

    # Clean（轻量）参考 polyline
    raw_path_xy = np.column_stack([path_x_pose, path_y_pose])
    raw_path_xy = raw_path_xy[np.isfinite(raw_path_xy).all(axis=1)]
    clean_path_xy, clean_stats = clean_path_after_pose_level(raw_path_xy, rdp_eps=RDP_EPSILON_M, step=RESAMPLE_STEP_M, max_points=MAX_REF_POINTS)
    log(f"[clean] path(pose-level): {len(raw_path_xy)} -> {len(clean_path_xy)} pts, stats= { {k:clean_stats[k] for k in ['after_outlier_removal','after_dedup','after_rdp','after_resample','rdp_epsilon','resample_step'] if k in clean_stats} }")

    # SVD 粗对齐（诊断）
    pose_xy = np.column_stack([pose_x, pose_y]); pose_xy = pose_xy[np.isfinite(pose_xy).all(axis=1)]
    if ENABLE_SVD_COARSE and pose_xy.shape[0] >= SVD_MIN_POINTS and clean_path_xy.shape[0] >= SVD_MIN_POINTS:
        tau_p, err_p, curve_p = coarse_time_offset_by_space(t_pose, pose_xy, t_path_pose, clean_path_xy,
                                                            max_range_s=SVD_SEARCH_RANGE_S, step_s=SVD_SEARCH_STEP_S, min_pts=SVD_MIN_POINTS)
        log(f"[svd] path-like vs pose tau={tau_p:+.3f}s, med_err={err_p:.3f}m")

    # 微调（相对 pose）
    def micro(t_src, name, range_s=MICRO_RANGE_S):
        if not MICRO_SCAN or t_src.size==0: return 0.0, 0.0
        s, h = micro_scan_shift(t_pose, t_src, WINDOW_MS, range_s, MICRO_STEP_S)
        log(f"[micro] {name}: shift={s:+.3f}s, hit={h:.2%}")
        return s, h
    s_r2v,_ = micro(t_r2v, "R2V")
    s_pln,_ = micro(t_pln, "PLN")
    s_v2r,_ = micro(t_v2r, "V2R")
    s_trk,_ = micro(t_trk, "TRK")
    s_path,_ = micro(t_path_pose, "PATH", range_s=min(0.5, MICRO_RANGE_S)) if t_path_pose.size>0 else (0.0,0.0)
    s_traj,_ = micro(t_traj_pose, "TRAJ", range_s=min(0.5, MICRO_RANGE_S)) if t_traj_pose.size>0 else (0.0,0.0)

    t_r2v += s_r2v; t_pln += s_pln; t_v2r += s_v2r; t_trk += s_trk; t_path_pose += s_path; t_traj_pose += s_traj

    # 交集裁剪 + 基准节律（先对延迟三流+pose做交集）
    streams_for_intersection = [t_pose, t_r2v, t_pln, t_v2r]
    base_t = t_pose.copy()
    base_t, (tmin, tmax) = crop_to_intersection(base_t, streams_for_intersection)
    log(f"[crop] intersection: [{tmin:.3f},{tmax:.3f}] span={tmax-tmin:.3f}s, baseN={base_t.size}")
    if BASE_GRID_MODE == "AUTO":
        base_t_grid = grid_time_auto(base_t, [t_r2v, t_pln, t_v2r])
        base_t = base_t_grid[(base_t_grid>=tmin) & (base_t_grid<=tmax)]
        log(f"[base] AUTO grid -> N={base_t.size}")
    elif BASE_GRID_MODE == "FIXED":
        step = BASE_FIXED_GRID_MS/1000.0; t0=tmin; base_t = t0 + np.arange(int((tmax-t0)/step)+1)*step
        log(f"[base] FIXED grid={BASE_FIXED_GRID_MS}ms -> N={base_t.size}")
    else:
        log("[base] NONE grid")

    # moving 掩码
    moving_mask = compute_moving_mask(df_pose, V_THRESH, DISP_THRESH)
    moving_on_base = nearest_join(base_t, t_pose, moving_mask.astype(float), window_ms=1000.0) > 0.5
    log(f"[moving] fraction={moving_on_base.mean():.2%}")

    # 对齐各流（到 base_t）
    def align(t_src, y_src):
        y = nearest_join(base_t, t_src, y_src, WINDOW_MS)
        hit = float(np.isfinite(y).mean())
        dt = nearest_dt_residuals(base_t, t_src, WINDOW_MS)
        return y, hit, dt
    y_r2v, hit_r2v, dt_r2v = align(t_r2v, r2v_total)
    y_adv, _, _ = align(t_r2v, r2v_adv)
    y_ing, _, _ = align(t_r2v, r2v_ing)
    y_sen, _, _ = align(t_r2v, r2v_sen)
    y_pln, hit_pln, dt_pln = align(t_pln, lat_pln)
    y_v2r, hit_v2r, dt_v2r = align(t_v2r, lat_v2r)

    # latency 合成与 moving
    latency_r2v = y_r2v
    latency_pln = y_pln
    latency_v2r = y_v2r
    latency = latency_r2v + latency_pln + latency_v2r

    if USE_MOVING_MASK:
        latency_r2v_m = np.where(moving_on_base, latency_r2v, np.nan)
        latency_pln_m = np.where(moving_on_base, latency_pln, np.nan)
        latency_v2r_m = np.where(moving_on_base, latency_v2r, np.nan)
        latency_m = latency_r2v_m + latency_pln_m + latency_v2r_m
        adv_m = np.where(moving_on_base, y_adv, np.nan)
        ing_m = np.where(moving_on_base, y_ing, np.nan)
        sen_m = np.where(moving_on_base, y_sen, np.nan)
    else:
        latency_r2v_m, latency_pln_m, latency_v2r_m, latency_m = latency_r2v, latency_pln, latency_v2r, latency
        adv_m, ing_m, sen_m = y_adv, y_ing, y_sen

    log(f"[align] hit: R2V={hit_r2v:.2%}, PLN={hit_pln:.2%}, V2R={hit_v2r:.2%}")

    # CTE 计算（窗口裁剪 + 抽样 + 上限）
    log("[cte] start tracking")
    cte_trk_series  = compute_cte_series_with_grid(trk_x,  trk_y,  clean_path_xy, grid_cell=GRID_CELL_M)
    log("[cte] done tracking")

    log("[cte] start pose")
    m_pose_win = (t_pose >= (tmin-0.5)) & (t_pose <= (tmax+0.5))
    pose_idx = np.where(m_pose_win)[0]
    cte_pose_series = compute_cte_series_with_grid(pose_x[pose_idx], pose_y[pose_idx], clean_path_xy, grid_cell=GRID_CELL_M)
    log(f"[cte] done pose (computed on {len(pose_idx)})")

    log("[cte] start traj")
    m_traj_win = (t_traj_pose >= (tmin-0.5)) & (t_traj_pose <= (tmax+0.5))
    traj_idx = np.where(m_traj_win)[0]
    if USE_MOVING_ONLY_FOR_TRAJ:
        moving_on_traj = nearest_join(t_traj_pose[traj_idx], t_pose, moving_mask.astype(float), window_ms=1000.0) > 0.5
        traj_idx = traj_idx[moving_on_traj]
    traj_idx = traj_idx[::max(1, TRAJ_SAMPLE_STRIDE)]
    if len(traj_idx) > TRAJ_MAX_POINTS:
        factor = len(traj_idx)//TRAJ_MAX_POINTS
        traj_idx = traj_idx[::max(2, factor)]
    cte_traj_series = compute_cte_series_with_grid(traj_x_pose[traj_idx], traj_y_pose[traj_idx], clean_path_xy, grid_cell=GRID_CELL_M)
    log(f"[cte] done traj (computed on {len(traj_idx)})")

    # 构造“严格公共时间轴”再最终 join（把 CTE 源时间也纳入）
    final_t = strict_crop_on_all(base_t, [t_pose, t_r2v, t_pln, t_v2r, t_trk, t_pose[pose_idx] if len(pose_idx) else np.array([]), t_traj_pose[traj_idx] if len(traj_idx) else np.array([])])
    if final_t.size != base_t.size:
        log(f"[crop] strict final axis: {base_t.size} -> {final_t.size}")
    base_t = final_t

    # 最终 CTE 对齐（更严格窗口）
    cte_trk_on_base  = nearest_join(base_t, t_trk,                cte_trk_series,      window_ms=min(WINDOW_MS_CTE, WINDOW_MS))
    cte_pose_on_base = nearest_join(base_t, t_pose[pose_idx],     cte_pose_series,     window_ms=min(WINDOW_MS_CTE, WINDOW_MS)) if len(pose_idx) else np.full(base_t.size, np.nan)
    cte_traj_on_base = nearest_join(base_t, t_traj_pose[traj_idx], cte_traj_series,    window_ms=min(WINDOW_MS_CTE, WINDOW_MS)) if len(traj_idx) else np.full(base_t.size, np.nan)

    # 同步把 latency 也裁剪到 final_t（它们之前已在 base_t 上，这里只在 base_t 改变时重映射）
    latency_r2v = nearest_join(base_t, base_t, latency_r2v, window_ms=1e6)
    latency_pln = nearest_join(base_t, base_t, latency_pln, window_ms=1e6)
    latency_v2r = nearest_join(base_t, base_t, latency_v2r, window_ms=1e6)
    latency     = latency_r2v + latency_pln + latency_v2r

    latency_r2v_m = nearest_join(base_t, base_t, latency_r2v_m, window_ms=1e6)
    latency_pln_m = nearest_join(base_t, base_t, latency_pln_m, window_ms=1e6)
    latency_v2r_m = nearest_join(base_t, base_t, latency_v2r_m, window_ms=1e6)
    latency_m     = latency_r2v_m + latency_pln_m + latency_v2r_m

    y_adv = nearest_join(base_t, base_t, y_adv, window_ms=1e6)
    y_ing = nearest_join(base_t, base_t, y_ing, window_ms=1e6)
    y_sen = nearest_join(base_t, base_t, y_sen, window_ms=1e6)
    adv_m = nearest_join(base_t, base_t, (adv_m if 'adv_m' in locals() else y_adv), window_ms=1e6)
    ing_m = nearest_join(base_t, base_t, (ing_m if 'ing_m' in locals() else y_ing), window_ms=1e6)
    sen_m = nearest_join(base_t, base_t, (sen_m if 'sen_m' in locals() else y_sen), window_ms=1e6)

    # 可选：CTE 去毛刺
    if CTE_MEDFILT_WIN and CTE_MEDFILT_WIN >= 3:
        cte_trk_on_base  = medfilt_nan(cte_trk_on_base,  CTE_MEDFILT_WIN)
        cte_pose_on_base = medfilt_nan(cte_pose_on_base, CTE_MEDFILT_WIN)
        cte_traj_on_base = medfilt_nan(cte_traj_on_base, CTE_MEDFILT_WIN)

    hit_cte_trk  = float(np.isfinite(cte_trk_on_base).mean())
    hit_cte_pose = float(np.isfinite(cte_pose_on_base).mean())
    hit_cte_traj = float(np.isfinite(cte_traj_on_base).mean())
    log(f"[cte] hit (strict axis): tracking={hit_cte_trk:.2%}, pose_path={hit_cte_pose:.2%}, traj_path={hit_cte_traj:.2%}")

    # 保存 CSV（严格公共轴）
    out_csv = os.path.join(OUT_DIR, "aligned_components_detailed.csv")
    pd.DataFrame({
        'epoch_s': base_t,
        'latency_R2V_ms': latency_r2v,
        'latency_PLN_ms': latency_pln,
        'latency_V2R_ms': latency_v2r,
        'latency_ms': latency,
        'latency_R2V_moving_ms': latency_r2v_m,
        'latency_PLN_moving_ms': latency_pln_m,
        'latency_V2R_moving_ms': latency_v2r_m,
        'latency_moving_ms': latency_m,
        'adv_ms': y_adv,
        'ingest_ms': y_ing,
        'sense_ms': y_sen,
        'adv_moving_ms': adv_m,
        'ingest_moving_ms': ing_m,
        'sense_moving_ms': sen_m,
        'CTE_tracking_m': cte_trk_on_base,
        'CTE_pose_path_m': cte_pose_on_base,
        'CTE_traj_path_m': cte_traj_on_base
    }).to_csv(out_csv, index=False)
    log(f"[SAVE] {out_csv}")

    # 覆盖时间线
    def coverage_timeline():
        rows=[]; add=lambda name,t: rows.append((name,float(t.min()),float(t.max()))) if (t.size and np.isfinite(t).any()) else None
        add('BASE(final)', base_t); add('POSE', t_pose); add('R2V', t_r2v); add('PLN', t_pln); add('V2R', t_v2r); add('PATH_pose', t_path_pose); add('TRAJ_pose', t_traj_pose)
        labels=[r[0] for r in rows]; starts=[r[1] for r in rows]; ends=[r[2] for r in rows]
        t0=min(starts); fig,ax=plt.subplots(figsize=(10,0.6+0.4*len(labels)))
        for i,(s,e,lbl) in enumerate(zip(starts, ends, labels)):
            ax.hlines(i, s-t0, e-t0, colors='k', lw=6); ax.text(e-t0, i+0.12, lbl, fontsize=9)
        ax.set_xlabel('time since earliest (s)'); ax.set_yticks([]); ax.set_title('Coverage timeline (strict axis included)')
        fig.tight_layout(); fig.savefig(os.path.join(OUT_DIR,"coverage_timeline.png"), dpi=260); plt.close(fig)
    coverage_timeline()

    # 残差 KDE（可选）
    plt.figure(figsize=(10,3.6))
    for dt,lbl,col in [(nearest_dt_residuals(base_t, t_r2v, WINDOW_MS),'R2V',COLORS['R2V_total']),
                       (nearest_dt_residuals(base_t, t_pln, WINDOW_MS),'PLN',COLORS['PLN']),
                       (nearest_dt_residuals(base_t, t_v2r, WINDOW_MS),'V2R',COLORS['V2R'])]:
        arr = dt[np.isfinite(dt)]*1000.0
        if arr.size>0: sns.kdeplot(arr, label=lbl, fill=True, alpha=0.18, color=col)
    plt.axvline(0, color='#444', lw=0.8); plt.xlabel('match residual dt (ms) [src - base]'); plt.ylabel('density')
    plt.title('Nearest-match time residuals'); plt.legend(); plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR,"dt_residuals.png"), dpi=280); plt.close()

    # R2V 内部链（total/moving）
    def plot_r2v_internal(fname, title, r2v, adv, ing, sen):
        fig,ax=plt.subplots(figsize=(12,4)); t0=base_t.min()
        plot_segments(ax, base_t, adv, '#4c78a8', 'adv', t0)
        plot_segments(ax, base_t, ing, '#72b7b2', 'ingest', t0)
        plot_segments(ax, base_t, sen, '#a1c9f4', 'sense', t0)
        plot_segments(ax, base_t, r2v, COLORS['R2V_total'], 'r2v_total', t0)
        resid = r2v - (adv+ing+sen); plot_segments(ax, base_t, resid, COLORS['RESID'], 'residual', t0)
        ax.set_xlabel('time since start (s)'); ax.set_ylabel('latency (ms)'); ax.set_title(title); ax.legend(ncol=5, fontsize=9)
        fig.tight_layout(); fig.savefig(os.path.join(OUT_DIR,fname), dpi=280); plt.close(fig)

    plot_r2v_internal("r2v_internal_total.png","R2V internal chain (all)", latency_r2v, y_adv, y_ing, y_sen)
    plot_r2v_internal("r2v_internal_moving.png","R2V internal chain (moving)", latency_r2v_m, adv_m, ing_m, sen_m)

    # Latency 链（total/moving）
    def plot_latency_chain(fname, title, r2v_, pln_, v2r_, lat_):
        fig,ax=plt.subplots(figsize=(12,4)); t0=base_t.min()
        plot_segments(ax, base_t, r2v_, COLORS['R2V_total'], 'R2V', t0)
        plot_segments(ax, base_t, pln_, COLORS['PLN'], 'PLN', t0)
        plot_segments(ax, base_t, v2r_, COLORS['V2R'], 'V2R', t0)
        plot_segments(ax, base_t, lat_, COLORS['LAT'], 'latency', t0)
        resid = lat_ - (r2v_+pln_+v2r_); plot_segments(ax, base_t, resid, COLORS['RESID'], 'residual', t0)
        ax.set_xlabel('time since start (s)'); ax.set_ylabel('latency (ms)'); ax.set_title(title); ax.legend(ncol=5, fontsize=9)
        fig.tight_layout(); fig.savefig(os.path.join(OUT_DIR,fname), dpi=280); plt.close(fig)

    plot_latency_chain("latency_chain_total.png","Latency chain (all)", latency_r2v, latency_pln, latency_v2r, latency)
    plot_latency_chain("latency_chain_moving.png","Latency chain (moving)", latency_r2v_m, latency_pln_m, latency_v2r_m, latency_m)

    # Components vs latency（散点+趋势带）
    both = np.isfinite(latency) & (np.isfinite(latency_r2v) | np.isfinite(latency_pln) | np.isfinite(latency_v2r))
    if np.any(both):
        T = latency[both]
        R = latency_r2v[both]; P = latency_pln[both]; V = latency_v2r[both]
        fig,ax=plt.subplots(figsize=(7.2,5.4))
        ax.scatter(T,R,s=8,alpha=0.25,label='R2V',color=COLORS['R2V_total'])
        ax.scatter(T,P,s=8,alpha=0.25,label='PLN',color=COLORS['PLN'])
        ax.scatter(T,V,s=8,alpha=0.25,label='V2R',color=COLORS['V2R'])

        def band(x,y,bins=30):
            x=np.asarray(x,float); y=np.asarray(y,float)
            m = np.isfinite(x) & np.isfinite(y)
            x,y = x[m], y[m]
            if x.size<5: return np.array([]),np.array([]),np.array([]),np.array([])
            q=np.linspace(np.nanpercentile(x,5),np.nanpercentile(x,95),bins+1)
            xc=0.5*(q[:-1]+q[1:]); ym=[];lo=[];hi=[]
            for i in range(bins):
                m=(x>=q[i])&(x<q[i+1])
                if np.any(m):
                    ym.append(np.nanmedian(y[m])); lo.append(np.nanpercentile(y[m],25)); hi.append(np.nanpercentile(y[m],75))
                else:
                    ym.append(np.nan); lo.append(np.nan); hi.append(np.nan)
            return xc,np.array(ym),np.array(lo),np.array(hi)

        for y,c,l in [(R,COLORS['R2V_total'],'R2V'),(P,COLORS['PLN'],'PLN'),(V,COLORS['V2R'],'V2R')]:
            xc,ym,lo,hi=band(T,y)
            if xc.size:
                ax.plot(xc,ym,color=c,lw=2.0,label=f'{l}~trend')
                ax.fill_between(xc,lo,hi,color=c,alpha=0.15)

        def corr_safe(a,b):
            a=np.asarray(a,float); b=np.asarray(b,float)
            m=np.isfinite(a)&np.isfinite(b)
            if m.sum()<3: return np.nan, np.nan
            return pearsonr(a[m],b[m])[0], spearmanr(a[m],b[m])[0]

        prR,srR = corr_safe(T,R); prP,srP = corr_safe(T,P); prV,srV = corr_safe(T,V)
        sub = f"corr(Pearson): R2V={prR:.2f}, PLN={prP:.2f}, V2R={prV:.2f}"
        ax.set_xlabel('latency (ms)'); ax.set_ylabel('component (ms)'); ax.set_title('Components vs latency\n'+sub)
        ax.legend(ncol=2, fontsize=9); fig.tight_layout(); plt.savefig(os.path.join(OUT_DIR,"components_vs_latency.png"), dpi=280); plt.close(fig)

    # 三类 CTE 叠加
    def overlay_cte(cte_arr, name, filename):
        both_hit = np.isfinite(cte_arr) & np.isfinite(latency_m)
        rate = float(both_hit.mean())
        figpath = os.path.join(OUT_DIR,filename)
        if rate < HIT_THRESH_FOR_OVERLAY:
            fig,ax=plt.subplots(figsize=(10,2.6))
            ax.text(0.5,0.5,f"{name} vs latency hit={rate*100:.1f}% < {HIT_THRESH_FOR_OVERLAY*100:.0f}%\n(no plot)",ha='center',va='center')
            ax.axis('off'); fig.tight_layout(); fig.savefig(figpath, dpi=220); plt.close(fig); return
        fig,ax1=plt.subplots(figsize=(12,4)); t0=base_t.min()
        plot_segments(ax1, base_t, latency_m, COLORS['LAT'], 'latency', t0)
        ax1.set_xlabel('time since start (s)'); ax1.set_ylabel('latency (ms)', color=COLORS['LAT']); ax1.tick_params(axis='y', labelcolor=COLORS['LAT'])
        ax2=ax1.twinx(); plot_segments(ax2, base_t, cte_arr, COLORS['CTE'], 'CTE', t0)
        ax2.set_ylabel('CTE (m)', color=COLORS['CTE']); ax2.tick_params(axis='y', labelcolor=COLORS['CTE'])
        lines,labels=ax1.get_legend_handles_labels(); lines2,labels2=ax2.get_legend_handles_labels()
        ax1.legend(lines+lines2, labels+labels2, ncol=2, loc='upper right', fontsize=9)
        ax1.set_title(f"{name} vs latency (hit={rate*100:.1f}%)")
        fig.tight_layout(); fig.savefig(figpath, dpi=280); plt.close(fig)

    overlay_cte(cte_trk_on_base,  "CTE_tracking",   "cte_overlay_tracking.png")
    overlay_cte(cte_pose_on_base, "CTE_pose_path",  "cte_overlay_pose_path.png")
    overlay_cte(cte_traj_on_base, "CTE_traj_path",  "cte_overlay_traj_path.png")

    # 报告
    report = {
        'anchor_epoch_from_v2r_median': float(epoch_hint),
        'pose_level_params': {'win_s': POSE_ALIGN_WIN_S, 'min_dist_m': POSE_ALIGN_MIN_DIST},
        'clean_path_stats': clean_stats,
        'micro_scan': {'range_s': MICRO_RANGE_S, 'step_s': MICRO_STEP_S,
                       'shifts': {'R2V': float(s_r2v), 'PLN': float(s_pln), 'V2R': float(s_v2r), 'TRK': float(s_trk),
                                  'PATH': float(s_path), 'TRAJ': float(s_traj)}},
        'hits': {'R2V': float(hit_r2v), 'PLN': float(hit_pln), 'V2R': float(hit_v2r),
                 'CTE_tracking': float(hit_cte_trk), 'CTE_pose_path': float(hit_cte_pose), 'CTE_traj_path': float(hit_cte_traj)},
        'dt_residuals_ms': {
            'R2V': qstats(nearest_dt_residuals(base_t, t_r2v, WINDOW_MS)*1000.0),
            'PLN': qstats(nearest_dt_residuals(base_t, t_pln, WINDOW_MS)*1000.0),
            'V2R': qstats(nearest_dt_residuals(base_t, t_v2r, WINDOW_MS)*1000.0)
        },
        'window_ms': WINDOW_MS,
        'window_ms_cte': WINDOW_MS_CTE,
        'base_grid_mode': BASE_GRID_MODE,
        'grid_cell_m': GRID_CELL_M,
        'traj_cte_limiter': {'stride': TRAJ_SAMPLE_STRIDE, 'max_points': TRAJ_MAX_POINTS, 'moving_only': USE_MOVING_ONLY_FOR_TRAJ},
        'cte_medfilt_win': CTE_MEDFILT_WIN
    }
    with open(os.path.join(OUT_DIR,"alignment_report.json"), "w") as f:
        json.dump(report, f, indent=2)
    log(f"[SAVE] alignment_report.json")
    log(f"[DONE] outputs in {OUT_DIR}")

# moving 掩码
def compute_moving_mask(df_pose, v_thresh=0.08, disp_thresh=0.015):
    if {'vx_mps','vy_mps'}.issubset(df_pose.columns):
        vx = pd.to_numeric(df_pose['vx_mps'], errors='coerce').to_numpy(float)
        vy = pd.to_numeric(df_pose['vy_mps'], errors='coerce').to_numpy(float)
        v = np.hypot(vx, vy); return (v >= v_thresh)
    elif {'x','y'}.issubset(df_pose.columns):
        x = pd.to_numeric(df_pose['x'], errors='coerce').to_numpy(float)
        y = pd.to_numeric(df_pose['y'], errors='coerce').to_numpy(float)
        disp = np.hypot(np.diff(x), np.diff(y)); disp = np.r_[disp[:1], disp]
        return (disp >= disp_thresh)
    else:
        return np.ones(df_pose.shape[0], dtype=bool)

if __name__ == "__main__":
    main()