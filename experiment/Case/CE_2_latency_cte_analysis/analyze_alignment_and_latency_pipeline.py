#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Alignment + Latency + CTE with Cleaned Path/Trajectory/Pose
- 五层对齐（ROS epoch 统一、共同参数桥接、SVD/时间粗对齐参考、微调扫描、交集裁剪+基准节律）
- 使用你给的 clean path 方法：IQR 去异常、去重、可选平滑
- 进一步加入 RDP 简化 + 弧长均匀再采样，控制 path 点数在 1k~5k，避免 CTE O(N×M) 卡死
- SegmentGrid 候选段索引加速 CTE 计算
- 输出：两条链路沿时间轴图、三类 CTE 与 TOTAL 叠加图、components vs TOTAL 趋势、覆盖/残差/SVD 诊断图、alignment_report.json
"""

import os, json, math, time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.signal import savgol_filter
from scipy.stats import pearsonr, spearmanr

sns.set_theme(style="whitegrid", font_scale=1.0)

# ===================== 配置 =====================
BASE_DIR = "./data/20250820_193054"
OUT_ROOT = "./results/diag_20250820_193054_unified_epoch"
OUT_DIR = os.path.join(OUT_ROOT, "five_layer_with_cleanpath")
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

# 五层策略
FIT_LINEAR_A = False
MICRO_SCAN = True
MICRO_RANGE_S = 2.0
MICRO_STEP_S  = 0.01

# SVD/时间粗对齐参考
ENABLE_SVD_COARSE = True
SVD_SEARCH_RANGE_S = 10.0
SVD_SEARCH_STEP_S  = 0.02
SVD_MIN_POINTS = 200

# 最近邻与基准节律
WINDOW_MS = 300.0
HIT_THRESH_FOR_OVERLAY = 0.60
BASE_GRID_MODE = "AUTO"     # AUTO | FIXED | NONE
BASE_FIXED_GRID_MS = 25

# moving 掩码
USE_MOVING_MASK = True
V_THRESH = 0.08
DISP_THRESH = 0.015

# V2R 事件
V2R_EVENT_STRATEGY = "MERGE_PREF_RECEIVED"
SENT_EVENT = "CMD_SENT_BY_NRF"
RECV_EVENT = "CMD_RECEIVED"

# Clean path 相关参数（来自你代码的思路 + 额外简化）
CLEAN_REMOVE_OUTLIERS = True
CLEAN_REMOVE_DUPS = True
CLEAN_SMOOTH = False
DUP_THRESH_M = 0.1
RDP_EPSILON_M = 0.08       # RDP 简化容差
RESAMPLE_STEP_M = 0.25     # 弧长再采样步长
MAX_REF_POINTS = 6000      # 参考 polyline 目标上限

# CTE 加速索引
GRID_CELL_M = 2.0          # 段索引栅格大小（米）

# 绘图
GAP_THRESH_S = 1.0
COLORS = {
    'R2V_total':'#1f77b4','R2V_adv':'#4c78a8','R2V_ing':'#72b7b2','R2V_sen':'#a1c9f4',
    'PLN':'#ff7f0e','V2R':'#2ca02c','TOTAL':'#9467bd','RESID':'#8c564b',
    'CTE':'#e15759'
}

def log(msg): print(msg, flush=True)

# ===================== 通用工具 =====================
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

# ===================== Clean Path（来自你代码 + 扩展） =====================
def remove_duplicates(points, threshold=DUP_THRESH_M):
    if len(points) < 2: return np.asarray(points, float)
    pts = np.asarray(points, float)
    keep = [pts[0]]
    for i in range(1, len(pts)):
        if np.linalg.norm(pts[i] - keep[-1]) > threshold:
            keep.append(pts[i])
    return np.array(keep, float)

def remove_outliers_iqr(points, iqr_factor=1.5):
    pts = np.asarray(points, float)
    if len(pts) < 4: return pts, {'outliers_removed':0, 'outlier_ratio':0.0}
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    if seg.size == 0: return pts, {'outliers_removed':0, 'outlier_ratio':0.0}
    Q1, Q3 = np.percentile(seg, 25), np.percentile(seg, 75)
    IQR = Q3 - Q1; thr = Q3 + iqr_factor * IQR
    mask = np.r_[True, seg <= thr]   # 保留第一点
    cleaned = pts[mask]
    return cleaned, {'outliers_removed': int((~mask).sum()), 'outlier_ratio': float((~mask).sum()/len(pts)), 'threshold': float(thr)}

def smooth_path(points, window_size=5):
    pts = np.asarray(points, float)
    if len(pts) < window_size: return pts
    out = np.copy(pts)
    for i in range(len(pts)):
        s = max(0, i - window_size//2)
        e = min(len(pts), i + window_size//2 + 1)
        out[i] = pts[s:e].mean(axis=0)
    return out

def rdp_simplify(points, epsilon=0.08):
    # 简单 RDP（递归）
    pts = np.asarray(points, float)
    if len(pts) < 3: return pts
    def perp_dist(p, a, b):
        if np.allclose(a, b): return np.linalg.norm(p-a)
        return np.abs(np.cross(b-a, a-p)) / np.linalg.norm(b-a)
    def rdp_rec(P):
        if len(P) < 3: return P
        a, b = P[0], P[-1]
        dmax, idx = 0.0, -1
        for i in range(1, len(P)-1):
            d = perp_dist(P[i], a, b)
            if d > dmax: dmax, idx = d, i
        if dmax > epsilon:
            left = rdp_rec(P[:idx+1])
            right = rdp_rec(P[idx:])
            return np.vstack([left[:-1], right])
        else:
            return np.vstack([a, b])
    return rdp_rec(pts)

def resample_by_arclength(points, step=0.25, max_points=6000):
    pts = np.asarray(points, float)
    if pts.shape[0] < 2: return pts
    d = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    total = d[-1]
    if total <= step: return pts[:2]
    n = int(min(max_points, math.floor(total/step)+1))
    s = np.linspace(0, total, n)
    x = np.interp(s, d, pts[:,0]); y = np.interp(s, d, pts[:,1])
    return np.column_stack([x,y])

def clean_path_comprehensive_enhanced(points, remove_outliers=True, remove_dups=True, smooth=False,
                                      rdp_epsilon=RDP_EPSILON_M, resample_step=RESAMPLE_STEP_M, max_points=MAX_REF_POINTS):
    stats = {}
    pts = np.asarray(points, float)
    stats['original_count'] = int(len(pts))
    if remove_outliers:
        pts, st = remove_outliers_iqr(pts)
        stats['after_outlier_removal'] = int(len(pts)); stats['outlier_stats'] = st
    if remove_dups:
        before = len(pts); pts = remove_duplicates(pts); stats['after_duplicate_removal'] = int(len(pts)); stats['duplicates_removed'] = int(before - len(pts))
    if smooth:
        pts = smooth_path(pts); stats['after_smoothing'] = int(len(pts))
    # RDP 简化
    before = len(pts); pts = rdp_simplify(pts, epsilon=rdp_epsilon); stats['after_rdp'] = int(len(pts)); stats['rdp_removed'] = int(before - len(pts)); stats['rdp_epsilon'] = float(rdp_epsilon)
    # 弧长再采样
    pts = resample_by_arclength(pts, step=resample_step, max_points=max_points)
    stats['after_resample'] = int(len(pts)); stats['resample_step'] = float(resample_step)
    return pts, stats

# ===================== CTE 几何 + 索引 =====================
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
    def __init__(self, poly, cell=2.0):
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

    def query_cte(self, point, search_radius_cells=1):
        if self.poly.shape[0] < 2: return np.nan
        x, y = point
        ix = int(math.floor(x / self.cell)); iy = int(math.floor(y / self.cell))
        cand = []
        for dx in range(-search_radius_cells, search_radius_cells+1):
            for dy in range(-search_radius_cells, search_radius_cells+1):
                cand.extend(self.cells.get((ix+dx, iy+dy), []))
        if not cand:
            # 放大搜索
            for r in range(2, 5):
                for dx in range(-r, r+1):
                    for dy in range(-r, r+1):
                        cand.extend(self.cells.get((ix+dx, iy+dy), []))
                if cand: break
        if not cand: return np.nan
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
        # 残差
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

# ===================== 数据加载（按你的列结构） =====================
def load_v2r():
    df = pd.read_csv(FILES['v2r_csv'], comment='#')
    if 'event_type' in df.columns:
        df_recv = df[df['event_type']==RECV_EVENT].copy()
        df_sent = df[df['event_type']==SENT_EVENT].copy()
    else:
        df_recv = pd.DataFrame(columns=df.columns); df_sent = df.copy()
    def pick_epoch_time(df_):
        if 'wall_time' in df_.columns:
            return pd.to_numeric(df_['wall_time'], errors='coerce').to_numpy(float)
        if 'ros_time' in df_.columns:
            return pd.to_numeric(df_['ros_time'], errors='coerce').to_numpy(float)
        return np.array([])
    def pick_latency(df_):
        for c in ['e2e_latency_ms','serial_latency_ms','delay_ms','v2r_latency_ms']:
            if c in df_.columns:
                return pd.to_numeric(df_[c], errors='coerce').to_numpy(float)
        return np.array([])
    def dedup(df_):
        if 'sequence_id' in df_.columns and 'wall_time' in df_.columns:
            return df_.sort_values(['sequence_id','wall_time']).drop_duplicates('sequence_id', keep='last')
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
    t = pd.to_numeric(df.get('ros_time_epoch_s'), errors='coerce').to_numpy(float)
    x = pd.to_numeric(df.get('x'), errors='coerce').to_numpy(float)
    y = pd.to_numeric(df.get('y'), errors='coerce').to_numpy(float)
    return df, t, x, y

def load_planner(epoch_hint):
    df = pd.read_csv(FILES['planner_csv'])
    t_ros = pd.to_numeric(df.get('ros_time'), errors='coerce').to_numpy(float)
    t_epoch, a, b, was_epoch = fit_linear_bridge(t_ros, epoch_hint)
    lat = pd.to_numeric(df.get('planner_delay_ms'), errors='coerce').to_numpy(float)
    m = np.isfinite(t_epoch) & np.isfinite(lat)
    t_epoch, lat = t_epoch[m], lat[m]
    idx = np.argsort(t_epoch); t_epoch, lat = t_epoch[idx], lat[idx]
    log(f"[planner] bridge: was_epoch={was_epoch}, a=1.0, b={(0.0 if was_epoch else b):.6f}, N={t_epoch.size}")
    return t_epoch, lat

def load_r2v(epoch_hint):
    df = pd.read_csv(FILES['r2v_csv'])
    t_raw = pd.to_numeric(df.get('ros_time_fixed', df.get('ros_time')), errors='coerce').to_numpy(float)
    t_epoch, a, b, was_epoch = fit_linear_bridge(t_raw, epoch_hint)
    r2v_total = pd.to_numeric(df.get('delta_r2v_ms'), errors='coerce').to_numpy(float)
    adv = pd.to_numeric(df.get('delta_adv_ms'), errors='coerce').to_numpy(float)
    ing = pd.to_numeric(df.get('delta_ingest_ms'), errors='coerce').to_numpy(float)
    sen = pd.to_numeric(df.get('delta_sense_ms'), errors='coerce').to_numpy(float)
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
    # path
    dfp = pd.read_csv(FILES['path_csv'])
    path_t_raw = pd.to_numeric(dfp.get('ros_time_epoch_s'), errors='coerce').to_numpy(float)
    if not is_epoch_seconds(path_t_raw):
        path_t = path_t_raw + (epoch_hint - np.nanmedian(path_t_raw)); was_epoch=False; b=(epoch_hint - np.nanmedian(path_t_raw))
    else:
        path_t = path_t_raw; was_epoch=True; b=0.0
    path_x = pd.to_numeric(dfp.get('x'), errors='coerce').to_numpy(float)
    path_y = pd.to_numeric(dfp.get('y'), errors='coerce').to_numpy(float)
    log(f"[path] bridge: was_epoch={was_epoch}, b={b:.6f}, N={path_t.size}")
    # traj
    dft = pd.read_csv(FILES['trajectory_csv'])
    traj_t_raw = pd.to_numeric(dft.get('ros_time_epoch_s'), errors='coerce').to_numpy(float)
    if not is_epoch_seconds(traj_t_raw):
        traj_t = traj_t_raw + (epoch_hint - np.nanmedian(traj_t_raw)); was_epoch2=False; b2=(epoch_hint - np.nanmedian(traj_t_raw))
    else:
        traj_t = traj_t_raw; was_epoch2=True; b2=0.0
    traj_x = pd.to_numeric(dft.get('x'), errors='coerce').to_numpy(float)
    traj_y = pd.to_numeric(dft.get('y'), errors='coerce').to_numpy(float)
    log(f"[traj] bridge: was_epoch={was_epoch2}, b={b2:.6f}, N={traj_t.size}")
    return (dfp, path_t, path_x, path_y), (dft, traj_t, traj_x, traj_y)

# ===================== SVD/时间粗对齐参考 =====================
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
    # 以 V2R 的 epoch 作为全局锚
    t_v2r, lat_v2r = load_v2r()
    if t_v2r.size == 0: raise RuntimeError("V2R 为空，无法建立 epoch 锚点")
    epoch_hint = float(np.nanmedian(t_v2r))
    log(f"[anchor] epoch_hint={epoch_hint:.6f}")

    df_pose, t_pose, pose_x, pose_y = load_pose()
    t_pln, lat_pln = load_planner(epoch_hint)
    t_r2v, r2v_total, r2v_adv, r2v_ing, r2v_sen = load_r2v(epoch_hint)
    df_trk, t_trk, trk_x, trk_y = load_tracking(epoch_hint)
    (df_path, t_path, path_x, path_y), (df_traj, t_traj, traj_x, traj_y) = load_path_and_traj(epoch_hint)

    # Clean path/trajectory/pose（仅用于 CTE 几何；时间轴仍用各自原始/桥接时间）
    # 1) 路径几何源：path_x/y
    raw_path_xy = np.column_stack([path_x, path_y])
    raw_path_xy = raw_path_xy[np.isfinite(raw_path_xy).all(axis=1)]
    clean_path_xy, clean_stats = clean_path_comprehensive_enhanced(
        raw_path_xy, remove_outliers=CLEAN_REMOVE_OUTLIERS, remove_dups=CLEAN_REMOVE_DUPS, smooth=CLEAN_SMOOTH,
        rdp_epsilon=RDP_EPSILON_M, resample_step=RESAMPLE_STEP_M, max_points=MAX_REF_POINTS
    )
    log(f"[clean] path: {len(raw_path_xy)} -> {len(clean_path_xy)} pts, stats={ {k:clean_stats[k] for k in ['after_outlier_removal','after_duplicate_removal','after_rdp','after_resample','rdp_epsilon','resample_step'] if k in clean_stats} }")

    # 2) 轨迹几何源：traj_x/y（作为被测 CT 点，不当参考 poly）
    traj_xy = np.column_stack([traj_x, traj_y]); traj_xy = traj_xy[np.isfinite(traj_xy).all(axis=1)]
    # 3) Pose 几何源：pose_x/y（部分 CTE 用）
    pose_xy = np.column_stack([pose_x, pose_y]); pose_xy = pose_xy[np.isfinite(pose_xy).all(axis=1)]

    # SVD/时间粗对齐参考（可视化与参考）
    svd_info = {}
    if ENABLE_SVD_COARSE and pose_xy.shape[0] >= SVD_MIN_POINTS and clean_path_xy.shape[0] >= SVD_MIN_POINTS:
        tau_p, err_p, curve_p = coarse_time_offset_by_space(t_pose, pose_xy, t_path, traj_xy if traj_xy.shape[0]>=SVD_MIN_POINTS else clean_path_xy,
                                                            max_range_s=SVD_SEARCH_RANGE_S, step_s=SVD_SEARCH_STEP_S, min_pts=SVD_MIN_POINTS)
        svd_info['path_like'] = {'tau':tau_p, 'med_err':err_p, 'curve':curve_p}
        log(f"[svd] path-like vs pose tau={tau_p:+.3f}s, med_err={err_p:.3f}m")
        # 仅作为参考，不强行替代

    # 微调（相对 pose base）
    def micro(t_src, name, range_s=MICRO_RANGE_S):
        if not MICRO_SCAN or t_src.size==0: return 0.0, 0.0
        s, h = micro_scan_shift(t_pose, t_src, WINDOW_MS, range_s, MICRO_STEP_S)
        log(f"[micro] {name}: shift={s:+.3f}s, hit={h:.2%}")
        return s, h
    s_r2v,_ = micro(t_r2v, "R2V")
    s_pln,_ = micro(t_pln, "PLN")
    s_v2r,_ = micro(t_v2r, "V2R")
    s_trk,_ = micro(t_trk, "TRK")
    # 若采用 SVD 作为近似参考，可对 path/traj 做小范围微调
    s_path,_ = micro(t_path, "PATH", range_s=min(0.5, MICRO_RANGE_S)) if t_path.size>0 else (0.0,0.0)
    s_traj,_ = micro(t_traj, "TRAJ", range_s=min(0.5, MICRO_RANGE_S)) if t_traj.size>0 else (0.0,0.0)

    t_r2v += s_r2v; t_pln += s_pln; t_v2r += s_v2r; t_trk += s_trk; t_path += s_path; t_traj += s_traj

    # 交集裁剪 + 基准节律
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
        log(f"[base] NONE grid")

    # moving 掩码
    moving_mask = compute_moving_mask(df_pose, V_THRESH, DISP_THRESH)
    moving_on_base = nearest_join(base_t, t_pose, moving_mask.astype(float), window_ms=1000.0) > 0.5
    log(f"[moving] fraction={moving_on_base.mean():.2%}")

    # 对齐各流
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
    total_all = y_r2v + y_pln + y_v2r
    if USE_MOVING_MASK:
        r2v_m = np.where(moving_on_base, y_r2v, np.nan)
        adv_m = np.where(moving_on_base, y_adv, np.nan)
        ing_m = np.where(moving_on_base, y_ing, np.nan)
        sen_m = np.where(moving_on_base, y_sen, np.nan)
        pln_m = np.where(moving_on_base, y_pln, np.nan)
        v2r_m = np.where(moving_on_base, y_v2r, np.nan)
        total_m = r2v_m + pln_m + v2r_m
    else:
        r2v_m, adv_m, ing_m, sen_m = y_r2v, y_adv, y_ing, y_sen
        pln_m, v2r_m, total_m = y_pln, y_v2r, total_all
    log(f"[align] hit: R2V={hit_r2v:.2%}, PLN={hit_pln:.2%}, V2R={hit_v2r:.2%}")

    # 三类 CTE（使用 cleaned path polyline + SegmentGrid）
    cte_trk_series  = compute_cte_series_with_grid(trk_x,  trk_y,  clean_path_xy)
    cte_pose_series = compute_cte_series_with_grid(pose_x, pose_y, clean_path_xy)
    cte_traj_series = compute_cte_series_with_grid(traj_x, traj_y, clean_path_xy)
    cte_trk_on_base  = nearest_join(base_t, t_trk,  cte_trk_series,  window_ms=max(200.0, WINDOW_MS))
    cte_pose_on_base = nearest_join(base_t, t_pose, cte_pose_series, window_ms=max(200.0, WINDOW_MS))
    cte_traj_on_base = nearest_join(base_t, t_traj, cte_traj_series, window_ms=max(200.0, WINDOW_MS))
    hit_cte_trk  = float(np.isfinite(cte_trk_on_base).mean())
    hit_cte_pose = float(np.isfinite(cte_pose_on_base).mean())
    hit_cte_traj = float(np.isfinite(cte_traj_on_base).mean())
    log(f"[cte] hit: tracking={hit_cte_trk:.2%}, pose_path={hit_cte_pose:.2%}, traj_path={hit_cte_traj:.2%}")

    # 保存对齐后的 CSV
    out_csv = os.path.join(OUT_DIR, "aligned_components_detailed.csv")
    pd.DataFrame({
        'epoch_s': base_t,
        'R2V_total_ms': y_r2v,
        'R2V_adv_ms': y_adv,
        'R2V_ing_ms': y_ing,
        'R2V_sen_ms': y_sen,
        'PLN_ms': y_pln,
        'V2R_ms': y_v2r,
        'TOTAL_ms': total_all,
        'TOTAL_moving_ms': total_m,
        'CTE_tracking_m': cte_trk_on_base,
        'CTE_pose_path_m': cte_pose_on_base,
        'CTE_traj_path_m': cte_traj_on_base,
        'is_moving': (moving_on_base.astype(int))
    }).to_csv(out_csv, index=False)
    log(f"[SAVE] {out_csv}")

    # 覆盖时间线
    def coverage_timeline():
        rows=[]; add=lambda name,t: rows.append((name,float(t.min()),float(t.max()))) if t.size else None
        add('BASE', base_t); add('POSE', t_pose); add('R2V', t_r2v); add('PLN', t_pln); add('V2R', t_v2r); add('PATH', t_path); add('TRAJ', t_traj)
        labels=[r[0] for r in rows]; starts=[r[1] for r in rows]; ends=[r[2] for r in rows]
        t0=min(starts); fig,ax=plt.subplots(figsize=(10,0.6+0.4*len(labels)))
        for i,(s,e,lbl) in enumerate(zip(starts, ends, labels)):
            ax.hlines(i, s-t0, e-t0, colors='k', lw=6); ax.text(e-t0, i+0.12, lbl, fontsize=9)
        ax.set_xlabel('time since earliest (s)'); ax.set_yticks([]); ax.set_title('Coverage timeline')
        fig.tight_layout(); fig.savefig(os.path.join(OUT_DIR,"coverage_timeline.png"), dpi=260); plt.close(fig)
    coverage_timeline()

    # 最近邻残差 KDE
    plt.figure(figsize=(10,3.6))
    for dt,lbl,col in [(dt_r2v,'R2V',COLORS['R2V_total']),(dt_pln,'PLN',COLORS['PLN']),(dt_v2r,'V2R',COLORS['V2R'])]:
        arr = dt[np.isfinite(dt)]*1000.0
        if arr.size>0: sns.kdeplot(arr, label=lbl, fill=True, alpha=0.18, color=col)
    plt.axvline(0, color='#444', lw=0.8); plt.xlabel('match residual dt (ms) [src - base]'); plt.ylabel('density')
    plt.title('Nearest-match time residuals'); plt.legend(); plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR,"dt_residuals.png"), dpi=280); plt.close()

    # R2V 内部链
    def plot_r2v_internal(fname, title, r2v, adv, ing, sen):
        fig,ax=plt.subplots(figsize=(12,4)); t0=base_t.min()
        plot_segments(ax, base_t, adv, COLORS['R2V_adv'], 'adv', t0)
        plot_segments(ax, base_t, ing, COLORS['R2V_ing'], 'ingest', t0)
        plot_segments(ax, base_t, sen, COLORS['R2V_sen'], 'sense', t0)
        plot_segments(ax, base_t, r2v, COLORS['R2V_total'], 'r2v_total', t0)
        resid = r2v - (adv+ing+sen); plot_segments(ax, base_t, resid, COLORS['RESID'], 'residual', t0)
        ax.set_xlabel('time since start (s)'); ax.set_ylabel('ms'); ax.set_title(title); ax.legend(ncol=5, fontsize=9)
        fig.tight_layout(); fig.savefig(os.path.join(OUT_DIR,fname), dpi=280); plt.close(fig)
    plot_r2v_internal("r2v_internal_total.png","R2V internal chain (total)", y_r2v, y_adv, y_ing, y_sen)
    plot_r2v_internal("r2v_internal_moving.png","R2V internal chain (moving)", r2v_m, adv_m, ing_m, sen_m)

    # TOTAL 链
    def plot_latency_chain(fname, title, r2v_, pln_, v2r_, total_):
        fig,ax=plt.subplots(figsize=(12,4)); t0=base_t.min()
        plot_segments(ax, base_t, r2v_, COLORS['R2V_total'], 'R2V', t0)
        plot_segments(ax, base_t, pln_, COLORS['PLN'], 'PLN', t0)
        plot_segments(ax, base_t, v2r_, COLORS['V2R'], 'V2R', t0)
        plot_segments(ax, base_t, total_, COLORS['TOTAL'], 'TOTAL', t0)
        resid = total_ - (r2v_+pln_+v2r_); plot_segments(ax, base_t, resid, COLORS['RESID'], 'residual', t0)
        ax.set_xlabel('time since start (s)'); ax.set_ylabel('ms'); ax.set_title(title); ax.legend(ncol=5, fontsize=9)
        fig.tight_layout(); fig.savefig(os.path.join(OUT_DIR,fname), dpi=280); plt.close(fig)
    plot_latency_chain("latency_chain_total.png","Latency chain (total)", y_r2v, y_pln, y_v2r, total_all)
    plot_latency_chain("latency_chain_moving.png","Latency chain (moving)", r2v_m, pln_m, v2r_m, total_m)

    # Components vs TOTAL
    both = np.isfinite(total_all) & np.isfinite(y_r2v) & np.isfinite(y_pln) & np.isfinite(y_v2r)
    if np.any(both):
        T = total_all[both]; A = y_r2v[both]; P = y_pln[both]; V = y_v2r[both]
        fig,ax=plt.subplots(figsize=(6.8,5.2))
        ax.scatter(T,A,s=8,alpha=0.25,label='R2V',color=COLORS['R2V_total'])
        ax.scatter(T,P,s=8,alpha=0.25,label='PLN',color=COLORS['PLN'])
        ax.scatter(T,V,s=8,alpha=0.25,label='V2R',color=COLORS['V2R'])
        def band(x,y,bins=30):
            q=np.linspace(np.nanpercentile(x,5),np.nanpercentile(x,95),bins+1); xc=0.5*(q[:-1]+q[1:])
            ym=[];lo=[];hi=[]
            for i in range(bins):
                m=(x>=q[i])&(x<q[i+1])
                if np.any(m):
                    ym.append(np.nanmedian(y[m])); lo.append(np.nanpercentile(y[m],25)); hi.append(np.nanpercentile(y[m],75))
                else:
                    ym.append(np.nan); lo.append(np.nan); hi.append(np.nan)
            return xc,np.array(ym),np.array(lo),np.array(hi)
        for y,c,l in [(A,COLORS['R2V_total'],'R2V'),(P,COLORS['PLN'],'PLN'),(V,COLORS['V2R'],'V2R')]:
            xc,ym,lo,hi=band(T,y); ax.plot(xc,ym,color=c,lw=2.0,label=f'{l}~trend'); ax.fill_between(xc,lo,hi,color=c,alpha=0.15)
        pr={'R2V': pearsonr(T,A)[0], 'PLN': pearsonr(T,P)[0], 'V2R': pearsonr(T,V)[0]}
        sr={'R2V': spearmanr(T,A)[0],'PLN': spearmanr(T,P)[0],'V2R': spearmanr(T,V)[0]}
        ax.set_xlabel('TOTAL (ms)'); ax.set_ylabel('component (ms)'); ax.set_title('Components vs TOTAL')
        ax.legend(ncol=2, fontsize=9); fig.tight_layout(); plt.savefig(os.path.join(OUT_DIR,"comps_vs_total.png"), dpi=280); plt.close(fig)
        log(f"[corr] Pearson={pr}, Spearman={sr}")

    # 三类 CTE 叠加
    def overlay_cte(cte_arr, name, filename):
        both_hit = np.isfinite(cte_arr) & np.isfinite(total_m)
        rate = float(both_hit.mean())
        if rate < HIT_THRESH_FOR_OVERLAY:
            fig,ax=plt.subplots(figsize=(10,2.6)); ax.text(0.5,0.5,f"{name} vs TOTAL hit={rate*100:.1f}% < {HIT_THRESH_FOR_OVERLAY*100:.0f}%",ha='center',va='center'); ax.axis('off')
            fig.tight_layout(); fig.savefig(os.path.join(OUT_DIR,filename), dpi=220); plt.close(fig); return
        fig,ax1=plt.subplots(figsize=(12,4)); t0=base_t.min()
        plot_segments(ax1, base_t, total_m, COLORS['TOTAL'], 'TOTAL', t0)
        ax1.set_xlabel('time since start (s)'); ax1.set_ylabel('latency (ms)', color=COLORS['TOTAL']); ax1.tick_params(axis='y', labelcolor=COLORS['TOTAL'])
        ax2=ax1.twinx(); plot_segments(ax2, base_t, cte_arr, COLORS['CTE'], 'CTE', t0)
        ax2.set_ylabel('CTE (m)', color=COLORS['CTE']); ax2.tick_params(axis='y', labelcolor=COLORS['CTE'])
        lines,labels=ax1.get_legend_handles_labels(); lines2,labels2=ax2.get_legend_handles_labels()
        ax1.legend(lines+lines2, labels+labels2, ncol=2, loc='upper right', fontsize=9)
        ax1.set_title(f"{name} vs TOTAL (hit={rate*100:.1f}%)")
        fig.tight_layout(); fig.savefig(os.path.join(OUT_DIR,filename), dpi=280); plt.close(fig)
    overlay_cte(cte_trk_on_base,  "CTE_tracking",   "cte_overlay_tracking.png")
    overlay_cte(cte_pose_on_base, "CTE_pose_path",  "cte_overlay_pose_path.png")
    overlay_cte(cte_traj_on_base, "CTE_traj_path",  "cte_overlay_traj_path.png")

    # SVD 粗对齐误差曲线（若有）
    if 'path_like' in svd_info and svd_info['path_like']['curve']:
        tau_err = np.array(svd_info['path_like']['curve'])
        taus = np.array([t for t,_ in tau_err]); errs = np.array([e for _,e in tau_err])
        plt.figure(figsize=(8,3)); plt.plot(taus, errs, lw=1.5)
        plt.axvline(svd_info['path_like']['tau'], color='r', ls='--', label=f"best tau={svd_info['path_like']['tau']:+.3f}s")
        plt.xlabel('tau (s)'); plt.ylabel('median spatial error (m)'); plt.title('SVD coarse align (ref)'); plt.legend()
        plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR,"svd_coarse_align_error.png"), dpi=260); plt.close()

    # 健康度报告
    report = {
        'anchor_epoch_from_v2r_median': float(epoch_hint),
        'clean_path_stats': clean_stats,
        'micro_scan': {'range_s': MICRO_RANGE_S, 'step_s': MICRO_STEP_S,
                       'shifts': {'R2V': float(s_r2v), 'PLN': float(s_pln), 'V2R': float(s_v2r), 'TRK': float(s_trk),
                                  'PATH': float(s_path), 'TRAJ': float(s_traj)}},
        'hits': {'R2V': float(hit_r2v), 'PLN': float(hit_pln), 'V2R': float(hit_v2r),
                 'CTE_tracking': float(hit_cte_trk), 'CTE_pose_path': float(hit_cte_pose), 'CTE_traj_path': float(hit_cte_traj)},
        'dt_residuals_ms': {
            'R2V': qstats(dt_r2v*1000.0),
            'PLN': qstats(dt_pln*1000.0),
            'V2R': qstats(dt_v2r*1000.0)
        },
        'window_ms': WINDOW_MS,
        'base_grid_mode': BASE_GRID_MODE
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