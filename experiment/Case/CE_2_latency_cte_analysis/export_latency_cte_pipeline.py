#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
统一时间轴（自动桥接到 epoch）、细分 R2V、计算 CTE（支持 path/trajectory 作为参考轨），并输出所有图表与占比统计。
- 自动识别时间是否为 epoch；若不是，用 V2R 的 wall_time(epoch) 做中位桥接。
- 参考轨来源可选："path" | "trajectory" | "tracking" | "pose"（按优先级自动降级）。
- 输出：
  - aligned_components_detailed.csv（R2V_total/adv/ingest/sense、PLN、V2R、TOTAL、CTE）
  - components_metrics_detailed.json（含各分量统计与占比统计）
  - component_share.csv（逐时刻占比）
  - 图片：timeseries_segmented.png、rolling_quantiles_basic.png、cte_vs_total_reg.png、
          cte_timeseries_overlay.png、latency_components_box.png、latency_components_kde.png、
          latency_components_cdf.png、lagged_correlation.png、component_shares.png
  - segment_stats.csv（按时序段的均值与p90）
"""

import os, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.signal import savgol_filter
from scipy.stats import pearsonr

# ========== 路径配置 ==========
BASE_DIR = "./data/20250820_193054"
OUT_ROOT = "./results/diag_20250820_193054_unified_epoch"
OUT_DIR = os.path.join(OUT_ROOT, "moving_only")
os.makedirs(OUT_DIR, exist_ok=True)

FILES = {
    'pose_csv':       os.path.join(BASE_DIR, "transformed_pose_20250820_192918.csv"),
    'r2v_csv':        os.path.join(BASE_DIR, "r2v_latency_20250820_193152.csv"),
    'planner_csv':    os.path.join(BASE_DIR, "planner_timing_20250820_193152.csv"),
    'v2r_csv':        os.path.join(BASE_DIR, "transceiver_latency_20250820_193054.csv"),
    'tracking_csv':   os.path.join(BASE_DIR, "tracking_error_20250820_193152.csv"),
    'path_csv':       os.path.join(BASE_DIR, "path_20250820_193152.csv"),        # 改为你的 path 文件
    'trajectory_csv': os.path.join(BASE_DIR, "trajectory_20250820_193152.csv"),  # 改为你的 trajectory 文件
}

# ========== 运行参数 ==========
SAFE_MODE = True
WINDOW_MS = 800.0 if SAFE_MODE else 150.0
MICRO_SCAN = True if SAFE_MODE else True
MICRO_SCAN_RANGE = 0.5
MICRO_SCAN_STEP = 0.01

V_THRESH = 0.0 if SAFE_MODE else 0.08
DISP_THRESH = 0.0 if SAFE_MODE else 0.015

PREFER_V2R_EVENT = "CMD_RECEIVED"
GAP_THRESH_S = 2.0 if SAFE_MODE else 1.0
CTE_REF_SOURCE = "path"  # "path" | "trajectory" | "tracking" | "pose"
SMOOTH_WIN = 15 if SAFE_MODE else 31
POLY_STRIDE = 2 if SAFE_MODE else 3
ROLL_W_S = 3.0
ROLL_S_S = 0.3
MIN_N = 10
LAG_SCAN_MAX_S = 1.5
LAG_SCAN_STEP_S = 0.05

sns.set_theme(style="whitegrid", font_scale=1.0)
COLORS = {'R2V':'#1f77b4', 'PLN':'#ff7f0e', 'V2R':'#2ca02c', 'TOTAL':'#9467bd',
          'R2V_adv':'#4c78a8','R2V_ingest':'#72b7b2','R2V_sense':'#a1c9f4','CTE':'#e15759'}

def log(msg): print(msg, flush=True)

# ========== 工具 ==========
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
        if abs(other_times[j]-t) <= max_dt:
            res[i] = other_values[j]
    return res

def describe(name, t):
    t = np.asarray(t, float); t = t[np.isfinite(t)]
    if t.size == 0: return f"{name}: N=0"
    return f"{name}: N={t.size}, range=[{t.min():.3f},{t.max():.3f}] span={t.max()-t.min():.3f}s"

def is_epoch_seconds(arr):
    arr = np.asarray(arr, float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0: return False
    q50 = float(np.nanmedian(arr))
    return 1.0e9 <= q50 <= 2.0e9

def segment_indices(t, valid_mask, gap_thresh):
    idx = np.where(valid_mask)[0]
    if idx.size == 0: return []
    segs = []
    s = idx[0]
    for k in range(1, idx.size):
        if (t[idx[k]] - t[idx[k-1]]) > gap_thresh:
            segs.append((s, idx[k-1])); s = idx[k]
    segs.append((s, idx[-1]))
    return segs

# ========== CTE 几何 ==========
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

# ========== 运动掩码 ==========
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
    return t, moving

# ========== 加载并桥接参考轨 ==========
def load_reference_xy(source, df_pose, v2r_epoch):
    # 返回 ref_x, ref_y, used_source
    def pick_xy(df, candx, candy):
        cx = next((c for c in candx if c in df.columns), None)
        cy = next((c for c in candy if c in df.columns), None)
        return cx, cy

    if source == "path" and os.path.exists(FILES.get('path_csv',"")):
        df = pd.read_csv(FILES['path_csv'])
        # 你的样例列名是 ros_time_epoch_s,x,y...
        t_raw = pd.to_numeric(df.get('ros_time_epoch_s'), errors='coerce').to_numpy(float)
        # 桥接到 epoch（样例是 247.xxx）
        if not is_epoch_seconds(t_raw):
            shift = float(np.nanmedian(v2r_epoch) - np.nanmedian(t_raw))
            log(f"[bridge] PATH shift={shift:.6f} (to epoch)")
        else:
            shift = 0.0
        cx, cy = pick_xy(df, ['x','pos_x','path_x'], ['y','pos_y','path_y'])
        if cx and cy:
            ref_x = pd.to_numeric(df[cx], errors='coerce').to_numpy(float)
            ref_y = pd.to_numeric(df[cy], errors='coerce').to_numpy(float)
            return ref_x, ref_y, "path"
        log("[cte] PATH missing x/y columns, fallback...")

    if source == "trajectory" and os.path.exists(FILES.get('trajectory_csv',"")):
        df = pd.read_csv(FILES['trajectory_csv'])
        t_raw = pd.to_numeric(df.get('ros_time_epoch_s'), errors='coerce').to_numpy(float)
        if not is_epoch_seconds(t_raw):
            shift = float(np.nanmedian(v2r_epoch) - np.nanmedian(t_raw))
            log(f"[bridge] TRAJECTORY shift={shift:.6f} (to epoch)")
        else:
            shift = 0.0
        cx, cy = pick_xy(df, ['x','pos_x','traj_x'], ['y','pos_y','traj_y'])
        if cx and cy:
            ref_x = pd.to_numeric(df[cx], errors='coerce').to_numpy(float)
            ref_y = pd.to_numeric(df[cy], errors='coerce').to_numpy(float)
            return ref_x, ref_y, "trajectory"
        log("[cte] TRAJECTORY missing x/y columns, fallback...")

    if source == "pose" and {'x','y'}.issubset(df_pose.columns):
        ref_x = pd.to_numeric(df_pose['x'], errors='coerce').to_numpy(float)
        ref_y = pd.to_numeric(df_pose['y'], errors='coerce').to_numpy(float)
        return ref_x, ref_y, "pose"

    # 默认 tracking 自举轨（会在主流程里读取 tracking 数据）
    return None, None, "tracking"

# ========== 主流程 ==========
def main():
    # 基准 pose
    if not os.path.exists(FILES['pose_csv']):
        log(f"[ERR] pose_csv not found: {FILES['pose_csv']}"); return
    df_pose = pd.read_csv(FILES['pose_csv'])
    if 'ros_time_epoch_s' not in df_pose.columns:
        log("[ERR] pose_csv 缺少 ros_time_epoch_s"); return
    base_t = pd.to_numeric(df_pose['ros_time_epoch_s'], errors='coerce').to_numpy(float)
    base_t = base_t[np.isfinite(base_t)]; base_t.sort()
    log(describe("BASE (epoch)", base_t))
    t_pose, moving_pose = compute_moving_mask(df_pose)
    moving_mask = nearest_join(base_t, t_pose, moving_pose.astype(float), window_ms=1000.0) > 0.5
    log(f"[OK] moving fraction={moving_mask.mean():.2%}")

    # V2R（epoch）
    df_v2r = pd.read_csv(FILES['v2r_csv'], comment='#')
    if 'event_type' in df_v2r.columns and PREFER_V2R_EVENT:
        df_v2r = df_v2r[df_v2r['event_type'] == PREFER_V2R_EVENT]
    if 'sequence_id' in df_v2r.columns and 'wall_time' in df_v2r.columns:
        df_v2r = df_v2r.sort_values(['sequence_id','wall_time']).drop_duplicates('sequence_id', keep='last')
    if 'wall_time' in df_v2r.columns:
        v2r_epoch = pd.to_numeric(df_v2r['wall_time'], errors='coerce').to_numpy(float)
    elif 'ros_time_epoch_s' in df_v2r.columns:
        v2r_epoch = pd.to_numeric(df_v2r['ros_time_epoch_s'], errors='coerce').to_numpy(float)
    else:
        log("[ERR] V2R 缺少 epoch 时间列 wall_time/ros_time_epoch_s"); return
    lat_v2r_col = next((c for c in ['serial_latency_ms','e2e_latency_ms','delay_ms','v2r_latency_ms'] if c in df_v2r.columns), None)
    if lat_v2r_col is None:
        log("[ERR] V2R 缺少 latency 列"); return
    v2r_lat = pd.to_numeric(df_v2r[lat_v2r_col], errors='coerce').to_numpy(float)
    m = np.isfinite(v2r_epoch) & np.isfinite(v2r_lat)
    v2r_epoch, v2r_lat = v2r_epoch[m], v2r_lat[m]
    idx = np.argsort(v2r_epoch); v2r_epoch, v2r_lat = v2r_epoch[idx], v2r_lat[idx]
    log(describe("V2R(epoch)", v2r_epoch))

    # Planner（247 -> epoch via V2R）
    df_pln = pd.read_csv(FILES['planner_csv'])
    if 'ros_time' not in df_pln.columns:
        log("[ERR] Planner 需包含 ros_time（247 时钟秒）"); return
    pln_247 = pd.to_numeric(df_pln['ros_time'], errors='coerce').to_numpy(float)
    lat_pln_col = next((c for c in ['delta_planner_ms','planner_delay_ms','planner_latency_ms','latency_ms'] if c in df_pln.columns), None)
    if lat_pln_col is None:
        log("[ERR] Planner 缺少延迟列"); return
    pln_lat = pd.to_numeric(df_pln[lat_pln_col], errors='coerce').to_numpy(float)
    m = np.isfinite(pln_247) & np.isfinite(pln_lat); pln_247, pln_lat = pln_247[m], pln_lat[m]
    if pln_247.size == 0:
        pln_epoch = np.array([]); pln_lat = np.array([]); log("[WARN] Planner 空")
    else:
        shift_pln = float(np.nanmedian(v2r_epoch) - np.nanmedian(pln_247))
        pln_epoch = pln_247 + shift_pln
        idx = np.argsort(pln_epoch); pln_epoch, pln_lat = pln_epoch[idx], pln_lat[idx]
        log(f"[bridge] PLN shift={shift_pln:.6f} -> " + describe("PLN(epoch)", pln_epoch))

    # R2V（auto bridge to epoch）
    df_r2v = pd.read_csv(FILES['r2v_csv'])
    if 'ros_time_epoch_s' in df_r2v.columns:
        r2v_raw_t = pd.to_numeric(df_r2v['ros_time_epoch_s'], errors='coerce').to_numpy(float)
    elif 'ros_time_fixed' in df_r2v.columns:
        r2v_raw_t = pd.to_numeric(df_r2v['ros_time_fixed'], errors='coerce').to_numpy(float)
    elif 'ros_time' in df_r2v.columns:
        r2v_raw_t = pd.to_numeric(df_r2v['ros_time'], errors='coerce').to_numpy(float)
    else:
        log("[ERR] R2V 缺少时间列"); return
    if not is_epoch_seconds(r2v_raw_t):
        shift_r2v = float(np.nanmedian(v2r_epoch) - np.nanmedian(r2v_raw_t))
        r2v_epoch = r2v_raw_t + shift_r2v
        log(f"[bridge] R2V shift={shift_r2v:.6f}")
    else:
        r2v_epoch = r2v_raw_t; log("[bridge] R2V already epoch")
    for c in ['delta_r2v_ms','delta_adv_ms','delta_ingest_ms','delta_sense_ms']:
        if c not in df_r2v.columns:
            log(f"[ERR] R2V 缺少列: {c}"); return
    r2v_total = pd.to_numeric(df_r2v['delta_r2v_ms'], errors='coerce').to_numpy(float)
    r2v_adv   = pd.to_numeric(df_r2v['delta_adv_ms'], errors='coerce').to_numpy(float)
    r2v_ing   = pd.to_numeric(df_r2v['delta_ingest_ms'], errors='coerce').to_numpy(float)
    r2v_sense = pd.to_numeric(df_r2v['delta_sense_ms'], errors='coerce').to_numpy(float)
    m = np.isfinite(r2v_epoch) & np.isfinite(r2v_total)
    r2v_epoch, r2v_total, r2v_adv, r2v_ing, r2v_sense = r2v_epoch[m], r2v_total[m], r2v_adv[m], r2v_ing[m], r2v_sense[m]
    idx = np.argsort(r2v_epoch); r2v_epoch, r2v_total, r2v_adv, r2v_ing, r2v_sense = r2v_epoch[idx], r2v_total[idx], r2v_adv[idx], r2v_ing[idx], r2v_sense[idx]
    log(describe("R2V(epoch)", r2v_epoch))

    # 微调（可选）
    def scan_best_shift(base_t, other_t, window_ms, scan_range=0.5, step=0.01):
        if len(other_t) == 0: return 0.0, 0.0
        shifts = np.arange(-scan_range, scan_range + 1e-12, step)
        best_shift, best_hit = 0.0, -1.0
        ones = np.ones_like(other_t)
        for s in shifts:
            hit = 1.0 - float(np.mean(np.isnan(nearest_join(base_t, other_t + s, ones, window_ms))))
            if hit > best_hit:
                best_hit, best_shift = hit, s
        return best_shift, best_hit
    shift_r2v_ms = shift_pln_ms = shift_v2r_ms = 0.0
    if MICRO_SCAN:
        def micro_shift(t): s,_ = scan_best_shift(base_t, t, WINDOW_MS, MICRO_SCAN_RANGE, MICRO_SCAN_STEP); return s
        shift_r2v_ms = micro_shift(r2v_epoch); r2v_epoch += shift_r2v_ms
        shift_pln_ms = micro_shift(pln_epoch); pln_epoch += shift_pln_ms
        shift_v2r_ms = micro_shift(v2r_epoch); v2r_epoch += shift_v2r_ms
        log(f"[micro-scan] shifts(s): R2V={shift_r2v_ms:+.3f}, PLN={shift_pln_ms:+.3f}, V2R={shift_v2r_ms:+.3f}")

    # 对齐并记录命中率
    def align_and_log(name, src_t, src_y, WMS):
        y = nearest_join(base_t, src_t, src_y, WMS)
        hit = float(np.isfinite(y).mean())
        log(f"[align] {name} hit={hit:.2%} (N={len(y)})")
        return y
    aligned_r2v     = align_and_log("R2V_total", r2v_epoch, r2v_total, WINDOW_MS)
    aligned_r2v_adv = align_and_log("R2V_adv",   r2v_epoch, r2v_adv,   WINDOW_MS)
    aligned_r2v_ing = align_and_log("R2V_ing",   r2v_epoch, r2v_ing,   WINDOW_MS)
    aligned_r2v_sen = align_and_log("R2V_sense", r2v_epoch, r2v_sense, WINDOW_MS)
    aligned_pln     = align_and_log("PLN",       pln_epoch, pln_lat,   WINDOW_MS)
    aligned_v2r     = align_and_log("V2R",       v2r_epoch, v2r_lat,   WINDOW_MS)

    # 运动段
    r2v_m     = np.where(moving_mask, aligned_r2v,     np.nan)
    r2v_adv_m = np.where(moving_mask, aligned_r2v_adv, np.nan)
    r2v_ing_m = np.where(moving_mask, aligned_r2v_ing, np.nan)
    r2v_sen_m = np.where(moving_mask, aligned_r2v_sen, np.nan)
    pln_m     = np.where(moving_mask, aligned_pln,     np.nan)
    v2r_m     = np.where(moving_mask, aligned_v2r,     np.nan)
    total_m   = r2v_m + pln_m + v2r_m
    log(f"[mask] valid ratios: R2V={np.isfinite(r2v_m).mean():.2%}, PLN={np.isfinite(pln_m).mean():.2%}, V2R={np.isfinite(v2r_m).mean():.2%}, TOTAL={np.isfinite(total_m).mean():.2%}")

    # 计算并对齐 CTE —— 使用外部 path/trajectory/pose/tracking 作为参考轨
    # 读取 tracking（用于: 1) 真正的采样点；2) 作为默认参考轨备选）
    df_tr = pd.read_csv(FILES['tracking_csv'])
    if 'ros_time' in df_tr.columns:
        tr_raw_t = pd.to_numeric(df_tr['ros_time'], errors='coerce').to_numpy(float)
    elif 'ros_time_fixed' in df_tr.columns:
        tr_raw_t = pd.to_numeric(df_tr['ros_time_fixed'], errors='coerce').to_numpy(float)
    elif 'timestamp_monotonic_ns' in df_tr.columns:
        tr_raw_t = pd.to_numeric(df_tr['timestamp_monotonic_ns'], errors='coerce').to_numpy(float) * 1e-9
    else:
        tr_raw_t = np.array([])
    if tr_raw_t.size == 0:
        log("[ERR] tracking 缺少时间列"); cte_m = np.full(base_t.size, np.nan)
    else:
        if not is_epoch_seconds(tr_raw_t):
            shift_trk = float(np.nanmedian(v2r_epoch) - np.nanmedian(tr_raw_t))
            t_tr = tr_raw_t + shift_trk
            log(f"[bridge] TRK shift={shift_trk:.6f}")
        else:
            t_tr = tr_raw_t; log("[bridge] TRK already epoch")
        # tracking 坐标
        col_x = next((c for c in ['vehicle_x','x','pos_x'] if c in df_tr.columns), None)
        col_y = next((c for c in ['vehicle_y','y','pos_y'] if c in df_tr.columns), None)
        if col_x is None or col_y is None:
            log("[ERR] tracking 缺少 vehicle_x/vehicle_y"); cte_m = np.full(base_t.size, np.nan)
        else:
            tr_x = pd.to_numeric(df_tr[col_x], errors='coerce').to_numpy(float)
            tr_y = pd.to_numeric(df_tr[col_y], errors='coerce').to_numpy(float)
            # 构建参考轨
            ref_x, ref_y, used = load_reference_xy(CTE_REF_SOURCE, df_pose, v2r_epoch)
            if used == "tracking":
                ref_x, ref_y = tr_x, tr_y
            ref_path = build_reference_path_from_series(ref_x, ref_y, smooth_win=SMOOTH_WIN, poly_stride=POLY_STRIDE)
            log(f"[cte] reference source={used}, ref_pts={ref_path.shape[0]}")
            # 计算 CTE 并对齐
            cte_series = np.array([calculate_cte_to_polyline([x, y], ref_path) for x, y in np.column_stack([tr_x, tr_y])], float)
            cte_aligned = nearest_join(base_t, t_tr, cte_series, window_ms=max(200.0, WINDOW_MS))
            cte_m = np.where(moving_mask, cte_aligned, np.nan)
            log(f"[align] CTE hit={np.isfinite(cte_m).mean():.2%}")

    # 导出 CSV
    out_csv = os.path.join(OUT_DIR, "aligned_components_detailed.csv")
    pd.DataFrame({
        'ros_time_epoch_s': base_t,
        'R2V_total_ms': r2v_m,
        'R2V_adv_ms': r2v_adv_m,
        'R2V_ingest_ms': r2v_ing_m,
        'R2V_sense_ms': r2v_sen_m,
        'PLN_ms': pln_m,
        'V2R_ms': v2r_m,
        'TOTAL_ms': total_m,
        'CTE_m': cte_m
    }).to_csv(out_csv, index=False)
    log(f"[SAVE] {out_csv}")

    # 占比统计
    valid = np.isfinite(total_m) & (total_m > 1e-9)
    shares_df = pd.DataFrame({
        'R2V_share': np.divide(r2v_m[valid], total_m[valid]),
        'PLN_share': np.divide(pln_m[valid], total_m[valid]),
        'V2R_share': np.divide(v2r_m[valid], total_m[valid]),
        'ADV_share': np.divide(r2v_adv_m[valid], total_m[valid]),
        'ING_share': np.divide(r2v_ing_m[valid], total_m[valid]),
        'SEN_share': np.divide(r2v_sen_m[valid], total_m[valid]),
    })
    shares_df.to_csv(os.path.join(OUT_DIR, "component_share.csv"), index=False)

    def qstats(arr):
        arr = arr[np.isfinite(arr)]
        if arr.size == 0: return {'N':0}
        return {'N': int(arr.size), 'mean': float(np.mean(arr)), 'p50': float(np.percentile(arr,50)), 'p90': float(np.percentile(arr,90))}
    shares_stats = {k: qstats(v.values) for k,v in shares_df.items()}

    # 指标 JSON
    def stats_arr(y):
        y = np.asarray(y, float); y = y[np.isfinite(y)]
        if y.size == 0: return {'N':0}
        return {'N':int(y.size),'mean':float(np.mean(y)),'p50':float(np.percentile(y,50)),
                'p90':float(np.percentile(y,90)),'p95':float(np.percentile(y,95)),'p99':float(np.percentile(y,99))}
    metrics = {
        'safe_mode': SAFE_MODE,
        'window_ms': WINDOW_MS,
        'micro_shifts_s': {'R2V': float(shift_r2v_ms), 'PLN': float(shift_pln_ms), 'V2R': float(shift_v2r_ms)},
        'cte_ref_source': CTE_REF_SOURCE,
        'smooth_win': SMOOTH_WIN,
        'poly_stride': POLY_STRIDE,
        'valid_ratio': {'R2V': float(np.isfinite(r2v_m).mean()), 'PLN': float(np.isfinite(pln_m).mean()), 'V2R': float(np.isfinite(v2r_m).mean()),
                        'TOTAL': float(np.isfinite(total_m).mean()), 'CTE': float(np.isfinite(cte_m).mean())},
        'stats': {
            'R2V_total': stats_arr(r2v_m),
            'R2V_adv':   stats_arr(r2v_adv_m),
            'R2V_ingest':stats_arr(r2v_ing_m),
            'R2V_sense': stats_arr(r2v_sen_m),
            'PLN':       stats_arr(pln_m),
            'V2R':       stats_arr(v2r_m),
            'TOTAL':     stats_arr(total_m),
            'CTE_m':     stats_arr(cte_m),
        },
        'shares': shares_stats
    }
    with open(os.path.join(OUT_DIR, "components_metrics_detailed.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    log(f"[SAVE] metrics JSON")

    # 图表
    t = base_t; t0 = t[0]
    # 分段时序
    def plot_segments(ax, x, y, color, label):
        valid = np.isfinite(y); segs = segment_indices(x, valid, GAP_THRESH_S)
        if not segs:
            ax.text(0.5,0.5,f'no data: {label}', transform=ax.transAxes, ha='center', va='center', color=color); return
        for a,b in segs: ax.plot(x[a:b+1]-t0, y[a:b+1], color=color, lw=1.1, alpha=0.9, label=label if (a,b)==segs[0] else None)
    fig,ax = plt.subplots(figsize=(12,4))
    for arr, name in [(r2v_m,'R2V_total'), (pln_m,'PLN'), (v2r_m,'V2R')]:
        plot_segments(ax, t, arr, COLORS['R2V'] if name=='R2V_total' else COLORS[name], name)
    plot_segments(ax, t, total_m, COLORS['TOTAL'], 'TOTAL')
    ax.set_xlabel('time since start (s)'); ax.set_ylabel('latency (ms)')
    ax.set_title('Latency components (moving only, segmented)')
    ax.grid(True, alpha=0.3); ax.legend(ncol=4, fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(OUT_DIR,'timeseries_segmented.png'), dpi=260); plt.close(fig)

    # Rolling quantiles
    def rolling_quantiles(t, y, W=ROLL_W_S, S=ROLL_S_S, min_n=MIN_N):
        t = np.asarray(t, float); y = np.asarray(y, float)
        m = np.isfinite(y)
        if m.sum() < min_n: return np.array([]), np.array([]), np.array([]), np.array([])
        tmin, tmax = t[m].min(), t[m].max()
        centers = np.arange(tmin + W/2, tmax - W/2 + 1e-9, S)
        p10 = np.full_like(centers, np.nan, dtype=float)
        p50 = np.full_like(centers, np.nan, dtype=float)
        p90 = np.full_like(centers, np.nan, dtype=float)
        for i,c in enumerate(centers):
            sel = (t >= c - W/2) & (t < c + W/2) & np.isfinite(y)
            if sel.sum() >= min_n:
                yy = y[sel]; p10[i] = np.percentile(yy, 10); p50[i] = np.percentile(yy, 50); p90[i] = np.percentile(yy, 90)
        m2 = np.isfinite(p50)
        return centers[m2], p10[m2], p50[m2], p90[m2]
    fig,ax = plt.subplots(figsize=(12,4))
    for name, arr in [('R2V_total', r2v_m), ('PLN', pln_m), ('V2R', v2r_m), ('TOTAL', total_m)]:
        color = COLORS['R2V'] if name=='R2V_total' else COLORS[name]
        tt, q10, q50, q90 = rolling_quantiles(t, arr)
        if tt.size == 0: continue
        ax.fill_between(tt - t0, q10, q90, color=color, alpha=0.10, linewidth=0)
        ax.plot(tt - t0, q50, color=color, lw=1.6, label=f'{name} p50')
    ax.set_xlabel('time since start (s)'); ax.set_ylabel('latency (ms)')
    ax.set_title('Rolling median with 10--90% bands (moving only)')
    ax.grid(True, alpha=0.3); ax.legend(ncol=4)
    fig.tight_layout(); fig.savefig(os.path.join(OUT_DIR,'rolling_quantiles_basic.png'), dpi=300); plt.close(fig)

    # CTE vs TOTAL
    mxy = np.isfinite(cte_m) & np.isfinite(total_m)
    if np.sum(mxy) >= 30:
        plt.figure(figsize=(6.4,4.8))
        sns.scatterplot(x=total_m[mxy], y=cte_m[mxy], s=10, alpha=0.25, color=COLORS['TOTAL'])
        sns.regplot(x=total_m[mxy], y=cte_m[mxy], scatter=False, color=COLORS['TOTAL'])
        plt.xlabel('total latency (ms)'); plt.ylabel('CTE (m)')
        plt.title('CTE vs total latency (moving only)')
        plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR,'cte_vs_total_reg.png'), dpi=300); plt.close()

    # CTE overlay
    fig,ax1 = plt.subplots(figsize=(12,4))
    plot_segments(ax1, t, total_m, COLORS['TOTAL'], 'TOTAL')
    ax1.set_xlabel('time since start (s)'); ax1.set_ylabel('latency (ms)', color=COLORS['TOTAL']); ax1.tick_params(axis='y', labelcolor=COLORS['TOTAL'])
    ax2 = ax1.twinx()
    validC = np.isfinite(cte_m); segsC = segment_indices(t, validC, GAP_THRESH_S)
    if not segsC:
        ax2.text(0.5, 0.5, 'no CTE data', transform=ax2.transAxes, ha='center', va='center', color=COLORS['CTE'])
    else:
        for a,b in segsC: ax2.plot(t[a:b+1]-t0, cte_m[a:b+1], color=COLORS['CTE'], lw=1.0, alpha=0.8, label='CTE' if (a,b)==segsC[0] else None)
    ax2.set_ylabel('CTE (m)', color=COLORS['CTE']); ax2.tick_params(axis='y', labelcolor=COLORS['CTE'])
    lines,labels = ax1.get_legend_handles_labels(); lines2,labels2 = ax2.get_legend_handles_labels()
    if lines or lines2: ax1.legend(lines+lines2, labels+labels2, ncol=2, loc='upper right', fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(OUT_DIR,'cte_timeseries_overlay.png'), dpi=300); plt.close(fig)

    # 箱线图
    df_export = pd.DataFrame({
        'R2V_total_ms': r2v_m, 'R2V_adv_ms': r2v_adv_m, 'R2V_ingest_ms': r2v_ing_m, 'R2V_sense_ms': r2v_sen_m,
        'PLN_ms': pln_m, 'V2R_ms': v2r_m, 'TOTAL_ms': total_m, 'CTE_m': cte_m
    })
    df_long = df_export.melt(value_vars=['R2V_total_ms','R2V_adv_ms','R2V_ingest_ms','R2V_sense_ms','PLN_ms','V2R_ms','TOTAL_ms'],
                             var_name='comp', value_name='lat_ms')
    df_long = df_long[np.isfinite(df_long['lat_ms'])]
    comp_order = ['R2V_total_ms','R2V_adv_ms','R2V_ingest_ms','R2V_sense_ms','PLN_ms','V2R_ms','TOTAL_ms']
    name_map = {'R2V_total_ms':'R2V','R2V_adv_ms':'R2V_adv','R2V_ingest_ms':'R2V_ingest','R2V_sense_ms':'R2V_sense',
                'PLN_ms':'PLN','V2R_ms':'V2R','TOTAL_ms':'TOTAL'}
    palette = [COLORS[name_map[c]] for c in comp_order if c in df_export.columns]
    plt.figure(figsize=(9.5,4.2))
    if df_long.empty:
        plt.text(0.5,0.5,'no latency data', ha='center', va='center')
    else:
        sns.boxplot(data=df_long, x='comp', y='lat_ms', order=comp_order, palette=palette, showfliers=False)
        plt.xticks(ticks=range(len(comp_order)), labels=[name_map[c] for c in comp_order])
        plt.ylabel('latency (ms)'); plt.title('Latency components boxplot (moving only)')
    plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR,'latency_components_box.png'), dpi=300); plt.close()

    # KDE（P99 裁剪）
    def pclip(x, p=99):
        x = x[np.isfinite(x)]
        if x.size == 0: return x
        hi = np.nanpercentile(x, p); return np.clip(x, None, hi)
    df_kde = df_long.copy()
    if not df_kde.empty:
        df_kde['lat_ms'] = df_kde.groupby('comp')['lat_ms'].transform(lambda s: pclip(s.values, 99))
    plt.figure(figsize=(8.5,4.2))
    if df_kde.empty:
        plt.text(0.5,0.5,'no latency data', ha='center', va='center')
    else:
        for c in comp_order:
            arr = df_kde.loc[df_kde['comp']==c, 'lat_ms'].values
            if arr.size == 0: continue
            sns.kdeplot(arr, label=name_map[c], fill=True, alpha=0.18, color=COLORS[name_map[c]])
        plt.xlabel('latency (ms)'); plt.ylabel('density'); plt.title('Latency components KDE (P99 clipped)')
        plt.legend(ncol=4)
    plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR,'latency_components_kde.png'), dpi=300); plt.close()

    # CDF
    plt.figure(figsize=(8.5,4.2))
    any_curve = False
    for c in comp_order:
        arr = df_export[c].values if c in df_export.columns else None
        if arr is None: continue
        arr = arr[np.isfinite(arr)]
        if arr.size == 0: continue
        arr = np.sort(arr); y = np.linspace(0,1,arr.size)
        plt.plot(arr, y, label=name_map[c], color=COLORS[name_map[c]]); any_curve = True
    if not any_curve:
        plt.text(0.5,0.5,'no latency data', ha='center', va='center')
    plt.xlabel('latency (ms)'); plt.ylabel('CDF'); plt.title('Latency components CDF (moving only)')
    plt.grid(True, alpha=0.3); plt.legend(ncol=4)
    plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR,'latency_components_cdf.png'), dpi=300); plt.close()

    # 滞后相关
    taus = np.arange(0.0, LAG_SCAN_MAX_S + 1e-12, LAG_SCAN_STEP_S)
    def lag_corr(lat_arr, cte_arr, t):
        cors = np.full_like(taus, np.nan, dtype=float)
        if not np.isfinite(cte_arr).any(): return cors
        for i,tau in enumerate(taus):
            lat_shift = np.interp(t, t - tau, lat_arr, left=np.nan, right=np.nan)
            m = np.isfinite(lat_shift) & np.isfinite(cte_arr)
            cors[i] = pearsonr(np.abs(lat_shift[m]), np.abs(cte_arr[m]))[0] if m.sum() >= 50 else np.nan
        return cors
    fig,ax = plt.subplots(figsize=(7.2,4.2))
    plotted = False
    for arr,name in [(r2v_m,'R2V'), (pln_m,'PLN'), (v2r_m,'V2R'), (total_m,'TOTAL')]:
        cors = lag_corr(arr, cte_m, t)
        if np.isfinite(cors).any():
            ax.plot(taus*1000, cors, label=name, color=COLORS[name]); plotted = True
            k = int(np.nanargmax(cors)); ax.axvline(taus[k]*1000, color=COLORS[name], linestyle=':', alpha=0.4)
    if not plotted:
        ax.text(0.5,0.5,'no overlap for lag-corr', transform=ax.transAxes, ha='center', va='center')
    ax.set_xlabel('lag tau (ms) [latency leads CTE by tau]'); ax.set_ylabel('Pearson r')
    ax.set_title('Lagged correlation scan (moving only)'); ax.grid(True, alpha=0.3); ax.legend()
    fig.tight_layout(); fig.savefig(os.path.join(OUT_DIR,'lagged_correlation.png'), dpi=300); plt.close(fig)

    # 占比条形图
    fig,ax = plt.subplots(figsize=(8,4))
    share_means = {k: float(np.nanmean(v)) for k,v in shares_df.items()}
    labels = ['R2V','PLN','V2R']; values = [share_means.get('R2V_share',np.nan), share_means.get('PLN_share',np.nan), share_means.get('V2R_share',np.nan)]
    ax.bar(labels, values, color=[COLORS['R2V'], COLORS['PLN'], COLORS['V2R']])
    ax.set_ylim(0,1); ax.set_ylabel('mean share of TOTAL'); ax.set_title('Component shares (moving only)')
    for i,v in enumerate(values):
        if np.isfinite(v): ax.text(i, min(v+0.02, 0.98), f"{v*100:.1f}%", ha='center')
    fig.tight_layout(); fig.savefig(os.path.join(OUT_DIR,'component_shares.png'), dpi=300); plt.close(fig)

    # 分段统计
    validT = np.isfinite(total_m)
    segs = segment_indices(t, validT, GAP_THRESH_S)
    rows = []
    for i,(a,b) in enumerate(segs):
        seg = {'segment': i+1, 't_start': float(t[a]), 't_end': float(t[b])}
        for col_name, arr in [('R2V_total_ms', r2v_m), ('R2V_adv_ms', r2v_adv_m), ('R2V_ingest_ms', r2v_ing_m),
                              ('R2V_sense_ms', r2v_sen_m), ('PLN_ms', pln_m), ('V2R_ms', v2r_m), ('TOTAL_ms', total_m)]:
            seg[col_name+'_mean'] = float(np.nanmean(arr[a:b+1])) if np.isfinite(arr[a:b+1]).any() else np.nan
            if np.isfinite(arr[a:b+1]).any():
                seg[col_name+'_p90']  = float(np.nanpercentile(arr[a:b+1][np.isfinite(arr[a:b+1])], 90))
            else:
                seg[col_name+'_p90']  = np.nan
        seg['CTE_m_mean'] = float(np.nanmean(cte_m[a:b+1])) if np.isfinite(cte_m[a:b+1]).any() else np.nan
        if np.isfinite(cte_m[a:b+1]).any():
            seg['CTE_m_p90']  = float(np.nanpercentile(cte_m[a:b+1][np.isfinite(cte_m[a:b+1])], 90))
        else:
            seg['CTE_m_p90']  = np.nan
        rows.append(seg)
    pd.DataFrame(rows).to_csv(os.path.join(OUT_DIR,'segment_stats.csv'), index=False)

    log(f"[DONE] outputs in {OUT_DIR}")

if __name__ == "__main__":
    main()