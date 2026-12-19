#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE_DIR = "./data/20250820_193054"
OUT_DIR = "./results/diag_20250820_193054_unified_epoch"
os.makedirs(OUT_DIR, exist_ok=True)

FILES = {
    'pose_csv': os.path.join(BASE_DIR, "transformed_pose_20250820_192918.csv"),
    'r2v_csv': os.path.join(BASE_DIR, "r2v_latency_20250820_193152.csv"),
    'planner_csv': os.path.join(BASE_DIR, "planner_timing_20250820_193152.csv"),
    'v2r_csv': os.path.join(BASE_DIR, "transceiver_latency_20250820_193054.csv"),
    'tracking_csv': os.path.join(BASE_DIR, "tracking_error_20250820_193152.csv"),
}

# 配置
WINDOW_MS = 150.0
PREFER_V2R_EVENT = "CMD_RECEIVED"   # 或 "CMD_SENT_BY_NRF"
MICRO_SCAN_RANGE = 0.5
MICRO_SCAN_STEP = 0.01

# 运动判定阈值
V_THRESH = 0.08      # m/s 若没有速度列，则用位移阈值
DISP_THRESH = 0.015  # m per sample 备用

# 可选：事件保持（心跳）
ENABLE_HOLD = True
HOLD_MS = 400.0  # 事件后 hold 的时间窗口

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

def nz_ratio(arr):
    arr = np.asarray(arr, float)
    return 1.0 - float(np.mean(np.isnan(arr))) if arr.size else 0.0

def describe(name, t):
    t = np.asarray(t, float)
    t = t[np.isfinite(t)]
    if t.size == 0: return f"{name}: N=0"
    return f"{name}: N={t.size}, range=[{t.min():.3f},{t.max():.3f}] span={t.max()-t.min():.3f}s"

def scan_best_shift(base_t, other_t, window_ms, scan_range=0.5, step=0.01):
    if len(other_t) == 0: return 0.0, 0.0
    shifts = np.arange(-scan_range, scan_range + 1e-12, step)
    best_shift, best_hit = 0.0, -1.0
    ones = np.ones_like(other_t)
    for s in shifts:
        hit = nz_ratio(nearest_join(base_t, other_t + s, ones, window_ms))
        if hit > best_hit:
            best_hit, best_shift = hit, s
    return best_shift, best_hit

def compute_moving_mask(df_pose):
    t = df_pose['ros_time_epoch_s'].astype(float).to_numpy()
    # 优先使用速度列（若存在）
    vx = df_pose.get('vx_mps'); vy = df_pose.get('vy_mps')
    if vx is not None and vy is not None:
        v = np.sqrt(pd.to_numeric(vx, errors='coerce')**2 + pd.to_numeric(vy, errors='coerce')**2).to_numpy()
        moving = (v >= V_THRESH)
    else:
        # 用相邻位姿位移估计
        x = pd.to_numeric(df_pose.get('x'), errors='coerce').to_numpy()
        y = pd.to_numeric(df_pose.get('y'), errors='coerce').to_numpy()
        disp = np.hypot(np.diff(x), np.diff(y))
        disp = np.r_[disp[:1], disp]  # 对齐长度
        moving = (disp >= DISP_THRESH)
    # 简单平滑（去抖）：3点中值滤波
    from scipy.signal import medfilt
    try:
        moving_sm = medfilt(moving.astype(float), kernel_size=5) > 0.5
    except Exception:
        moving_sm = moving
    return t, moving_sm

def apply_hold(base_t, event_t, values, hold_ms):
    # 构造 step-hold 序列：每个事件的值在其后 hold_ms 内保持
    hold_s = hold_ms / 1000.0
    out = np.full(base_t.size, np.nan, float)
    if event_t.size == 0: return out
    j = 0
    last_val = np.nan
    last_expire = -np.inf
    for i, tb in enumerate(base_t):
        # 推进事件指针
        while j < event_t.size and event_t[j] <= tb:
            last_val = values[j]
            last_expire = event_t[j] + hold_s
            j += 1
        if tb <= last_expire:
            out[i] = last_val
    return out

def main():
    # 1) 基准 pose
    df_pose = pd.read_csv(FILES['pose_csv'])
    base_t = df_pose['ros_time_epoch_s'].astype(float).values
    base_t.sort()
    print(describe("BASE (epoch)", base_t))

    # 运动状态
    t_pose, moving_mask = compute_moving_mask(df_pose)
    # 将 moving_mask 重新采样到排序后的 base_t（简单最近邻）
    moving_mask_interp = nearest_join(base_t, t_pose, moving_mask.astype(float), window_ms=1000.0)
    moving_mask_interp = np.nan_to_num(moving_mask_interp) > 0.5

    # 2) V2R：读取+桥接
    df_v2r = pd.read_csv(FILES['v2r_csv'], comment='#')
    if 'event_type' in df_v2r.columns and PREFER_V2R_EVENT:
        df_v2r = df_v2r[df_v2r['event_type'] == PREFER_V2R_EVENT]
    if 'sequence_id' in df_v2r.columns:
        df_v2r = df_v2r.sort_values(['sequence_id','wall_time'], na_position='last').drop_duplicates('sequence_id', keep='last')

    wall = pd.to_numeric(df_v2r.get('wall_time'), errors='coerce')
    ros175 = pd.to_numeric(df_v2r.get('ros_time'), errors='coerce')
    pc699 = pd.to_numeric(df_v2r.get('pc_time'), errors='coerce')

    T0_epoch_from_pc = np.nan
    if wall.notna().any() and pc699.notna().any():
        T0_epoch_from_pc = float((wall - pc699).dropna().median())
        print(f"[bridge] T0_epoch_from_pc={T0_epoch_from_pc:.6f}")

    v2r_epoch = pd.to_numeric(df_v2r['wall_time'], errors='coerce').to_numpy(float)
    lat_v2r_col = next((c for c in ['serial_latency_ms','e2e_latency_ms','delay_ms'] if c in df_v2r.columns), None)
    v2r_lat = pd.to_numeric(df_v2r[lat_v2r_col], errors='coerce').astype(float).to_numpy()
    m = np.isfinite(v2r_epoch) & np.isfinite(v2r_lat)
    v2r_epoch, v2r_lat = v2r_epoch[m], v2r_lat[m]
    idx = np.argsort(v2r_epoch); v2r_epoch, v2r_lat = v2r_epoch[idx], v2r_lat[idx]
    print(describe("V2R(epoch)", v2r_epoch))

    # 3) Planner：247 → epoch（沿用你已有桥）
    df_pln = pd.read_csv(FILES['planner_csv'])
    pln_247 = pd.to_numeric(df_pln['ros_time'], errors='coerce').astype(float)
    lat_pln_col = next((c for c in ['delta_planner_ms','planner_delay_ms','planner_latency_ms','latency_ms'] if c in df_pln.columns), None)
    pln_lat = pd.to_numeric(df_pln[lat_pln_col], errors='coerce').astype(float).values

    # 用 v2r 的中位时间估一个粗平移（如果你已有更精确的 T0_epoch_247，可替换）
    T0_epoch_247 = float(np.nanmedian(v2r_epoch) - np.nanmedian(pln_247))
    pln_epoch = (pln_247 + T0_epoch_247).to_numpy(float)
    m = np.isfinite(pln_epoch) & np.isfinite(pln_lat)
    pln_epoch, pln_lat = pln_epoch[m], pln_lat[m]
    idx = np.argsort(pln_epoch); pln_epoch, pln_lat = pln_epoch[idx], pln_lat[idx]
    print(describe("PLN(epoch)", pln_epoch))

    # 4) R2V：mono + T0_pc
    df_r2v = pd.read_csv(FILES['r2v_csv'])
    r2v_mono = pd.to_numeric(df_r2v.get('ros_time'), errors='coerce')
    if not np.isfinite(T0_epoch_from_pc):
        raise RuntimeError("Need T0_epoch_from_pc to map R2V mono to epoch.")
    r2v_epoch = (r2v_mono + T0_epoch_from_pc).to_numpy(float)
    lat_r2v_col = next((c for c in ['delta_r2v_ms','R2V_Total_ms','DeltaT_R2V_ms'] if c in df_r2v.columns), None)
    r2v_lat = pd.to_numeric(df_r2v[lat_r2v_col], errors='coerce').astype(float).to_numpy()
    m = np.isfinite(r2v_epoch) & np.isfinite(r2v_lat)
    r2v_epoch, r2v_lat = r2v_epoch[m], r2v_lat[m]
    idx = np.argsort(r2v_epoch); r2v_epoch, r2v_lat = r2v_epoch[idx], r2v_lat[idx]
    print(describe("R2V(epoch)", r2v_epoch))

    # 5) 微调扫描
    shift_r2v, _ = scan_best_shift(base_t, r2v_epoch, WINDOW_MS, MICRO_SCAN_RANGE, MICRO_SCAN_STEP)
    shift_pln, _ = scan_best_shift(base_t, pln_epoch, WINDOW_MS, MICRO_SCAN_RANGE, MICRO_SCAN_STEP)
    shift_v2r, _ = scan_best_shift(base_t, v2r_epoch, WINDOW_MS, MICRO_SCAN_RANGE, MICRO_SCAN_STEP)
    r2v_epoch += shift_r2v
    pln_epoch += shift_pln
    v2r_epoch += shift_v2r
    print(f"[micro-scan] shifts(s): R2V={shift_r2v:+.3f}, PLN={shift_pln:+.3f}, V2R={shift_v2r:+.3f}")

    # 6) 最近邻命中（原始）
    aligned_r2v = nearest_join(base_t, r2v_epoch, r2v_lat, WINDOW_MS)
    aligned_pln = nearest_join(base_t, pln_epoch, pln_lat, WINDOW_MS)
    aligned_v2r = nearest_join(base_t, v2r_epoch, v2r_lat, WINDOW_MS)

    # 7) 可选：事件保持（心跳）
    if ENABLE_HOLD:
        held_r2v = apply_hold(base_t, r2v_epoch, r2v_lat, HOLD_MS)
        held_v2r = apply_hold(base_t, v2r_epoch, v2r_lat, HOLD_MS)
        # 仅在原始未命中时，用 hold 值回填
        aligned_r2v_hold = np.where(np.isfinite(aligned_r2v), aligned_r2v, held_r2v)
        aligned_v2r_hold = np.where(np.isfinite(aligned_v2r), aligned_v2r, held_v2r)
    else:
        aligned_r2v_hold = aligned_r2v.copy()
        aligned_v2r_hold = aligned_v2r.copy()

    # 8) 统计 overall 与 moving
    def two_ratios(arr):
        overall = nz_ratio(arr)
        moving = nz_ratio(arr[moving_mask_interp])
        return overall, moving

    r2v_overall, r2v_moving = two_ratios(aligned_r2v)
    v2r_overall, v2r_moving = two_ratios(aligned_v2r)
    pln_overall, pln_moving = two_ratios(aligned_pln)

    r2v_overall_h, r2v_moving_h = two_ratios(aligned_r2v_hold)
    v2r_overall_h, v2r_moving_h = two_ratios(aligned_v2r_hold)

    print(f"[hit overall] window=±{int(WINDOW_MS)}ms → R2V={r2v_overall:.1%} (hold {r2v_overall_h:.1%}), "
          f"PLN={pln_overall:.1%}, V2R={v2r_overall:.1%} (hold {v2r_overall_h:.1%})")
    print(f"[hit moving ] window=±{int(WINDOW_MS)}ms → R2V={r2v_moving:.1%} (hold {r2v_moving_h:.1%}), "
          f"PLN={pln_moving:.1%}, V2R={v2r_moving:.1%} (hold {v2r_moving_h:.1%})")

    # 9) 出图：命中掩码 + 静止区间
    t0 = base_t[0]
    def plot_masks(arr_dict, fname):
        plt.figure(figsize=(11,3.2))
        # 静止区间条带
        miss_segments = []
        is_still = ~moving_mask_interp
        # 合并相邻still段
        idx = np.where(np.diff(is_still.astype(int)) != 0)[0] + 1
        segments = np.split(is_still, idx)
        t_segments = np.split(base_t, idx)
        for seg, ts in zip(segments, t_segments):
            if seg[0]:
                plt.axvspan(ts[0]-t0, ts[-1]-t0, color='lightgray', alpha=0.3, lw=0)
        # 各链路命中
        ybase = 0.0
        yticks = []
        ylabels = []
        colors = {'R2V':'#1f77b4','PLN':'#ff7f0e','V2R':'#2ca02c'}
        for name, arr in arr_dict.items():
            m = np.isfinite(arr).astype(float)
            plt.plot(base_t - t0, m + ybase, drawstyle='steps-mid', color=colors.get(name,'k'), lw=1.6, label=name)
            yticks.append(ybase)
            ylabels.append(name)
            ybase += 1.2
        plt.yticks(yticks, ylabels)
        plt.xlabel('time since start (s)')
        plt.title(f'Hit masks (gray=still) window ±{int(WINDOW_MS)} ms')
        plt.grid(True, axis='x', alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(OUT_DIR, fname), dpi=180)
        plt.close()
        print(f"[plot] saved: {os.path.join(OUT_DIR, fname)}")

    plot_masks({'V2R': aligned_v2r, 'PLN': aligned_pln, 'R2V': aligned_r2v}, 'hit_masks_overall.png')
    plot_masks({'V2R': aligned_v2r_hold, 'PLN': aligned_pln, 'R2V': aligned_r2v_hold}, 'hit_masks_with_hold.png')

    # 10) 保存指标
    metrics = {
        'window_ms': WINDOW_MS,
        'v_thresh_mps': V_THRESH,
        'disp_thresh_m': DISP_THRESH,
        'enable_hold': ENABLE_HOLD,
        'hold_ms': HOLD_MS,
        'overall': {'R2V': r2v_overall, 'PLN': pln_overall, 'V2R': v2r_overall},
        'overall_with_hold': {'R2V': r2v_overall_h, 'V2R': v2r_overall_h},
        'moving': {'R2V': r2v_moving, 'PLN': pln_moving, 'V2R': v2r_moving},
        'moving_with_hold': {'R2V': r2v_moving_h, 'V2R': v2r_moving_h},
    }
    pd.Series(metrics).to_json(os.path.join(OUT_DIR, "metrics_moving.json"), indent=2)
    print(f"[OK] saved metrics and plots to {OUT_DIR}")

if __name__ == "__main__":
    main()