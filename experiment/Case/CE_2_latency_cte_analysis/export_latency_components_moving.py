#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# 路径配置（按你的会话修改）
BASE_DIR = "./data/20250820_193054"
OUT_ROOT = "./results/diag_20250820_193054_unified_epoch"
OUT_DIR = os.path.join(OUT_ROOT, "moving_only")
os.makedirs(OUT_DIR, exist_ok=True)

FILES = {
    'pose_csv': os.path.join(BASE_DIR, "transformed_pose_20250820_192918.csv"),
    'r2v_csv': os.path.join(BASE_DIR, "r2v_latency_20250820_193152.csv"),
    'planner_csv': os.path.join(BASE_DIR, "planner_timing_20250820_193152.csv"),
    'v2r_csv': os.path.join(BASE_DIR, "transceiver_latency_20250820_193054.csv"),
    'tracking_csv': os.path.join(BASE_DIR, "tracking_error_20250820_193152.csv"),
}

# 参数
WINDOW_MS = 150.0
PREFER_V2R_EVENT = "CMD_RECEIVED"  # 或 "CMD_SENT_BY_NRF"
MICRO_SCAN_RANGE = 0.5
MICRO_SCAN_STEP = 0.01

V_THRESH = 0.08      # m/s
DISP_THRESH = 0.015  # m/样本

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

def describe(name, t):
    t = np.asarray(t, float); t = t[np.isfinite(t)]
    if t.size == 0: return f"{name}: N=0"
    return f"{name}: N={t.size}, range=[{t.min():.3f},{t.max():.3f}] span={t.max()-t.min():.3f}s"

def compute_moving_mask(df_pose):
    t = df_pose['ros_time_epoch_s'].astype(float).to_numpy()
    vx = df_pose.get('vx_mps'); vy = df_pose.get('vy_mps')
    if vx is not None and vy is not None:
        v = np.sqrt(pd.to_numeric(vx, errors='coerce')**2 + pd.to_numeric(vy, errors='coerce')**2).to_numpy()
        moving = (v >= V_THRESH)
    else:
        x = pd.to_numeric(df_pose.get('x'), errors='coerce').to_numpy()
        y = pd.to_numeric(df_pose.get('y'), errors='coerce').to_numpy()
        disp = np.hypot(np.diff(x), np.diff(y))
        disp = np.r_[disp[:1], disp]
        moving = (disp >= DISP_THRESH)
    # 3点中值滤波去抖
    try:
        from scipy.signal import medfilt
        moving_sm = medfilt(moving.astype(float), kernel_size=5) > 0.5
    except Exception:
        moving_sm = moving
    return t, moving_sm

def main():
    # 0) 基准 pose 与运动掩码
    df_pose = pd.read_csv(FILES['pose_csv'])
    base_t = df_pose['ros_time_epoch_s'].astype(float).values
    order = np.argsort(base_t)
    base_t = base_t[order]
    print(describe("BASE (epoch)", base_t))

    t_pose, moving_mask_pose = compute_moving_mask(df_pose)
    # 将 moving_mask 采样到排序后的 base_t
    moving_mask = nearest_join(base_t, t_pose, moving_mask_pose.astype(float), window_ms=1000.0)
    moving_mask = np.nan_to_num(moving_mask) > 0.5

    # 1) V2R：读取、筛选、桥接
    df_v2r = pd.read_csv(FILES['v2r_csv'], comment='#')
    if 'event_type' in df_v2r.columns and PREFER_V2R_EVENT:
        df_v2r = df_v2r[df_v2r['event_type'] == PREFER_V2R_EVENT]
    if 'sequence_id' in df_v2r.columns:
        df_v2r = df_v2r.sort_values(['sequence_id','wall_time'], na_position='last').drop_duplicates('sequence_id', keep='last')

    wall = pd.to_numeric(df_v2r.get('wall_time'), errors='coerce')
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

    # 2) Planner：247 → epoch（粗平移或替换为你更精确的 T0）
    df_pln = pd.read_csv(FILES['planner_csv'])
    pln_247 = pd.to_numeric(df_pln['ros_time'], errors='coerce').astype(float)
    lat_pln_col = next((c for c in ['delta_planner_ms','planner_delay_ms','planner_latency_ms','latency_ms'] if c in df_pln.columns), None)
    pln_lat = pd.to_numeric(df_pln[lat_pln_col], errors='coerce').astype(float).values
    T0_epoch_247 = float(np.nanmedian(v2r_epoch) - np.nanmedian(pln_247))
    pln_epoch = (pln_247 + T0_epoch_247).to_numpy(float)
    m = np.isfinite(pln_epoch) & np.isfinite(pln_lat)
    pln_epoch, pln_lat = pln_epoch[m], pln_lat[m]
    idx = np.argsort(pln_epoch); pln_epoch, pln_lat = pln_epoch[idx], pln_lat[idx]
    print(describe("PLN(epoch)", pln_epoch))

    # 3) R2V：mono + T0_pc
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

    # 4) 微调扫描
    def micro_shift(t): 
        s, _ = scan_best_shift(base_t, t, WINDOW_MS, MICRO_SCAN_RANGE, MICRO_SCAN_STEP); 
        return s
    shift_r2v = micro_shift(r2v_epoch)
    shift_pln = micro_shift(pln_epoch)
    shift_v2r = micro_shift(v2r_epoch)
    r2v_epoch += shift_r2v
    pln_epoch += shift_pln
    v2r_epoch += shift_v2r
    print(f"[micro-scan] shifts(s): R2V={shift_r2v:+.3f}, PLN={shift_pln:+.3f}, V2R={shift_v2r:+.3f}")

    # 5) 最近邻对齐（得到三个组件的 latency）
    aligned_r2v = nearest_join(base_t, r2v_epoch, r2v_lat, WINDOW_MS)
    aligned_pln = nearest_join(base_t, pln_epoch, pln_lat, WINDOW_MS)
    aligned_v2r = nearest_join(base_t, v2r_epoch, v2r_lat, WINDOW_MS)

    # 6) 仅保留运动段
    r2v_m = np.where(moving_mask, aligned_r2v, np.nan)
    pln_m = np.where(moving_mask, aligned_pln, np.nan)
    v2r_m = np.where(moving_mask, aligned_v2r, np.nan)
    total_m = r2v_m + pln_m + v2r_m

    # 7) 导出 CSV
    out_csv = os.path.join(OUT_DIR, "aligned_components.csv")
    pd.DataFrame({
        'ros_time_epoch_s': base_t,
        'r2v_ms': r2v_m,
        'pln_ms': pln_m,
        'v2r_ms': v2r_m,
        'total_ms': total_m
    }).to_csv(out_csv, index=False)
    print(f"[OK] saved components CSV: {out_csv}")

    # 8) 可视化：时间序列（仅运动段）
    try:
        t0 = base_t[0]
        plt.figure(figsize=(12,4))
        # 仅绘制运动时刻的点，非运动段为空
        for y, label, color in [(r2v_m, 'R2V', '#1f77b4'),
                                (pln_m, 'PLN', '#ff7f0e'),
                                (v2r_m, 'V2R', '#2ca02c'),
                                (total_m, 'TOTAL', '#9467bd')]:
            msk = np.isfinite(y)
            if msk.any():
                plt.plot(base_t[msk]-t0, y[msk], '.', markersize=3.5, alpha=0.8, label=label, color=color)
                # 连线以便趋势可见
                plt.plot(base_t[msk]-t0, y[msk], '-', linewidth=0.8, alpha=0.4, color=color)
        plt.xlabel('time since start (s)')
        plt.ylabel('latency (ms)')
        plt.title(f'Latency components (moving only) window ±{int(WINDOW_MS)} ms')
        plt.grid(True, alpha=0.3)
        plt.legend(ncol=4, fontsize=9)
        plt.tight_layout()
        out_png = os.path.join(OUT_DIR, "latency_components_timeseries.png")
        plt.savefig(out_png, dpi=180)
        plt.close()
        print(f"[plot] saved: {out_png}")
    except Exception as e:
        print(f"[plot] failed components_timeseries: {e}")

    # 9) 叠加面积图（可读性强，显示贡献）
    try:
        t0 = base_t[0]
        # 面积图要求 NaN 变 0（但只在运动段绘制），非运动段我们保持空白：用mask让其不显示
        msk = np.isfinite(total_m)
        if msk.any():
            tt = base_t[msk] - t0
            r2v_s = np.nan_to_num(r2v_m[msk], nan=0.0)
            pln_s = np.nan_to_num(pln_m[msk], nan=0.0)
            v2r_s = np.nan_to_num(v2r_m[msk], nan=0.0)
            plt.figure(figsize=(12,4))
            plt.stackplot(tt, r2v_s, pln_s, v2r_s, labels=['R2V','PLN','V2R'],
                          colors=['#1f77b4','#ff7f0e','#2ca02c'], alpha=0.8)
            plt.plot(tt, r2v_s + pln_s + v2r_s, color='#9467bd', lw=1.2, label='TOTAL')
            plt.xlabel('time since start (s)')
            plt.ylabel('latency (ms)')
            plt.title('Stacked components (moving only)')
            plt.grid(True, alpha=0.3)
            plt.legend(ncol=4, fontsize=9)
            plt.tight_layout()
            out_png2 = os.path.join(OUT_DIR, "stacked_area_components.png")
            plt.savefig(out_png2, dpi=180)
            plt.close()
            print(f"[plot] saved: {out_png2}")
        else:
            print("[plot] no moving samples to plot stacked area.")
    except Exception as e:
        print(f"[plot] failed stacked_area: {e}")

    # 10) 汇总一些统计（运动段）
    def stats(y):
        y = y[np.isfinite(y)]
        if y.size == 0: return {'N':0}
        return {
            'N': int(y.size),
            'mean_ms': float(np.mean(y)),
            'p50_ms': float(np.percentile(y, 50)),
            'p90_ms': float(np.percentile(y, 90)),
            'max_ms': float(np.max(y))
        }
    metrics = {
        'window_ms': WINDOW_MS,
        'moving_samples': int(np.isfinite(total_m).sum()),
        'R2V': stats(r2v_m),
        'PLN': stats(pln_m),
        'V2R': stats(v2r_m),
        'TOTAL': stats(total_m),
        'micro_shifts_s': {'R2V': float(shift_r2v), 'PLN': float(shift_pln), 'V2R': float(shift_v2r)}
    }
    pd.Series(metrics).to_json(os.path.join(OUT_DIR, "components_metrics.json"), indent=2)
    print(f"[OK] saved metrics to {OUT_DIR}")

if __name__ == "__main__":
    main()