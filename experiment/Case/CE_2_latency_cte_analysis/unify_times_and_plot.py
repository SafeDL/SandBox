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
WINDOW_MS = 150.0           # 最近邻窗口（可调：100/150/200）
PREFER_V2R_EVENT = "CMD_RECEIVED"   # 或 "CMD_SENT_BY_NRF"
MICRO_SCAN_RANGE = 0.5      # 微调偏移扫描范围 ±s
MICRO_SCAN_STEP = 0.01      # 扫描步长 s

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
    for s in shifts:
        hit = nz_ratio(nearest_join(base_t, other_t + s, np.ones_like(other_t), window_ms))
        if hit > best_hit:
            best_hit, best_shift = hit, s
    return best_shift, best_hit

def main():
    # 基准：transformed_pose 的 epoch
    df_pose = pd.read_csv(FILES['pose_csv'])
    base_t = df_pose['ros_time_epoch_s'].astype(float).values
    base_t.sort()
    print(describe("BASE (epoch)", base_t))

    # 载入 V2R，建立桥梁 T0
    df_v2r = pd.read_csv(FILES['v2r_csv'], comment='#')
    # 事件筛选与去重
    if 'event_type' in df_v2r.columns:
        if PREFER_V2R_EVENT:
            df_v2r = df_v2r[df_v2r['event_type'] == PREFER_V2R_EVENT]
    if 'sequence_id' in df_v2r.columns:
        df_v2r = df_v2r.sort_values(['sequence_id','wall_time'], na_position='last')
        df_v2r = df_v2r.drop_duplicates('sequence_id', keep='last')

    wall = pd.to_numeric(df_v2r.get('wall_time'), errors='coerce')
    ros175 = pd.to_numeric(df_v2r.get('ros_time'), errors='coerce')
    pc699 = pd.to_numeric(df_v2r.get('pc_time'), errors='coerce')

    T0_epoch_from_ros175 = np.nan
    T0_epoch_from_pc = np.nan
    if wall.notna().any() and ros175.notna().any():
        T0_epoch_from_ros175 = float((wall - ros175).dropna().median())
        print(f"[bridge] T0_epoch_from_ros175={T0_epoch_from_ros175:.6f}")
    if wall.notna().any() and pc699.notna().any():
        T0_epoch_from_pc = float((wall - pc699).dropna().median())
        print(f"[bridge] T0_epoch_from_pc={T0_epoch_from_pc:.6f}")

    # V2R: 直接用 wall_time
    v2r_epoch = wall.to_numpy(float)
    lat_v2r_col = next((c for c in ['serial_latency_ms','e2e_latency_ms','delay_ms'] if c in df_v2r.columns), None)
    v2r_lat = pd.to_numeric(df_v2r[lat_v2r_col], errors='coerce').astype(float).values
    m = np.isfinite(v2r_epoch) & np.isfinite(v2r_lat)
    v2r_epoch = v2r_epoch[m]; v2r_lat = v2r_lat[m]
    idx = np.argsort(v2r_epoch); v2r_epoch = v2r_epoch[idx]; v2r_lat = v2r_lat[idx]
    print(describe("V2R(epoch)", v2r_epoch))

    # Planner: 247 系 -> epoch（用 tracking+pc 桥估计 T0）
    df_pln = pd.read_csv(FILES['planner_csv'])
    df_tr = pd.read_csv(FILES['tracking_csv']) if os.path.exists(FILES['tracking_csv']) else pd.DataFrame()
    pln_247 = pd.to_numeric(df_pln['ros_time'], errors='coerce').astype(float)
    lat_pln_col = next((c for c in ['delta_planner_ms','planner_delay_ms','planner_latency_ms','latency_ms'] if c in df_pln.columns), None)
    pln_lat = pd.to_numeric(df_pln[lat_pln_col], errors='coerce').astype(float).values

    T0_epoch_247 = np.nan
    if not df_tr.empty and 'ros_time' in df_tr.columns and 'timestamp_monotonic_ns' in df_tr.columns and np.isfinite(T0_epoch_from_pc):
        tr_247 = pd.to_numeric(df_tr['ros_time'], errors='coerce').astype(float)
        tr_mono_s = pd.to_numeric(df_tr['timestamp_monotonic_ns'], errors='coerce') * 1e-9
        tr_epoch_est = tr_mono_s + T0_epoch_from_pc
        T0_epoch_247 = float(np.nanmedian(tr_epoch_est - tr_247))
        print(f"[bridge] T0_epoch_247={T0_epoch_247:.6f} (via tracking+pc)")
    if not np.isfinite(T0_epoch_247):
        # 回退：粗略估计
        T0_epoch_247 = float(np.nanmedian(v2r_epoch) - np.nanmedian(pln_247))
        print(f"[fallback] T0_epoch_247={T0_epoch_247:.6f}")

    pln_epoch = (pln_247 + T0_epoch_247).to_numpy(float)
    m = np.isfinite(pln_epoch) & np.isfinite(pln_lat)
    pln_epoch = pln_epoch[m]; pln_lat = pln_lat[m]
    idx = np.argsort(pln_epoch); pln_epoch = pln_epoch[idx]; pln_lat = pln_lat[idx]
    print(describe("PLN(epoch)", pln_epoch))

    # R2V: 用 mono(699xxx)+T0_pc
    df_r2v = pd.read_csv(FILES['r2v_csv'])
    r2v_mono = pd.to_numeric(df_r2v.get('ros_time'), errors='coerce')
    if not np.isfinite(T0_epoch_from_pc):
        raise RuntimeError("Need T0_epoch_from_pc to map R2V mono to epoch.")
    r2v_epoch = (r2v_mono + T0_epoch_from_pc).to_numpy(float)
    lat_r2v_col = next((c for c in ['delta_r2v_ms','R2V_Total_ms','DeltaT_R2V_ms'] if c in df_r2v.columns), None)
    r2v_lat = pd.to_numeric(df_r2v[lat_r2v_col], errors='coerce').astype(float).values
    m = np.isfinite(r2v_epoch) & np.isfinite(r2v_lat)
    r2v_epoch = r2v_epoch[m]; r2v_lat = r2v_lat[m]
    idx = np.argsort(r2v_epoch); r2v_epoch = r2v_epoch[idx]; r2v_lat = r2v_lat[idx]
    print(describe("R2V(epoch)", r2v_epoch))

    # 微调扫描
    shift_r2v, hit_r2v_scan = scan_best_shift(base_t, r2v_epoch, WINDOW_MS, MICRO_SCAN_RANGE, MICRO_SCAN_STEP)
    shift_pln, hit_pln_scan = scan_best_shift(base_t, pln_epoch, WINDOW_MS, MICRO_SCAN_RANGE, MICRO_SCAN_STEP)
    shift_v2r, hit_v2r_scan = scan_best_shift(base_t, v2r_epoch, WINDOW_MS, MICRO_SCAN_RANGE, MICRO_SCAN_STEP)
    print(f"[micro-scan] best shifts (s): R2V={shift_r2v:+.3f}, PLN={shift_pln:+.3f}, V2R={shift_v2r:+.3f}")

    # 对齐
    aligned_r2v = nearest_join(base_t, r2v_epoch + shift_r2v, r2v_lat, WINDOW_MS)
    aligned_pln = nearest_join(base_t, pln_epoch + shift_pln, pln_lat, WINDOW_MS)
    aligned_v2r = nearest_join(base_t, v2r_epoch + shift_v2r, v2r_lat, WINDOW_MS)

    hit_r2v = nz_ratio(aligned_r2v)
    hit_pln = nz_ratio(aligned_pln)
    hit_v2r = nz_ratio(aligned_v2r)
    print(f"[hit] window=±{WINDOW_MS:.0f}ms → R2V={hit_r2v:.1%}, PLN={hit_pln:.1%}, V2R={hit_v2r:.1%}")

    # 保存 aligned CSV
    out_aligned = os.path.join(OUT_DIR, "aligned")
    os.makedirs(out_aligned, exist_ok=True)
    pd.DataFrame({'ros_time_epoch_s': base_t, 'r2v_ms': aligned_r2v}).to_csv(os.path.join(out_aligned, "aligned_R2V.csv"), index=False)
    pd.DataFrame({'ros_time_epoch_s': base_t, 'pln_ms': aligned_pln}).to_csv(os.path.join(out_aligned, "aligned_PLN.csv"), index=False)
    pd.DataFrame({'ros_time_epoch_s': base_t, 'v2r_ms': aligned_v2r}).to_csv(os.path.join(out_aligned, "aligned_V2R.csv"), index=False)

    # 生成命中散点图（沿时间轴）
    try:
        t0 = base_t[0]
        plt.figure(figsize=(11,4))
        for tag, arr, color in [('R2V', aligned_r2v, '#1f77b4'),
                                ('PLN', aligned_pln, '#ff7f0e'),
                                ('V2R', aligned_v2r, '#2ca02c')]:
            m = np.isfinite(arr)
            if m.any():
                plt.scatter(base_t[m]-t0, arr[m], s=8, alpha=0.65, label=f'{tag} hit', c=color, edgecolors='none')
        plt.xlabel('time since start (s)')
        plt.ylabel('latency (ms)')
        plt.title(f'Aligned hits (window ±{int(WINDOW_MS)} ms)')
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(OUT_DIR, 'aligned_hits.png'), dpi=180)
        plt.close()
        print(f"[plot] saved: {os.path.join(OUT_DIR, 'aligned_hits.png')}")
    except Exception as e:
        print(f"[plot] failed aligned_hits: {e}")

    # 命中掩码条形图：命中为1，未命中为0
    try:
        plt.figure(figsize=(11,2.8))
        for i, (name, arr, color) in enumerate([('R2V', aligned_r2v, '#1f77b4'),
                                                ('PLN', aligned_pln, '#ff7f0e'),
                                                ('V2R', aligned_v2r, '#2ca02c')]):
            m = np.isfinite(arr).astype(float)
            plt.plot(base_t - t0, m + i*1.2, drawstyle='steps-mid', color=color, linewidth=1.5, label=name)
        plt.yticks([0,1.2,2.4], ['R2V','PLN','V2R'])
        plt.xlabel('time since start (s)')
        plt.title('Hit masks over time (1=hit, 0=miss)')
        plt.grid(True, axis='x', alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(OUT_DIR, 'hit_masks.png'), dpi=180)
        plt.close()
        print(f"[plot] saved: {os.path.join(OUT_DIR, 'hit_masks.png')}")
    except Exception as e:
        print(f"[plot] failed hit_masks: {e}")

    # delta_total 时间序列
    try:
        delta_total = aligned_r2v + aligned_pln + aligned_v2r
        plt.figure(figsize=(11,4))
        m = np.isfinite(delta_total)
        plt.scatter(base_t[m]-t0, delta_total[m], s=6, alpha=0.6, c='#9467bd', label='delta_total')
        plt.xlabel('time since start (s)')
        plt.ylabel('total latency (ms)')
        cov = nz_ratio(delta_total)
        plt.title(f'delta_total over time (coverage={cov:.1%})')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(OUT_DIR, 'delta_total_series.png'), dpi=180)
        plt.close()
        print(f"[plot] saved: {os.path.join(OUT_DIR, 'delta_total_series.png')}")
    except Exception as e:
        print(f"[plot] failed delta_total_series: {e}")

if __name__ == "__main__":
    main()