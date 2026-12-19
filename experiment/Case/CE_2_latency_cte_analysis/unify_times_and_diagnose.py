#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# unify_times_and_diagnose.py
# 将 R2V/Planner/V2R 统一映射到 epoch 秒，与 transformed_pose 对齐并输出诊断

import os
import numpy as np
import pandas as pd

BASE_DIR = "./data/20250820_193054"
OUT_DIR = "./results/diag_20250820_193054_unified_epoch"
os.makedirs(OUT_DIR, exist_ok=True)

# 文件路径
FILES = {
    'path_csv': os.path.join(BASE_DIR, "path_20250820_192918.csv"),              # 由脚本1导出的
    'traj_csv': os.path.join(BASE_DIR, "trajectory_20250820_192918.csv"),        # 由脚本1导出的
    'pose_csv': os.path.join(BASE_DIR, "transformed_pose_20250820_192918.csv"),  # 由脚本1导出的
    'r2v_csv': os.path.join(BASE_DIR, "r2v_latency_20250820_193152.csv"),
    'planner_csv': os.path.join(BASE_DIR, "planner_timing_20250820_193152.csv"),
    'v2r_csv': os.path.join(BASE_DIR, "transceiver_latency_20250820_193054.csv"),
    'tracking_csv': os.path.join(BASE_DIR, "tracking_error_20250820_193152.csv"),
}

def nearest_join(base_times, other_times, other_values, window_ms):
    base_times = np.asarray(base_times, float)
    other_times = np.asarray(other_times, float)
    other_values = np.asarray(other_values, float)
    res = np.full(base_times.size, np.nan, float)
    if other_times.size == 0:
        return res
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

def main():
    # 0) 载入 epoch 基准：transformed_pose.csv
    df_pose = pd.read_csv(FILES['pose_csv'])
    if 'ros_time_epoch_s' not in df_pose.columns:
        raise RuntimeError("pose CSV must include ros_time_epoch_s.")
    base_t = df_pose['ros_time_epoch_s'].astype(float).values
    base_t.sort()
    print(describe("BASE (epoch)", base_t))

    # 1) 载入 V2R（桥梁：wall_time 和 ros_time、pc_time）
    df_v2r = pd.read_csv(FILES['v2r_csv'], comment='#')
    # 清理 meta 行
    if 'event_type' in df_v2r.columns:
        df_v2r = df_v2r[~df_v2r['event_type'].astype(str).str.startswith('#meta', na=False)]
    # 需要这些列
    need_cols_any = [
        ('wall_time', ['wall_time']),
        ('ros_time', ['ros_time']),
        ('pc_time', ['pc_time'])
    ]
    for label, cands in need_cols_any:
        if not any(c in df_v2r.columns for c in cands):
            print(f"[WARN] V2R missing {label} candidates {cands}")
    wall = pd.to_numeric(df_v2r.get('wall_time'), errors='coerce')
    ros175 = pd.to_numeric(df_v2r.get('ros_time'), errors='coerce')
    pc699 = pd.to_numeric(df_v2r.get('pc_time'), errors='coerce')

    # 估计两个平移：wall - ros175，wall - pc699
    T0_epoch_from_ros175 = np.nan
    T0_epoch_from_pc = np.nan
    if wall.notna().any() and ros175.notna().any():
        tmp = (wall - ros175).dropna()
        if not tmp.empty:
            T0_epoch_from_ros175 = float(tmp.median())
            print(f"[bridge] T0_epoch_from_ros175 = wall_time - ros_time = {T0_epoch_from_ros175:.6f}s")
    if wall.notna().any() and pc699.notna().any():
        tmp = (wall - pc699).dropna()
        if not tmp.empty:
            T0_epoch_from_pc = float(tmp.median())
            print(f"[bridge] T0_epoch_from_pc = wall_time - pc_time = {T0_epoch_from_pc:.6f}s")

    # V2R 时间轴（统一到 epoch）
    # 优先直接 wall_time；否则用 ros_time + T0 或 pc_time + T0
    v2r_epoch = None
    if wall.notna().any():
        v2r_epoch = wall.to_numpy(float)
        print("[v2r] using wall_time as epoch")
    elif ros175.notna().any() and np.isfinite(T0_epoch_from_ros175):
        v2r_epoch = (ros175 + T0_epoch_from_ros175).to_numpy(float)
        print("[v2r] using ros_time + T0_epoch_from_ros175")
    elif pc699.notna().any() and np.isfinite(T0_epoch_from_pc):
        v2r_epoch = (pc699 + T0_epoch_from_pc).to_numpy(float)
        print("[v2r] using pc_time + T0_epoch_from_pc")
    else:
        raise RuntimeError("V2R has no usable time to map to epoch.")

    # 取延迟列（优先 serial_latency_ms，否则 e2e/delay）
    lat_col = next((c for c in ['serial_latency_ms','e2e_latency_ms','delay_ms'] if c in df_v2r.columns), None)
    if not lat_col: raise RuntimeError("V2R missing latency column.")
    v2r_lat = pd.to_numeric(df_v2r[lat_col], errors='coerce').astype(float).values
    m = np.isfinite(v2r_epoch) & np.isfinite(v2r_lat)
    v2r_epoch = v2r_epoch[m]; v2r_lat = v2r_lat[m]
    idx = np.argsort(v2r_epoch); v2r_epoch = v2r_epoch[idx]; v2r_lat = v2r_lat[idx]
    print(describe("V2R(epoch)", v2r_epoch))

    # 2) Planner（原始列：ros_time=247.xxx）
    df_pln = pd.read_csv(FILES['planner_csv'])
    if 'ros_time' not in df_pln.columns and 'ros_time_fixed' in df_pln.columns:
        df_pln['ros_time'] = df_pln['ros_time_fixed']
    if 'ros_time' not in df_pln.columns:
        raise RuntimeError("Planner CSV must include ros_time (247.xxx).")
    pln_247 = pd.to_numeric(df_pln['ros_time'], errors='coerce').astype(float)
    # 构造 T0_epoch_247：优先用 tracking（同属 247 系）
    T0_epoch_247 = np.nan
    if os.path.exists(FILES['tracking_csv']):
        df_tr = pd.read_csv(FILES['tracking_csv'])
        if 'ros_time' in df_tr.columns and 'timestamp_monotonic_ns' in df_tr.columns:
            tr_247 = pd.to_numeric(df_tr['ros_time'], errors='coerce')
            # 尝试通过 V2R 的桥：利用 pc_time ↔ epoch 的 T0，把 tracking 的 monotonic（ns）转为秒并映射到 epoch，再与其 ros_time(247)拟合
            tr_mono_s = pd.to_numeric(df_tr['timestamp_monotonic_ns'], errors='coerce') * 1e-9
            candidates = []
            if np.isfinite(T0_epoch_from_pc):
                # epoch ≈ mono + T0_epoch_from_pc
                tr_epoch_est = tr_mono_s + T0_epoch_from_pc
                # 估计 T0_epoch_247 = median(tr_epoch_est - tr_247)
                t0 = np.nanmedian(tr_epoch_est - tr_247)
                if np.isfinite(t0): candidates.append(t0)
            # 也可尝试用 V2R 的 ros175 桥，如果 tracking 有同系列（通常没有）
            if candidates:
                T0_epoch_247 = float(np.median(candidates))
                print(f"[bridge] T0_epoch_247 estimated via tracking+pc bridge = {T0_epoch_247:.6f}s")
    # 如果上一步没有得到 T0_epoch_247，则退化：用 path/trajectory 的 ros_time_epoch_s 与其 header 的 247 关系估计
    if not np.isfinite(T0_epoch_247) and os.path.exists(FILES['path_csv']):
        df_path = pd.read_csv(FILES['path_csv'])
        if 'ros_time_epoch_s' in df_path.columns:
            # 注意：path/trajectory 的 header stamp 也在 247 系，但 CSV 里只保留了 epoch 列
            # 退化策略：用 transformed_pose 的起点作为 epoch 参考，结合 planner 的范围，粗略估计
            # 更稳妥的方式是让 planner 导出 wall_time；这里给出提示：
            print("[hint] Could not robustly estimate T0_epoch_247. Best practice: add wall_time(epoch) to planner export.")
    if not np.isfinite(T0_epoch_247):
        # 如果仍不可用，尝试直接从 V2R 的 wall_time窗口对应 planner 的 247 窗口中心来估个粗略值（保底）
        # 选法：令 planner 的最小值对应 v2r 的最小 epoch（粗糙），仅为让流程可跑
        T0_epoch_247 = float(np.nanmedian(v2r_epoch) - np.nanmedian(pln_247))
        print(f"[fallback] Rough T0_epoch_247={T0_epoch_247:.6f}s (please add wall_time to planner CSV for precise mapping)")

    pln_epoch = (pln_247 + T0_epoch_247).to_numpy(float)
    lat_pln_col = next((c for c in ['delta_planner_ms','planner_delay_ms','planner_latency_ms','latency_ms'] if c in df_pln.columns), None)
    if not lat_pln_col: raise RuntimeError("Planner missing latency column.")
    pln_lat = pd.to_numeric(df_pln[lat_pln_col], errors='coerce').astype(float).values
    m = np.isfinite(pln_epoch) & np.isfinite(pln_lat)
    pln_epoch = pln_epoch[m]; pln_lat = pln_lat[m]
    idx = np.argsort(pln_epoch); pln_epoch = pln_epoch[idx]; pln_lat = pln_lat[idx]
    print(describe("PLN(epoch)", pln_epoch))

    # 3) R2V（原始列：ros_time=699xxx 或 ros_time_fixed）
    df_r2v = pd.read_csv(FILES['r2v_csv'])
    r2v_epoch = None
    # 优先使用 mono（699xxx）+ T0_epoch_from_pc
    r2v_mono = pd.to_numeric(df_r2v.get('ros_time'), errors='coerce')
    if r2v_mono.notna().any() and np.isfinite(T0_epoch_from_pc):
        r2v_epoch = (r2v_mono + T0_epoch_from_pc).to_numpy(float)
        print("[r2v] using ros_time(mono) + T0_epoch_from_pc")
    # 若有 wall_time/epoch 列直接用（万一存在）
    if r2v_epoch is None and 'wall_time' in df_r2v.columns:
        r2v_epoch = pd.to_numeric(df_r2v['wall_time'], errors='coerce').to_numpy(float)
        print("[r2v] using wall_time")
    # 若 ros_time_fixed 是 epoch（你的样例看起来不像），可尝试判断其量级
    if r2v_epoch is None and 'ros_time_fixed' in df_r2v.columns:
        tmp = pd.to_numeric(df_r2v['ros_time_fixed'], errors='coerce')
        if tmp.notna().any():
            # 判断是否在 1e9 级别（epoch 秒）
            if tmp.median() > 1e8:
                r2v_epoch = tmp.to_numpy(float)
                print("[r2v] using ros_time_fixed as epoch (assumed)")
    if r2v_epoch is None:
        raise RuntimeError("R2V has no usable time to map to epoch (please add wall_time or provide pc_time bridge).")
    lat_r2v_col = next((c for c in ['delta_r2v_ms','R2V_Total_ms','DeltaT_R2V_ms'] if c in df_r2v.columns), None)
    if not lat_r2v_col: raise RuntimeError("R2V missing latency column.")
    r2v_lat = pd.to_numeric(df_r2v[lat_r2v_col], errors='coerce').astype(float).values
    m = np.isfinite(r2v_epoch) & np.isfinite(r2v_lat)
    r2v_epoch = r2v_epoch[m]; r2v_lat = r2v_lat[m]
    idx = np.argsort(r2v_epoch); r2v_epoch = r2v_epoch[idx]; r2v_lat = r2v_lat[idx]
    print(describe("R2V(epoch)", r2v_epoch))

    # 4) 对齐到 transformed_pose 的 epoch 轴
    window_ms = 100.0
    aligned_r2v = nearest_join(base_t, r2v_epoch, r2v_lat, window_ms)
    aligned_pln = nearest_join(base_t, pln_epoch, pln_lat, window_ms)
    aligned_v2r = nearest_join(base_t, v2r_epoch, v2r_lat, window_ms)
    print(f"[hit] ±{window_ms:.0f}ms: R2V={nz_ratio(aligned_r2v):.1%}, PLN={nz_ratio(aligned_pln):.1%}, V2R={nz_ratio(aligned_v2r):.1%}")

    # 5) 导出对齐后的中间件
    out_aligned = os.path.join(OUT_DIR, "aligned")
    os.makedirs(out_aligned, exist_ok=True)
    pd.DataFrame({'ros_time_epoch_s': base_t, 'r2v_ms': aligned_r2v}).to_csv(os.path.join(out_aligned, "aligned_R2V.csv"), index=False)
    pd.DataFrame({'ros_time_epoch_s': base_t, 'pln_ms': aligned_pln}).to_csv(os.path.join(out_aligned, "aligned_PLN.csv"), index=False)
    pd.DataFrame({'ros_time_epoch_s': base_t, 'v2r_ms': aligned_v2r}).to_csv(os.path.join(out_aligned, "aligned_V2R.csv"), index=False)

    # 6) 汇总 total
    delta_total = aligned_r2v + aligned_pln + aligned_v2r
    print(f"[total] coverage={nz_ratio(delta_total):.1%}, mean(ms)={float(np.nanmean(delta_total)) if np.isfinite(delta_total).any() else np.nan:.2f}")

    # 保存桥接参数
    meta = {
        'T0_epoch_from_ros175': T0_epoch_from_ros175,
        'T0_epoch_from_pc': T0_epoch_from_pc,
        'T0_epoch_247': T0_epoch_247,
        'notes': "T0_epoch_247 为估计值；最佳做法是在 planner/tracking 导出里直接提供 wall_time(epoch)。"
    }
    pd.Series(meta).to_json(os.path.join(OUT_DIR, "time_bridge_meta.json"), indent=2)
    print(f"[OK] Saved bridge meta and aligned CSVs to {OUT_DIR}")

if __name__ == "__main__":
    main()