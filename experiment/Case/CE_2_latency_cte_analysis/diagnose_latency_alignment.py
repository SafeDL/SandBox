#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os, sys
import numpy as np
import pandas as pd
import yaml
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from datetime import datetime

# ========== 配置：按你提供的目录与文件名 ==========
BASE_DIR = "./data/20250820_193054"
RESULTS_DIR = "./results/diag_20250820_193054"

FILES = {
    'path_log':          os.path.join(BASE_DIR, "path_20250820_192918.log"),
    'traj_log':          os.path.join(BASE_DIR, "trajectory_20250820_192918.log"),
    'pose_log':          os.path.join(BASE_DIR, "transformed_pose_20250820_192918.log"),
    'r2v_csv':           os.path.join(BASE_DIR, "r2v_latency_20250820_193152.csv"),
    'planner_csv':       os.path.join(BASE_DIR, "planner_timing_20250820_193152.csv"),
    'v2r_csv':           os.path.join(BASE_DIR, "transceiver_latency_20250820_193054.csv"),
    'tracking_csv':      os.path.join(BASE_DIR, "tracking_error_20250820_193152.csv"),
}

# 对齐窗口与扫描参数（可按需调整）
EVAL_WINDOW_MS  = 80.0    # 扫描用的小窗口
ALIGN_WINDOW_MS = 100.0   # 正式对齐窗口（等价于 fusion 的 --window-ms）
SCAN_RANGE_S    = 2.0
SCAN_STEP_S     = 0.01

# ========== YAML 读取（与你 fusion 相同风格） ==========
def parse_yaml_log_file_fast(filepath, max_docs=None):
    messages = []
    try:
        with open(filepath, 'r') as f:
            docs = yaml.load_all(f, Loader=yaml.CLoader)
            for i, doc in enumerate(docs):
                if doc:
                    messages.append(doc)
                    if max_docs and i+1 >= max_docs:
                        break
    except Exception as e:
        print(f"[err] read {filepath}: {e}")
        return []
    return messages

def extract_pose_points_enhanced(pose_msgs):
    rows = []
    for msg in pose_msgs:
        try:
            ts = msg['header']['stamp']['sec'] + msg['header']['stamp']['nanosec'] * 1e-9
            pos = msg['pose']['pose']['position']
            rows.append((ts, pos['x'], pos['y']))
        except Exception:
            continue
    df = pd.DataFrame(rows, columns=['ros_time','x','y'])
    return df.sort_values('ros_time').reset_index(drop=True)

# ========== CSV 装载（沿用你 fusion 的容错逻辑） ==========
def load_r2v_csv(path):
    df = pd.read_csv(path)
    if 'ros_time' not in df.columns:
        for c in ['ros_time_fixed', 'time_ros', 't_ros']:
            if c in df.columns:
                df['ros_time'] = df[c]; break
    if 'ros_time' not in df.columns:
        raise RuntimeError("R2V CSV must include ros_time (or ros_time_fixed/time_ros/t_ros).")
    lat_col = next((c for c in ['delta_r2v_ms','R2V_Total_ms','DeltaT_R2V_ms'] if c in df.columns), None)
    if lat_col is None:
        raise RuntimeError("R2V CSV missing latency column.")
    df = df[pd.to_numeric(df['ros_time'], errors='coerce').notna()]
    df = df[pd.to_numeric(df[lat_col], errors='coerce').notna()]
    df = df.sort_values('ros_time')
    return df['ros_time'].to_numpy(float), df[lat_col].to_numpy(float)

def load_planner_csv(path):
    df = pd.read_csv(path)
    if 'ros_time' not in df.columns and 'ros_time_fixed' in df.columns:
        df['ros_time'] = df['ros_time_fixed']
    if 'ros_time' not in df.columns:
        raise RuntimeError("Planner CSV must include ros_time.")
    lat_col = next((c for c in ['delta_planner_ms','planner_delay_ms','planner_latency_ms','latency_ms'] if c in df.columns), None)
    if lat_col is None:
        raise RuntimeError("Planner CSV missing latency column.")
    df = df[pd.to_numeric(df['ros_time'], errors='coerce').notna()]
    df = df[pd.to_numeric(df[lat_col], errors='coerce').notna()]
    df = df.sort_values('ros_time')
    return df['ros_time'].to_numpy(float), df[lat_col].to_numpy(float)

def load_v2r_csv(path, prefer_event="CMD_RECEIVED"):
    df = pd.read_csv(path, comment='#')
    if 'ros_time' not in df.columns:
        for c in ['time_ros', 't_ros', 'ros_time_fixed', 'pc_time']:
            if c in df.columns:
                df['ros_time'] = df[c]; break
    if 'ros_time' not in df.columns:
        raise RuntimeError("V2R CSV must include ros_time.")
    if 'event_type' in df.columns:
        df = df[~df['event_type'].astype(str).str.startswith('#meta', na=False)]
    else:
        df['event_type'] = np.nan
    lat_col = next((c for c in ['serial_latency_ms','e2e_latency_ms','delay_ms'] if c in df.columns), None)
    if lat_col is None:
        raise RuntimeError("V2R CSV missing latency column.")
    df = df[pd.to_numeric(df['ros_time'], errors='coerce').notna()]
    df = df[pd.to_numeric(df[lat_col], errors='coerce').notna()]
    if prefer_event in ['CMD_RECEIVED','CMD_SENT_BY_NRF']:
        sub = df[df['event_type'] == prefer_event]
        if not sub.empty:
            df = sub
    if 'sequence_id' in df.columns:
        df = df.sort_values(['sequence_id','ros_time']).drop_duplicates('sequence_id', keep='last')
    df = df.sort_values('ros_time')
    return df['ros_time'].to_numpy(float), df[lat_col].to_numpy(float)

def load_tracking_csv(path):
    df = pd.read_csv(path)
    # 时间列
    if 'ros_time' not in df.columns and 'ros_time_fixed' in df.columns:
        df['ros_time'] = df['ros_time_fixed']
    if 'ros_time' not in df.columns:
        raise RuntimeError("Tracking CSV must include ros_time or ros_time_fixed.")
    # cte 列名候选
    cte_col = next((c for c in ['cte','tracking_cte','cte_m','cte_abs','cte_value'] if c in df.columns), None)
    # yaw error 候选（可选）
    yaw_col = next((c for c in ['yaw_error','heading_error','yaw_err'] if c in df.columns), None)
    # 速度候选（可选）
    vx_col = next((c for c in ['vx','velocity_ms','speed','linear_x'] if c in df.columns), None)
    return df, {'cte': cte_col, 'yaw_error': yaw_col, 'vx': vx_col}

# ========== 对齐与扫描 ==========
def nearest_join(base_times, other_times, other_values, window_ms):
    base_times = np.asarray(base_times, float)
    other_times = np.asarray(other_times, float)
    other_values = np.asarray(other_values, float)
    if other_times.size == 0:
        return np.full(base_times.size, np.nan)
    idxs = np.searchsorted(other_times, base_times)
    res = np.full(base_times.size, np.nan, float)
    max_dt = window_ms / 1000.0
    for i, t in enumerate(base_times):
        cand = []
        if idxs[i] < other_times.size: cand.append(idxs[i])
        if idxs[i] > 0: cand.append(idxs[i]-1)
        if not cand: continue
        j = min(cand, key=lambda k: abs(other_times[k] - t))
        if abs(other_times[j] - t) <= max_dt:
            res[i] = other_values[j]
    return res

def describe_timebase(name, t):
    t = np.asarray(t, float)
    t = t[np.isfinite(t)]
    if t.size == 0:
        return f"{name}: N=0"
    dt = np.diff(np.sort(t)); dt = dt[(dt>0) & np.isfinite(dt)]
    if dt.size:
        q = np.quantile(dt, [0,0.25,0.5,0.75,1])
        qtxt = ", ".join(f"{x:.4f}" for x in q)
    else:
        qtxt = "nan, nan, nan, nan, nan"
    return f"{name}: N={t.size}, range=[{t.min():.3f},{t.max():.3f}] span={t.max()-t.min():.3f}s; dt(q0..q100)=({qtxt})"

def scan_best_shift(tag, base_t, lat_t, lat_v, scan_range_s, step_s, eval_window_ms):
    if len(lat_t) == 0:
        return 0.0, 0.0
    lat_t = np.sort(np.asarray(lat_t, float)); lat_v = np.asarray(lat_v, float)
    shifts = np.arange(-scan_range_s, scan_range_s + 1e-12, step_s)
    win_s = eval_window_ms/1000.0
    best_shift, best_ratio = 0.0, -1.0
    for s in shifts:
        tt = lat_t + s
        idxs = np.searchsorted(tt, base_t)
        left = np.clip(idxs-1, 0, tt.size-1)
        right = np.clip(idxs, 0, tt.size-1)
        pick_r = np.abs(tt[right]-base_t) <= np.abs(tt[left]-base_t)
        nn_idx = np.where(pick_r, right, left)
        gap = tt[nn_idx] - base_t
        hit = np.abs(gap) <= win_s
        ratio = float(np.mean(hit)) if hit.size else 0.0
        if ratio > best_ratio:
            best_ratio, best_shift = ratio, s
    print(f"[scan] {tag}: best_shift={best_shift:+.3f}s, hit@{int(eval_window_ms)}ms={best_ratio:.1%}")
    return best_shift, best_ratio

def nz_ratio(arr):
    arr = np.asarray(arr, float)
    return 1.0 - float(np.mean(np.isnan(arr))) if arr.size else 0.0

# ========== 主逻辑 ==========
def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    print("=== CLO Failure Diagnostic (based on your fusion pipeline) ===")
    for k, v in FILES.items():
        print(f"{k}: {v} {'(OK)' if os.path.exists(v) else '(MISSING)'}")

    # 1) 载入 pose（基准时间轴）
    if not os.path.exists(FILES['pose_log']):
        print("[fatal] missing pose log"); return 1
    pose_msgs = parse_yaml_log_file_fast(FILES['pose_log'])
    df_actual = extract_pose_points_enhanced(pose_msgs)
    if df_actual.empty:
        print("[fatal] pose parsed empty"); return 1
    base_t = df_actual['ros_time'].to_numpy(float)
    print(describe_timebase("BASE (pose)", base_t))

    # 2) 载入延迟与 tracking
    try:
        r2v_t, r2v_lat = load_r2v_csv(FILES['r2v_csv'])
        print(describe_timebase("R2V", r2v_t))
    except Exception as e:
        print(f"[fatal] R2V load: {e}"); return 1
    try:
        pln_t, pln_lat = load_planner_csv(FILES['planner_csv'])
        print(describe_timebase("PLN", pln_t))
    except Exception as e:
        print(f"[fatal] PLN load: {e}"); return 1
    try:
        v2r_t, v2r_lat = load_v2r_csv(FILES['v2r_csv'], prefer_event="CMD_RECEIVED")
        print(describe_timebase("V2R", v2r_t))
    except Exception as e:
        print(f"[fatal] V2R load: {e}"); return 1

    # tracking（可选）
    tracking_info = {'has': False, 'cov': 0.0}
    tracking_cte_aligned = None
    if os.path.exists(FILES['tracking_csv']):
        try:
            df_tr, cmap = load_tracking_csv(FILES['tracking_csv'])
            tr_t = df_tr['ros_time'].astype(float).values
            cte_col = cmap.get('cte')
            if cte_col:
                tr_cte = pd.to_numeric(df_tr[cte_col], errors='coerce').astype(float).values
                tracking_cte_aligned = nearest_join(base_t, tr_t, tr_cte, window_ms=ALIGN_WINDOW_MS)
                tracking_info['has'] = True
                tracking_info['cov'] = nz_ratio(tracking_cte_aligned)
                print(f"[tracking] cte column='{cte_col}', coverage={tracking_info['cov']:.1%}")
            else:
                print("[tracking] no CTE-like column found; skip.")
        except Exception as e:
            print(f"[tracking] load error: {e}")

    # 3) 偏移扫描
    r2v_shift, r2v_ratio = scan_best_shift("R2V", base_t, r2v_t, r2v_lat, SCAN_RANGE_S, SCAN_STEP_S, EVAL_WINDOW_MS)
    pln_shift, pln_ratio = scan_best_shift("PLN", base_t, pln_t, pln_lat, SCAN_RANGE_S, SCAN_STEP_S, EVAL_WINDOW_MS)
    v2r_shift, v2r_ratio = scan_best_shift("V2R", base_t, v2r_t, v2r_lat, SCAN_RANGE_S, SCAN_STEP_S, EVAL_WINDOW_MS)

    # 4) 套用偏移 + 正式对齐
    aligned_r2v = nearest_join(base_t, r2v_t + r2v_shift, r2v_lat, window_ms=ALIGN_WINDOW_MS)
    aligned_pln = nearest_join(base_t, pln_t + pln_shift, pln_lat, window_ms=ALIGN_WINDOW_MS)
    aligned_v2r = nearest_join(base_t, v2r_t + v2r_shift, v2r_lat, window_ms=ALIGN_WINDOW_MS)

    hit_r2v, hit_pln, hit_v2r = nz_ratio(aligned_r2v), nz_ratio(aligned_pln), nz_ratio(aligned_v2r)
    print(f"[hit] window=±{ALIGN_WINDOW_MS:.0f}ms → R2V={hit_r2v:.1%}, PLN={hit_pln:.1%}, V2R={hit_v2r:.1%}")

    # 5) 导出对齐中间产物
    os.makedirs(os.path.join(RESULTS_DIR, "aligned"), exist_ok=True)
    pd.DataFrame({'ros_time': base_t, 'r2v_ms': aligned_r2v}).to_csv(os.path.join(RESULTS_DIR, "aligned/aligned_R2V.csv"), index=False)
    pd.DataFrame({'ros_time': base_t, 'pln_ms': aligned_pln}).to_csv(os.path.join(RESULTS_DIR, "aligned/aligned_PLN.csv"), index=False)
    pd.DataFrame({'ros_time': base_t, 'v2r_ms': aligned_v2r}).to_csv(os.path.join(RESULTS_DIR, "aligned/aligned_V2R.csv"), index=False)
    if tracking_info['has']:
        pd.DataFrame({'ros_time': base_t, 'tracking_cte': tracking_cte_aligned}).to_csv(os.path.join(RESULTS_DIR, "aligned/aligned_tracking_cte.csv"), index=False)

    # 6) delta_total 与闭环前置
    delta_total = aligned_r2v + aligned_pln + aligned_v2r
    total_cov = nz_ratio(delta_total)
    total_mean = float(np.nanmean(delta_total)) if np.isfinite(delta_total).any() else np.nan
    print(f"[total] coverage={total_cov:.1%}, mean(ms)={total_mean:.2f}")

    # 7) 快速可视化
    try:
        plt.figure(figsize=(10,4))
        t0 = base_t[0]
        for tag, arr, c in [('R2V', aligned_r2v, '#1f77b4'),
                            ('PLN', aligned_pln, '#ff7f0e'),
                            ('V2R', aligned_v2r, '#2ca02c')]:
            m = np.isfinite(arr)
            if m.any():
                plt.scatter(base_t[m]-t0, arr[m], s=6, alpha=0.6, label=f'{tag} hits', c=c)
        plt.xlabel('time since start (s)'); plt.ylabel('latency (ms)')
        plt.title('Aligned hits after best shift')
        plt.grid(True, alpha=0.3); plt.legend(); plt.tight_layout()
        plt.savefig(os.path.join(RESULTS_DIR, 'aligned_hits.png'), dpi=180)
        plt.close()
    except Exception as e:
        print(f"[plot] failed: {e}")

    # 8) 诊断报告
    reasons = []
    def add(msg): reasons.append(msg)

    # 命中与偏移
    if hit_r2v < 0.2: add(f"R2V 命中率偏低({hit_r2v:.0%})，检查 ros_time 列与单位，或增大窗口到 300ms；当前扫描偏移 {r2v_shift:+.3f}s。")
    if hit_pln < 0.2: add(f"Planner 命中率偏低({hit_pln:.0%})，检查 planner CSV 时间列与单位；当前扫描偏移 {pln_shift:+.3f}s。")
    if hit_v2r < 0.2: add(f"V2R 命中率偏低({hit_v2r:.0%})，留意 event_type 筛选与 sequence_id 去重；可尝试改 prefer_event=CMD_SENT_BY_NRF；当前偏移 {v2r_shift:+.3f}s。")
    if abs(r2v_shift) > 0.3 or abs(pln_shift) > 0.3 or abs(v2r_shift) > 0.3:
        add(f"存在显著常量偏移：R2V={r2v_shift:+.3f}s, PLN={pln_shift:+.3f}s, V2R={v2r_shift:+.3f}s；建议在主融合中应用该偏移后再对齐。")
    if total_cov < 0.2:
        add("delta_total 覆盖率不足，闭环难以稳定运行；请先提升各链路命中（核对会话一致性、放宽窗口至 300ms 试验）。")
    if tracking_info['has'] and tracking_info['cov'] < 0.3:
        add(f"tracking_cte 覆盖率仅 {tracking_info['cov']:.0%}，闭环相关性评估样本过少。")
    if not tracking_info['has']:
        add("未提供 tracking CTE；闭环校准无法计算 corr/smooth 指标，只能先做时序对齐诊断。")

    report = []
    report.append("=== CLO Failure Diagnostic Report ===")
    report.append(f"Generated at: {datetime.now().isoformat(timespec='seconds')}")
    report.append("")
    for k, v in FILES.items():
        report.append(f"{k}: {v}")
    report.append("")
    report.append(describe_timebase("BASE (pose)", base_t))
    report.append(describe_timebase("R2V", r2v_t))
    report.append(describe_timebase("PLN", pln_t))
    report.append(describe_timebase("V2R", v2r_t))
    report.append("")
    report.append(f"Shift scan (eval_window={int(EVAL_WINDOW_MS)}ms, range=±{SCAN_RANGE_S}s, step={SCAN_STEP_S}s):")
    report.append(f"- R2V best_shift={r2v_shift:+.3f}s, hit={r2v_ratio:.1%}")
    report.append(f"- PLN best_shift={pln_shift:+.3f}s, hit={pln_ratio:.1%}")
    report.append(f"- V2R best_shift={v2r_shift:+.3f}s, hit={v2r_ratio:.1%}")
    report.append("")
    report.append(f"Final alignment (window=±{ALIGN_WINDOW_MS:.0f}ms): R2V={hit_r2v:.1%}, PLN={hit_pln:.1%}, V2R={hit_v2r:.1%}")
    report.append(f"delta_total coverage={total_cov:.1%}, mean(ms)={total_mean:.2f}")
    if tracking_info['has']:
        report.append(f"tracking_cte coverage={tracking_info['cov']:.1%}")
    report.append("")
    report.append("Likely causes / suggestions:")
    for r in reasons:
        report.append(f"- {r}")

    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(os.path.join(RESULTS_DIR, "clo_failure_diagnosis.txt"), 'w', encoding='utf-8') as f:
        f.write("\n".join(report))
    print(f"Report saved: {os.path.join(RESULTS_DIR, 'clo_failure_diagnosis.txt')}")
    return 0

if __name__ == '__main__':
    sys.exit(main())