#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os, sys, argparse, math
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # 无头后端，便于服务器/容器运行
import matplotlib.pyplot as plt

# 可选KDTree加速
try:
    from scipy.spatial import cKDTree as KDTree
    HAS_KDTREE = True
except Exception:
    HAS_KDTREE = False

# ============ I/O ============

def ensure_out_dir(out_root, run_tag):
    out_dir = os.path.join(out_root, f"results_{run_tag}")
    os.makedirs(out_dir, exist_ok=True)
    return out_dir

def nan_clean_xy(A):
    A = np.asarray(A, float)
    if A.ndim != 2 or A.shape[1] != 2:
        raise ValueError("Expect Nx2 array.")
    m = np.isfinite(A).all(axis=1)
    return A[m]

# ============ Load CSVs ============

def load_path_csv(path_csv):
    df = pd.read_csv(path_csv)
    for c in ["x","y"]:
        if c not in df.columns:
            raise ValueError(f"Path CSV missing column: {c}")
    sort_cols = [c for c in ["frame_id","ros_time_epoch_s","point_index"] if c in df.columns]
    if sort_cols:
        df = df.sort_values(sort_cols, kind="mergesort")
    P = df[["x","y"]].astype(float).to_numpy()
    return nan_clean_xy(P)

def load_pose_csv(pose_csv, stride=1):
    df = pd.read_csv(pose_csv)
    for c in ["ros_time_epoch_s","x","y"]:
        if c not in df.columns:
            raise ValueError(f"Pose CSV missing column: {c}")
    df = df.sort_values("ros_time_epoch_s")
    if stride > 1:
        df = df.iloc[::stride, :]
    XY = df[["x","y"]].astype(float).to_numpy()
    return nan_clean_xy(XY)

def load_planner_latency_ms(planner_csv):
    if not planner_csv or not os.path.exists(planner_csv): return np.array([])
    df = pd.read_csv(planner_csv)
    for cand in ["planner_delay_ms","planner_latency_ms","latency_ms"]:
        if cand in df.columns:
            arr = pd.to_numeric(df[cand], errors="coerce").astype(float).values
            return arr[np.isfinite(arr)]
    return np.array([])

def load_r2v_latency_ms(r2v_csv):
    if not r2v_csv or not os.path.exists(r2v_csv): return np.array([])
    df = pd.read_csv(r2v_csv)
    for cand in ["delta_r2v_ms","R2V_Total_ms","DeltaT_R2V_ms","e2e_latency_ms","delay_ms"]:
        if cand in df.columns:
            arr = pd.to_numeric(df[cand], errors="coerce").astype(float).values
            return arr[np.isfinite(arr)]
    return np.array([])

# ============ Path cleaning / resampling ============

def clean_polyline(P, dist_dup=0.01, iqr_factor=3.0):
    if len(P) < 2: return P
    keep = [0]
    for i in range(1, len(P)):
        if np.linalg.norm(P[i]-P[keep[-1]]) >= dist_dup:
            keep.append(i)
    Q = P[keep]
    if len(Q) < 3: return Q
    steps = np.linalg.norm(np.diff(Q, axis=0), axis=1)
    if steps.size == 0: return Q
    q1, q3 = np.percentile(steps, [25, 75])
    iqr = q3 - q1
    thr = q3 + iqr_factor * iqr
    keep2 = [0]
    for i in range(1, len(Q)):
        if np.linalg.norm(Q[i]-Q[keep2[-1]]) <= thr:
            keep2.append(i)
    return Q[keep2]

def resample_polyline(P, ds=0.05):
    if len(P) < 2: return P
    seg = np.diff(P, axis=0)
    seg_len = np.hypot(seg[:,0], seg[:,1])
    s = np.zeros(len(P))
    s[1:] = np.cumsum(seg_len)
    total = s[-1]
    if total <= 1e-9: return P.copy()
    s_new = np.arange(0.0, total, ds)
    if s_new.size == 0 or s_new[-1] < total:
        s_new = np.append(s_new, total)
    X = np.interp(s_new, s, P[:,0])
    Y = np.interp(s_new, s, P[:,1])
    return np.column_stack([X,Y])

def auto_adjust_ds(P_clean, ds):
    if len(P_clean) < 2: return ds
    length = np.sum(np.hypot(*(np.diff(P_clean, axis=0).T)))
    if length > 5000:   # >5km
        return max(ds, 0.2)
    if length > 2000:   # >2km
        return max(ds, 0.1)
    return ds

# ============ CTE（按“路径→最近轨迹点”口径） ============

def compute_tangent_vectors(path):
    n = len(path)
    T = np.zeros_like(path)
    if n == 1:
        return T
    if n >= 2:
        T[0] = path[1] - path[0]
        T[-1] = path[-1] - path[-2]
    if n >= 3:
        T[1:-1] = path[2:] - path[:-2]
    norms = np.hypot(T[:,0], T[:,1])
    norms = np.where(norms < 1e-12, 1.0, norms)
    T[:,0] /= norms
    T[:,1] /= norms
    return T

def cte_by_path_to_nearest_pose(path, poses, use_kdtree=True):
    if len(path) == 0 or len(poses) == 0:
        return np.zeros(len(path), float), np.full(len(path), -1, int)

    if use_kdtree and HAS_KDTREE:
        kdt = KDTree(poses)
        idxs = kdt.query(path, k=1)[1]  # 单线程，避免 workers=-1 的稳定性问题
        match_idx = idxs.astype(int)
    else:
        M = len(path)
        match_idx = np.empty(M, dtype=int)
        block = 8192
        P2 = np.sum(poses*poses, axis=1, keepdims=True).T  # 1xN
        for i0 in range(0, M, block):
            G = path[i0:i0+block]  # Bx2
            G2 = np.sum(G*G, axis=1, keepdims=True)        # Bx1
            GP = G @ poses.T                                # BxN
            D2 = G2 + P2 - 2.0*GP                           # BxN
            idx_local = np.argmin(D2, axis=1)
            match_idx[i0:i0+G.shape[0]] = idx_local

    T = compute_tangent_vectors(path)
    N = np.column_stack([-T[:,1], T[:,0]])

    diff = poses[match_idx] - path
    cross_z = T[:,0]*diff[:,1] - T[:,1]*diff[:,0]
    signed = np.sign(cross_z)
    dist = np.abs(np.sum(diff * N, axis=1))
    signed[signed == 0] = 1.0
    cte = signed * dist
    return cte, match_idx

# ============ 统计与绘图（以米为单位） ============

def summarize_cte_m(cte_m):
    arr = np.asarray(cte_m, float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return dict(mean=np.nan, std=np.nan, p95=np.nan, rmse=np.nan)
    return dict(
        mean=float(np.mean(arr)),
        std=float(np.std(arr)),
        p95=float(np.percentile(arr,95)),
        rmse=float(math.sqrt(np.mean(arr**2)))
    )

def summarize_latency_ms(lat_ms):
    arr = np.asarray(lat_ms, float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return dict(mean=np.nan, std=np.nan, p95=np.nan, N=0)
    return dict(
        mean=float(np.mean(arr)),
        std=float(np.std(arr)),
        p95=float(np.percentile(arr,95)),
        N=int(arr.size)
    )

def save_panel_a(path_resampled, poses_xy, out_png):
    plt.ioff()
    fig, ax = plt.subplots(figsize=(5.6, 4.4))
    ax.plot(path_resampled[:,0], path_resampled[:,1], '-', color='black', lw=2, label='Reference Path Γ')
    ax.plot(poses_xy[:,0], poses_xy[:,1], '-', color='#2ca02c', lw=1.5, alpha=0.9, label='Actual Trajectory X')
    ax.set_title('(a) X vs Γ', fontsize=11)
    ax.set_xlabel('X (m)'); ax.set_ylabel('Y (m)')
    ax.axis('equal'); ax.grid(True, alpha=0.3); ax.legend(loc='best', fontsize=9)
    fig.tight_layout()
    fig.savefig(out_png, dpi=300, bbox_inches='tight'); plt.close(fig)

def save_panel_b_cte_heat(path_resampled, cte_m, out_png):
    plt.ioff()
    fig, ax = plt.subplots(figsize=(5.6, 4.4))
    sc = ax.scatter(path_resampled[:,0], path_resampled[:,1],
                    c=np.abs(cte_m), cmap='inferno', s=10, edgecolors='none')
    ax.plot(path_resampled[:,0], path_resampled[:,1], '-', color='black', lw=0.8, alpha=0.5)
    cb = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.04); cb.set_label('CTE (m)')
    ax.set_title('(b) CTE heat along Γ (nearest pose)', fontsize=11)
    ax.set_xlabel('X (m)'); ax.set_ylabel('Y (m)')
    ax.axis('equal'); ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_png, dpi=300, bbox_inches='tight'); plt.close(fig)

def save_panel_c_latency(latency_ms, latency_label, out_png):
    plt.ioff()
    fig, ax = plt.subplots(figsize=(5.6, 4.4))
    if latency_ms is not None and len(latency_ms) > 0:
        ax.hist(latency_ms, bins=40, color='#1f77b4', edgecolor='black', alpha=0.8)
        ax.set_title(f'(c) {latency_label} histogram', fontsize=11)
        ax.set_xlabel(f'{latency_label} (ms)'); ax.set_ylabel('Count'); ax.grid(True, alpha=0.3)
    else:
        ax.text(0.5, 0.5, 'No latency samples', ha='center', va='center', transform=ax.transAxes)
        ax.axis('off')
    fig.tight_layout()
    fig.savefig(out_png, dpi=300, bbox_inches='tight'); plt.close(fig)

def plot_figure_5_1_all(path_resampled, poses_xy, cte_m, latency_ms, latency_label, out_png):
    plt.ioff()
    fig = plt.figure(figsize=(14, 4.4))
    ax1 = fig.add_subplot(1,3,1)
    ax1.plot(path_resampled[:,0], path_resampled[:,1], '-', color='black', lw=2, label='Reference Path Γ')
    ax1.plot(poses_xy[:,0], poses_xy[:,1], '-', color='#2ca02c', lw=1.5, alpha=0.9, label='Actual Trajectory X')
    ax1.set_title('(a) X vs Γ', fontsize=11)
    ax1.set_xlabel('X (m)'); ax1.set_ylabel('Y (m)')
    ax1.axis('equal'); ax1.grid(True, alpha=0.3); ax1.legend(loc='best', fontsize=9)

    ax2 = fig.add_subplot(1,3,2)
    sc = ax2.scatter(path_resampled[:,0], path_resampled[:,1],
                     c=np.abs(cte_m), cmap='inferno', s=10, edgecolors='none')
    ax2.plot(path_resampled[:,0], path_resampled[:,1], '-', color='black', lw=0.8, alpha=0.5)
    cb = fig.colorbar(sc, ax=ax2, fraction=0.046, pad=0.04); cb.set_label('CTE (m)')
    ax2.set_title('(b) CTE heat along Γ (nearest pose)', fontsize=11)
    ax2.set_xlabel('X (m)'); ax2.set_ylabel('Y (m)')
    ax2.axis('equal'); ax2.grid(True, alpha=0.3)

    ax3 = fig.add_subplot(1,3,3)
    if latency_ms is not None and len(latency_ms) > 0:
        ax3.hist(latency_ms, bins=40, color='#1f77b4', edgecolor='black', alpha=0.8)
        ax3.set_title(f'(c) {latency_label} histogram', fontsize=11)
        ax3.set_xlabel(f'{latency_label} (ms)'); ax3.set_ylabel('Count'); ax3.grid(True, alpha=0.3)
    else:
        ax3.text(0.5, 0.5, 'No latency samples', ha='center', va='center', transform=ax3.transAxes)
        ax3.axis('off')

    plt.tight_layout()
    fig.savefig(out_png, dpi=300, bbox_inches='tight'); plt.close(fig)

# ============ 主流程 ============

def main():
    ap = argparse.ArgumentParser(description="Stage 1 Baseline (CSV) -- CTE by path->nearest pose, split panels, meters")
    ap.add_argument("--base_dir", type=str, default="./data/20250820_193054")
    ap.add_argument("--path_csv", type=str, default="path_20250820_192918.csv")
    ap.add_argument("--pose_csv", type=str, default="transformed_pose_20250820_192918.csv")
    ap.add_argument("--planner_csv", type=str, default="planner_timing_20250820_193152.csv")
    ap.add_argument("--r2v_csv", type=str, default="r2v_latency_20250820_193152.csv")
    ap.add_argument("--ds", type=float, default=0.05, help="resample spacing (m) for Γ")
    ap.add_argument("--pose_stride", type=int, default=1, help="use every K-th pose to speed up (>=1)")
    ap.add_argument("--out_root", type=str, default="./results")
    ap.add_argument("--no_split_panels", action="store_true", help="save a single combined figure instead of three")
    ap.add_argument("--no_kdtree", action="store_true", help="disable KDTree and use blocked brute-force NN")
    args = ap.parse_args()

    run_tag = os.path.basename(os.path.normpath(args.base_dir))
    out_dir = ensure_out_dir(args.out_root, run_tag)

    # 输入路径
    path_csv = os.path.join(args.base_dir, args.path_csv)
    pose_csv = os.path.join(args.base_dir, args.pose_csv)
    planner_csv = os.path.join(args.base_dir, args.planner_csv) if args.planner_csv else None
    r2v_csv = os.path.join(args.base_dir, args.r2v_csv) if args.r2v_csv else None

    # 基本检查
    if not os.path.exists(path_csv):
        print(f"ERROR: path CSV not found: {path_csv}"); sys.exit(1)
    if not os.path.exists(pose_csv):
        print(f"ERROR: pose CSV not found: {pose_csv}"); sys.exit(1)

    # 1) 参考路径：清洗 + 重采样
    P_raw = load_path_csv(path_csv)
    if len(P_raw) < 2:
        print("ERROR: reference path Γ has <2 points."); sys.exit(1)
    P_clean = clean_polyline(P_raw, dist_dup=0.01, iqr_factor=3.0)
    ds_eff = auto_adjust_ds(P_clean, args.ds)
    P_resampled = resample_polyline(P_clean, ds=ds_eff)

    # 2) 实体轨迹（可降采样）
    X_xy = load_pose_csv(pose_csv, stride=max(1, args.pose_stride))
    if len(X_xy) == 0:
        print("ERROR: empty pose set."); sys.exit(1)

    # 3) CTE：以路径点为基准，找最近轨迹点
    use_kdtree = (not args.no_kdtree) and HAS_KDTREE
    cte_m, match_idx = cte_by_path_to_nearest_pose(P_resampled, X_xy, use_kdtree=use_kdtree)

    # 4) 延迟：优先 ΔT_SUT（planner），回退 R2V
    latency_ms = load_planner_latency_ms(planner_csv)
    latency_label = "ΔT_SUT (planner)"
    latency_source = "planner_csv"
    if latency_ms.size == 0:
        latency_ms = load_r2v_latency_ms(r2v_csv)
        latency_label = "R2V latency"
        latency_source = "r2v_csv" if latency_ms.size > 0 else "none"

    # 5) 统计与输出（单位：米）
    stats_cte = summarize_cte_m(cte_m)
    stats_lat = summarize_latency_ms(latency_ms)

    # 表格（米）
    df_table = pd.DataFrame([{
        "CTE_mean_m": stats_cte["mean"],
        "CTE_std_m": stats_cte["std"],
        "CTE_p95_m": stats_cte["p95"],
        "CTE_RMSE_m": stats_cte["rmse"],
        "Latency_source": latency_source,
        "Latency_label": latency_label,
        "Latency_mean_ms": stats_lat["mean"],
        "Latency_std_ms": stats_lat["std"],
        "Latency_p95_ms": stats_lat["p95"],
        "N_path_samples": int(len(P_resampled)),
        "N_pose": int(len(X_xy)),
        "N_latency": int(stats_lat["N"]),
        "ds_used_m": float(ds_eff),
        "pose_stride": int(max(1, args.pose_stride)),
        "has_kdtree": int(HAS_KDTREE),
        "use_kdtree": int(use_kdtree),
    }])
    csv_out = os.path.join(out_dir, "table_5_1_metrics.csv")
    df_table.to_csv(csv_out, index=False)

    # values.txt（米）
    values_path = os.path.join(out_dir, "table_5_1_values.txt")
    with open(values_path, "w") as f:
        f.write(f"CTE_mean_m={stats_cte['mean']:.6f}\n")
        f.write(f"CTE_std_m={stats_cte['std']:.6f}\n")
        f.write(f"CTE_p95_m={stats_cte['p95']:.6f}\n")
        f.write(f"CTE_RMSE_m={stats_cte['rmse']:.6f}\n")
        f.write(f"Latency_source={latency_source}\n")
        f.write(f"Latency_label={latency_label}\n")
        f.write(f"Latency_mean_ms={stats_lat['mean']:.3f}\n")
        f.write(f"Latency_std_ms={stats_lat['std']:.3f}\n")
        f.write(f"Latency_p95_ms={stats_lat['p95']:.3f}\n")
        f.write(f"ds_used_m={ds_eff:.3f}\n")
        f.write(f"pose_stride={int(max(1, args.pose_stride))}\n")
        f.write(f"has_kdtree={int(HAS_KDTREE)}\n")
        f.write(f"use_kdtree={int(use_kdtree)}\n")

    # 6) 图：拆分或合并输出，图(b)颜色条单位为 m
    if args.no_split_panels:
        fig_out_all = os.path.join(out_dir, "fig_5_1_autoware_baseline.png")
        plot_figure_5_1_all(P_resampled, X_xy, cte_m, latency_ms, latency_label, fig_out_all)
        print(f"- Combined figure saved: {fig_out_all}")
    else:
        fig_a = os.path.join(out_dir, "fig_5_1a_path_vs_traj.png")
        fig_b = os.path.join(out_dir, "fig_5_1b_cte_heat.png")
        fig_c = os.path.join(out_dir, "fig_5_1c_latency_hist.png")
        save_panel_a(P_resampled, X_xy, fig_a)
        save_panel_b_cte_heat(P_resampled, cte_m, fig_b)
        save_panel_c_latency(latency_ms, latency_label, fig_c)
        print(f"- Split figures saved:\n  {fig_a}\n  {fig_b}\n  {fig_c}")

    # 控制台摘要（米）
    print("\n=== Stage 1: Autoware Baseline (path->nearest pose CTE) ===")
    print(f"- Path ds used: {ds_eff} m, pose_stride: {max(1, args.pose_stride)}, KDTree available/used: {HAS_KDTREE}/{use_kdtree}")
    print(f"- CTE RMSE: {stats_cte['rmse']:.4f} m; mean ± std: {stats_cte['mean']:.4f} ± {stats_cte['std']:.4f} m; p95: {stats_cte['p95']:.4f} m")
    if stats_lat["N"] > 0:
        print(f"- {latency_label}: mean ± std: {stats_lat['mean']:.1f} ± {stats_lat['std']:.1f} ms (p95: {stats_lat['p95']:.1f}, N={stats_lat['N']})")
    else:
        print("- No latency samples found.")
    print("\nOutputs dir:", out_dir)

if __name__ == "__main__":
    main()