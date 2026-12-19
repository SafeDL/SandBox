#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os, sys, argparse, math
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # 无头后端，便于服务器/容器运行
import matplotlib.pyplot as plt

# 全局字体样式：加粗，并放大默认字号
plt.rcParams.update({
    "font.weight": "bold",
    "axes.titleweight": "bold",
    "axes.labelweight": "bold",
    "axes.labelsize": 14,       # 坐标轴标签字号
    "axes.titlesize": 20,       # 标题字号
    "xtick.labelsize": 12,      # 刻度字号
    "ytick.labelsize": 12,
    "legend.fontsize": 20,      # 图例字号
    "legend.title_fontsize": 20,
})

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

# ============ Geometry helpers ============

def polyline_arclength(P):
    if len(P) < 2:
        return np.zeros(len(P))
    seg = np.diff(P, axis=0)
    seg_len = np.hypot(seg[:,0], seg[:,1])
    s = np.zeros(len(P))
    s[1:] = np.cumsum(seg_len)
    return s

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

def project_points_onto_polyline_segments(points, path, s_path, use_kdtree=True, seg_k=4):
    """
    将每个点投影到路径的最近线段，返回：
      - proj_xy: 投影点坐标
      - proj_s: 投影点在路径上的弧长
      - seg_idx: 使用的线段索引（起点索引 i，线段为 [i, i+1]）
      - alpha: 在线段内的插值参数 [0,1]
    实现：先对路径端点建 KDTree，取每个点最近的若干个端点周边的少量线段进行精确投影，速度快且稳健。
    """
    Np = len(path)
    if Np < 2:
        raise ValueError("Path needs at least 2 points.")
    if use_kdtree and HAS_KDTREE:
        tree = KDTree(path)
        # 找每个点最近的若干候选端点
        d, idxs = tree.query(points, k=min(seg_k, Np))
        if np.ndim(idxs) == 1:
            idxs = idxs[:,None]
    else:
        # 退化：暴力找最近端点
        P2 = np.sum(path*path, axis=1)
        idxs = []
        for q in points:
            # 取最邻近的 seg_k 个端点
            d2 = P2 - 2*path.dot(q) + q.dot(q)
            cand = np.argsort(d2)[:min(seg_k, Np)]
            idxs.append(cand)
        idxs = np.array(idxs)

    proj_xy = np.zeros_like(points)
    proj_s  = np.zeros(len(points))
    seg_idx = np.zeros(len(points), dtype=int)
    alpha   = np.zeros(len(points))

    # 为每个点，从候选端点生成若干线段候选（端点 i 的相邻线段 i-1 和 i）
    for qi, q in enumerate(points):
        cand_set = set()
        for c in idxs[qi]:
            if 0 <= c-1 < Np-1: cand_set.add(c-1)
            if 0 <= c   < Np-1: cand_set.add(c)
        best_d2 = np.inf
        best_i = 0
        best_t = 0.0
        best_x = None
        for i in cand_set:
            a = path[i]
            b = path[i+1]
            ab = b - a
            ab2 = np.dot(ab, ab)
            if ab2 < 1e-12:
                t = 0.0
                p = a
                d2 = np.dot(q - p, q - p)
            else:
                t = np.clip(np.dot(q - a, ab)/ab2, 0.0, 1.0)
                p = a + t*ab
                d2 = np.dot(q - p, q - p)
            if d2 < best_d2:
                best_d2 = d2
                best_i = i
                best_t = float(t)
                best_x = p
        proj_xy[qi] = best_x
        proj_s[qi]  = s_path[best_i] + best_t * np.linalg.norm(path[best_i+1] - path[best_i])
        seg_idx[qi] = best_i
        alpha[qi]   = best_t
    return proj_xy, proj_s, seg_idx, alpha

# ============ CTE（带顺序/进度约束） ============

def cte_with_progress_window(path, poses, win_s=2.0, use_kdtree=True):
    """
    计算带进度约束的 CTE：
      1) 对每个轨迹点 Xi，先投影到路径最近线段，得到其在路径上的弧长 s_pose[i]
      2) 对每个路径点 Pj（弧长 s_path[j]），只在 |s_pose - s_path[j]| <= win_s 的轨迹点里找最近点
      3) CTE 的符号通过切向量与误差向量的叉乘符号确定
      4) 返回：
         - cte_signed: 有符号 CTE（用于绘制方向）
         - cte_abs: 绝对值 CTE（用于统计）
         - match_idx: 匹配到的轨迹索引
    """
    if len(path) == 0 or len(poses) == 0:
        return np.zeros(len(path)), np.zeros(len(path)), np.full(len(path), -1, int)

    # 路径的弧长与切向量/法向量
    s_path = polyline_arclength(path)
    T = compute_tangent_vectors(path)
    N = np.column_stack([-T[:,1], T[:,0]])

    # 轨迹点投影到路径，得到 s_pose
    proj_xy, s_pose, seg_idx, alpha = project_points_onto_polyline_segments(
        poses, path, s_path, use_kdtree=use_kdtree, seg_k=6
    )

    # 为快速从 s_pose 中做区间查询，按 s_pose 排序
    order = np.argsort(s_pose)
    s_pose_sorted = s_pose[order]
    poses_sorted = poses[order]

    # 若可用 KDTree，在 poses_sorted 上建树（纯空间最近邻作为第二层过滤）
    tree_poses = KDTree(poses_sorted) if (use_kdtree and HAS_KDTREE) else None

    M = len(path)
    match_idx = np.full(M, -1, dtype=int)
    cte_signed = np.zeros(M)
    cte_abs = np.zeros(M)

    # 预先给出一个空间近邻查询的邻居数量上限（小窗口内通常几十个点内足够）
    k_cap = 32

    for j in range(M):
        sj = s_path[j]
        # 1) 在 s_pose 的排序数组中二分查找窗口 [sj - win_s, sj + win_s]
        lo = np.searchsorted(s_pose_sorted, sj - win_s, side='left')
        hi = np.searchsorted(s_pose_sorted, sj + win_s, side='right')
        if hi <= lo:
            # 若窗口内没有轨迹点，退化为全局最近（仍可能引发错配，但仅作为兜底）
            if tree_poses is not None:
                _, idx = tree_poses.query(path[j], k=1)
                ii = int(idx)
                match_idx[j] = int(order[ii])
                diff = poses_sorted[ii] - path[j]
            else:
                # 暴力全局
                d2 = np.sum((poses - path[j])**2, axis=1)
                ii0 = int(np.argmin(d2))
                match_idx[j] = ii0
                diff = poses[ii0] - path[j]
        else:
            # 2) 在窗口内选择最近的空间距离点；加速：可用 KDTree 限制在窗口点构建小树，或直接暴力窗口
            cand = poses_sorted[lo:hi]
            if len(cand) == 0:
                # 理论同 hi<=lo，不应到这
                if tree_poses is not None:
                    _, idx = tree_poses.query(path[j], k=1)
                    ii = int(idx)
                    match_idx[j] = int(order[ii])
                    diff = poses_sorted[ii] - path[j]
                else:
                    d2 = np.sum((poses - path[j])**2, axis=1)
                    ii0 = int(np.argmin(d2))
                    match_idx[j] = ii0
                    diff = poses[ii0] - path[j]
            else:
                if tree_poses is not None and len(cand) > k_cap:
                    # 使用全局树先取 k_cap 个最近邻，再在这些邻居里筛选仍在窗口内的
                    # 注意：tree_poses 返回的是 poses_sorted 的全局索引
                    k_use = min(k_cap, len(poses_sorted))
                    ds, idxs = tree_poses.query(path[j], k=k_use)
                    if np.ndim(idxs) == 0:
                        idxs = np.array([int(idxs)])
                    # 过滤仅保留位于窗口范围 [lo,hi) 的索引
                    idxs = [ii for ii in idxs if (lo <= ii < hi)]
                    if len(idxs) == 0:
                        # 若无，则退化到窗口内暴力
                        d2_local = np.sum((cand - path[j])**2, axis=1)
                        ii_local = int(np.argmin(d2_local))
                        ii = lo + ii_local
                    else:
                        # 在筛到的小集合中找最近
                        d2_small = np.sum((poses_sorted[idxs] - path[j])**2, axis=1)
                        ii = int(idxs[int(np.argmin(d2_small))])
                    match_idx[j] = int(order[ii])
                    diff = poses_sorted[ii] - path[j]
                else:
                    # 直接在窗口 cand 中暴力最近邻
                    d2_local = np.sum((cand - path[j])**2, axis=1)
                    ii_local = int(np.argmin(d2_local))
                    ii = lo + ii_local
                    match_idx[j] = int(order[ii])
                    diff = poses_sorted[ii] - path[j]

        # 3) 计算有符号 CTE（用于方向着色）与无符号 CTE（用于统计）
        tx, ty = T[j]
        cross_z = tx*diff[1] - ty*diff[0]
        sign = 1.0 if cross_z >= 0 else -1.0
        dist = abs(diff[0]*(-ty) + diff[1]*(tx))  # |diff·N|
        cte_signed[j] = sign * dist
        cte_abs[j] = dist

    return cte_signed, cte_abs, match_idx

# ============ 统计与绘图（以米为单位） ============

def summarize_abs_cte_m(cte_abs_m):
    arr = np.asarray(cte_abs_m, float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return dict(mean_abs=np.nan, std_abs=np.nan, p95_abs=np.nan, rmse=np.nan, median_abs=np.nan)
    return dict(
        mean_abs=float(np.mean(arr)),
        std_abs=float(np.std(arr)),
        p95_abs=float(np.percentile(arr,95)),
        rmse=float(math.sqrt(np.mean(arr**2))),
        median_abs=float(np.median(arr))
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
    ax.set_xlabel('X (m)', fontsize=14, fontweight='bold')
    ax.set_ylabel('Y (m)', fontsize=14, fontweight='bold')
    ax.axis('equal')
    ax.grid(True, alpha=0.3)
    leg = ax.legend(
        loc='best',
        fontsize=11,
        frameon=True,
        fancybox=True,
        framealpha=0.6,
        borderpad=0.3,
        handlelength=1.8,
        handletextpad=0.6,
        borderaxespad=0.6
    )
    for text in leg.get_texts():
        text.set_fontweight('normal')
    fig.tight_layout()
    fig.savefig(out_png, dpi=300, bbox_inches='tight')
    plt.close(fig)

def save_panel_b_cte_heat_with_sign(path_resampled, cte_abs_m, cte_signed_m, out_png):
    """
    热图按 |CTE| 着色（inferno），并叠加方向信息：
      - 正号：红色小点
      - 负号：蓝色小点
    """
    plt.ioff()
    fig, ax = plt.subplots(figsize=(5.6, 4.4))
    sc = ax.scatter(
        path_resampled[:,0], path_resampled[:,1],
        c=cte_abs_m, cmap='inferno', s=10, edgecolors='none'
    )
    ax.plot(path_resampled[:,0], path_resampled[:,1], '-', color='black', lw=0.8, alpha=0.5)

    # 叠加方向点（稀疏显示，避免过密）：每隔 k 个点绘制一个方向点
    k = max(1, len(path_resampled)//2000)  # 最多约 2000 个方向点
    idxs = np.arange(0, len(path_resampled), k)
    pos_mask = cte_signed_m[idxs] >= 0
    neg_mask = ~pos_mask
    ax.scatter(path_resampled[idxs][pos_mask,0], path_resampled[idxs][pos_mask,1],
               s=8, c='red', alpha=0.6, edgecolors='none', label='CTE sign: +')
    ax.scatter(path_resampled[idxs][neg_mask,0], path_resampled[idxs][neg_mask,1],
               s=8, c='blue', alpha=0.6, edgecolors='none', label='CTE sign: -')

    cb = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label('CTE magnitude |CTE| (m)', fontsize=14, fontweight='bold')
    ax.set_xlabel('X (m)', fontsize=14, fontweight='bold')
    ax.set_ylabel('Y (m)', fontsize=14, fontweight='bold')
    ax.axis('equal'); ax.grid(True, alpha=0.3)

    leg = ax.legend(
        loc='best',
        fontsize=10,
        frameon=True,
        fancybox=True,
        framealpha=0.6,
        borderpad=0.3,
        handlelength=1.8,
        handletextpad=0.6,
        borderaxespad=0.6
    )
    for text in leg.get_texts():
        text.set_fontweight('normal')

    fig.tight_layout()
    fig.savefig(out_png, dpi=300, bbox_inches='tight'); plt.close(fig)

def save_panel_c_latency(latency_ms, latency_label, out_png):
    plt.ioff()
    fig, ax = plt.subplots(figsize=(5.6, 4.4))
    if latency_ms is not None and len(latency_ms) > 0:
        ax.hist(latency_ms, bins=40, color='#1f77b4', edgecolor='black', alpha=0.8)
        ax.set_xlabel(f'{latency_label} (ms)', fontsize=14, fontweight='bold')
        ax.set_ylabel('Count', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3)
    else:
        ax.text(0.5, 0.5, 'No latency samples', ha='center', va='center', transform=ax.transAxes, fontsize=14, fontweight='bold')
        ax.axis('off')
    fig.tight_layout()
    fig.savefig(out_png, dpi=300, bbox_inches='tight'); plt.close(fig)

def plot_figure_5_1_all(path_resampled, poses_xy, cte_abs_m, cte_signed_m, latency_ms, latency_label, out_png):
    plt.ioff()
    fig = plt.figure(figsize=(14, 4.4))
    ax1 = fig.add_subplot(1,3,1)
    ax1.plot(path_resampled[:,0], path_resampled[:,1], '-', color='black', lw=2, label='Reference Path Γ')
    ax1.plot(poses_xy[:,0], poses_xy[:,1], '-', color='#2ca02c', lw=1.5, alpha=0.9, label='Actual Trajectory X')
    ax1.set_xlabel('X (m)', fontsize=14, fontweight='bold')
    ax1.set_ylabel('Y (m)', fontsize=14, fontweight='bold')
    ax1.axis('equal'); ax1.grid(True, alpha=0.3)
    leg1 = ax1.legend(loc='best', fontsize=20)
    for text in leg1.get_texts():
        text.set_fontweight('bold')

    ax2 = fig.add_subplot(1,3,2)
    sc = ax2.scatter(path_resampled[:,0], path_resampled[:,1],
                     c=cte_abs_m, cmap='inferno', s=10, edgecolors='none')
    ax2.plot(path_resampled[:,0], path_resampled[:,1], '-', color='black', lw=0.8, alpha=0.5)

    # 叠加正负方向
    k = max(1, len(path_resampled)//2000)
    idxs = np.arange(0, len(path_resampled), k)
    pos_mask = cte_signed_m[idxs] >= 0
    neg_mask = ~pos_mask
    ax2.scatter(path_resampled[idxs][pos_mask,0], path_resampled[idxs][pos_mask,1],
                s=8, c='red', alpha=0.6, edgecolors='none', label='CTE sign: +')
    ax2.scatter(path_resampled[idxs][neg_mask,0], path_resampled[idxs][neg_mask,1],
                s=8, c='blue', alpha=0.6, edgecolors='none', label='CTE sign: -')

    cb = fig.colorbar(sc, ax=ax2, fraction=0.046, pad=0.04)
    cb.set_label('CTE magnitude |CTE| (m)', fontsize=14, fontweight='bold')
    ax2.set_xlabel('X (m)', fontsize=14, fontweight='bold')
    ax2.set_ylabel('Y (m)', fontsize=14, fontweight='bold')
    ax2.axis('equal'); ax2.grid(True, alpha=0.3)
    ax2.legend(loc='best', fontsize=10)

    ax3 = fig.add_subplot(1,3,3)
    if latency_ms is not None and len(latency_ms) > 0:
        ax3.hist(latency_ms, bins=40, color='#1f77b4', edgecolor='black', alpha=0.8)
        ax3.set_xlabel(f'{latency_label} (ms)', fontsize=14, fontweight='bold')
        ax3.set_ylabel('Count', fontsize=14, fontweight='bold')
        ax3.grid(True, alpha=0.3)
    else:
        ax3.text(0.5, 0.5, 'No latency samples', ha='center', va='center', transform=ax3.transAxes, fontsize=14, fontweight='bold')
        ax3.axis('off')

    plt.tight_layout()
    fig.savefig(out_png, dpi=300, bbox_inches='tight'); plt.close(fig)

# ============ 主流程 ============

def main():
    ap = argparse.ArgumentParser(description="Stage 1 Baseline (CSV) -- CTE with progress-constrained NN; absolute stats; meters")
    ap.add_argument("--base_dir", type=str, default="../data/20250820_193054")
    ap.add_argument("--path_csv", type=str, default="path_20250820_192918.csv")
    ap.add_argument("--pose_csv", type=str, default="transformed_pose_20250820_192918.csv")
    ap.add_argument("--planner_csv", type=str, default="planner_timing_20250820_193152.csv")
    ap.add_argument("--r2v_csv", type=str, default="r2v_latency_20250820_193152.csv")
    ap.add_argument("--ds", type=float, default=0.05, help="resample spacing (m) for Γ")
    ap.add_argument("--pose_stride", type=int, default=1, help="use every K-th pose to speed up (>=1)")
    ap.add_argument("--out_root", type=str, default="./results")
    ap.add_argument("--no_split_panels", action="store_true", help="save a single combined figure instead of three")
    ap.add_argument("--no_kdtree", action="store_true", help="disable KDTree and use brute-force")
    ap.add_argument("--nn_s_window_m", type=float, default=2.0, help="progress window on path s for NN (meters)")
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

    # 3) CTE：带路径进度窗口的最近邻匹配；统计为无符号
    use_kdtree = (not args.no_kdtree) and HAS_KDTREE
    cte_signed, cte_abs, match_idx = cte_with_progress_window(
        P_resampled, X_xy, win_s=max(0.1, float(args.nn_s_window_m)), use_kdtree=use_kdtree
    )

    # 4) 延迟：优先 ΔT_SUT（planner），回退 R2V
    latency_ms = load_planner_latency_ms(planner_csv)
    latency_label = "ΔT_SUT (planner)"
    latency_source = "planner_csv"
    if latency_ms.size == 0:
        latency_ms = load_r2v_latency_ms(r2v_csv)
        latency_label = "R2V latency"
        latency_source = "r2v_csv" if latency_ms.size > 0 else "none"

    # 5) 统计与输出（单位：米），无符号
    stats_cte = summarize_abs_cte_m(cte_abs)
    stats_lat = summarize_latency_ms(latency_ms)

    # 表格（米）
    df_table = pd.DataFrame([{
        "CTE_mean_abs_m": stats_cte["mean_abs"],
        "CTE_std_abs_m": stats_cte["std_abs"],
        "CTE_median_abs_m": stats_cte["median_abs"],
        "CTE_p95_abs_m": stats_cte["p95_abs"],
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
        "nn_s_window_m": float(max(0.1, float(args.nn_s_window_m))),
    }])
    csv_out = os.path.join(out_dir, "table_5_1_metrics.csv")
    df_table.to_csv(csv_out, index=False)

    # values.txt（米）
    values_path = os.path.join(out_dir, "table_5_1_values.txt")
    with open(values_path, "w") as f:
        f.write(f"CTE_mean_abs_m={stats_cte['mean_abs']:.6f}\n")
        f.write(f"CTE_std_abs_m={stats_cte['std_abs']:.6f}\n")
        f.write(f"CTE_median_abs_m={stats_cte['median_abs']:.6f}\n")
        f.write(f"CTE_p95_abs_m={stats_cte['p95_abs']:.6f}\n")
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
        f.write(f"nn_s_window_m={float(max(0.1, float(args.nn_s_window_m))):.3f}\n")

    # 6) 图：拆分或合并输出，图(b)颜色条单位为 m，并叠加正负方向信息
    if args.no_split_panels:
        fig_out_all = os.path.join(out_dir, "fig_5_1_autoware_progress_nn_abs.png")
        plot_figure_5_1_all(P_resampled, X_xy, cte_abs, cte_signed, latency_ms, latency_label, fig_out_all)
        print(f"- Combined figure saved: {fig_out_all}")
    else:
        fig_a = os.path.join(out_dir, "fig_autoware_progress_nn_abs_a.png")
        fig_b = os.path.join(out_dir, "fig_autoware_progress_nn_abs_b.png")
        fig_c = os.path.join(out_dir, "fig_autoware_progress_nn_abs_c.png")
        save_panel_a(P_resampled, X_xy, fig_a)
        save_panel_b_cte_heat_with_sign(P_resampled, cte_abs, cte_signed, fig_b)
        save_panel_c_latency(latency_ms, latency_label, fig_c)
        print(f"- Split figures saved:\n  {fig_a}\n  {fig_b}\n  {fig_c}")

    # 控制台摘要（米）
    print("\n=== Stage 1: Progress-constrained CTE (absolute stats) ===")
    print(f"- Path ds used: {ds_eff} m, pose_stride: {max(1, args.pose_stride)}, KDTree available/used: {HAS_KDTREE}/{use_kdtree}")
    print(f"- Progress window: {float(max(0.1, float(args.nn_s_window_m))):.2f} m")
    print(f"- |CTE| RMSE: {stats_cte['rmse']:.4f} m; mean ± std: {stats_cte['mean_abs']:.4f} ± {stats_cte['std_abs']:.4f} m; median: {stats_cte['median_abs']:.4f} m; p95: {stats_cte['p95_abs']:.4f} m")
    if stats_lat["N"] > 0:
        print(f"- {latency_label}: mean ± std: {stats_lat['mean']:.1f} ± {stats_lat['std']:.1f} ms (p95: {stats_lat['p95']:.1f}, N={stats_lat['N']})")
    else:
        print("- No latency samples found.")
    print("\nOutputs dir:", out_dir)

if __name__ == "__main__":
    main()