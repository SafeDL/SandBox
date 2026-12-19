#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os, sys, argparse, math
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# KDTree optional
try:
    from scipy.spatial import cKDTree as KDTree
    HAS_KDTREE = True
except Exception:
    HAS_KDTREE = False

# ========= basic I/O =========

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

# ========= CSV load =========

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

# ========= path cleaning / resample =========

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
    if length > 5000: return max(ds, 0.2)
    if length > 2000: return max(ds, 0.1)
    return ds

# ========= CTE computation =========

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
        idxs = kdt.query(path, k=1)[1]
        match_idx = idxs.astype(int)
    else:
        M = len(path)
        match_idx = np.empty(M, dtype=int)
        block = 8192
        P2 = np.sum(poses*poses, axis=1, keepdims=True).T
        for i0 in range(0, M, block):
            G = path[i0:i0+block]
            G2 = np.sum(G*G, axis=1, keepdims=True)
            GP = G @ poses.T
            D2 = G2 + P2 - 2.0*GP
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

# ========= residual bottom map helpers =========

def load_finalcoor_csv(path):
    """
    final_coordinates.csv 默认至少包含:
    - tracker_x, tracker_z
    - 若存在 err_ours_m 直接使用；否则若存在 (laser_x_aligned, laser_z_aligned) 与 (tracker_x, tracker_z)，则 err = ||tracker - laser_aligned||
    - 若只有 (laser_x, laser_z) 则同理计算。
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"finalcoor not found: {path}")
    df = pd.read_csv(path)
    need_trk = ["tracker_x","tracker_z"]
    for c in need_trk:
        if c not in df.columns:
            raise ValueError(f"finalcoor missing column: {c}")
    tracker = df[["tracker_x","tracker_z"]].to_numpy(float)
    if "err_ours_m" in df.columns:
        err_m = df["err_ours_m"].astype(float).to_numpy()
    else:
        cand = None
        if {"laser_x_aligned","laser_z_aligned"}.issubset(df.columns):
            cand = df[["laser_x_aligned","laser_z_aligned"]].to_numpy(float)
        elif {"laser_x","laser_z"}.issubset(df.columns):
            cand = df[["laser_x","laser_z"]].to_numpy(float)
        else:
            raise ValueError("finalcoor missing laser columns to compute residuals.")
        err_m = np.linalg.norm(tracker - cand, axis=1)
    return tracker, err_m, df

def apply_affine_points_2d_xy_from_tracker_xz(tracker_xz, T_4x4):
    """
    已知 transformPose = T * tracker（4x4齐次）
    输入: tracker_xz (N,2) in tracker平面(X,Z)，补Y=0 -> tracker (X,Y,Z)
    输出: (N,2) in transformPose平面 (X,Y)
    """
    N = tracker_xz.shape[0]
    pts_trk = np.column_stack([tracker_xz[:,0], np.zeros(N), tracker_xz[:,1]])  # X, Y=0, Z
    pts_h = np.column_stack([pts_trk, np.ones(N)])
    pts_tf_h = (T_4x4 @ pts_h.T).T
    pts_tf = pts_tf_h[:, :3]
    return pts_tf[:, :2]  # X, Y

def idw_field_on_xy(ax, coords_xy, values, grid_res=220, k=24, power=2,
                    mask_radius=0.8, cmap='viridis', vmin=None, vmax=None,
                    alpha=1.0, levels=16, show_points=False, points_kw=None,
                    colorbar_label="Residual (mm)"):
    """
    在 X-Y 平面绘制 IDW 等高线底图
    coords_xy: (N,2) in transformPose X-Y
    values: (N,) 标量（建议 mm）
    """
    from sklearn.neighbors import NearestNeighbors
    coords = np.asarray(coords_xy, float)
    vals = np.asarray(values, float)

    x_min, x_max = np.min(coords[:,0]), np.max(coords[:,0])
    y_min, y_max = np.min(coords[:,1]), np.max(coords[:,1])
    pad_x = 0.03 * (x_max - x_min + 1e-9)
    pad_y = 0.03 * (y_max - y_min + 1e-9)
    x_min -= pad_x; x_max += pad_x
    y_min -= pad_y; y_max += pad_y

    nx = int(grid_res)
    aspect = (y_max - y_min) / (x_max - x_min + 1e-9)
    ny = max(2, int(nx * aspect))
    xs = np.linspace(x_min, x_max, nx)
    ys = np.linspace(y_min, y_max, ny)
    Xg, Yg = np.meshgrid(xs, ys)
    G = np.column_stack([Xg.ravel(), Yg.ravel()])

    nn = NearestNeighbors(n_neighbors=min(k, len(coords)), algorithm='kd_tree')
    nn.fit(coords)
    dists, idxs = nn.kneighbors(G, return_distance=True)
    dists = np.maximum(dists, 1e-8)
    weights = 1.0 / (dists ** power)
    min_dist = dists[:,0]
    mask = min_dist <= mask_radius

    neigh_vals = vals[idxs]
    num = np.sum(weights * neigh_vals, axis=1)
    den = np.sum(weights, axis=1)
    out = np.full(G.shape[0], np.nan, float)
    out[mask] = num[mask] / den[mask]
    V = out.reshape(ny, nx)

    im = ax.contourf(Xg, Yg, V, levels=levels, cmap=cmap, vmin=vmin, vmax=vmax, alpha=alpha, antialiased=True)
    cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label(colorbar_label)
    if show_points:
        kw = dict(s=6, c='white', alpha=0.85, edgecolors='none')
        if isinstance(points_kw, dict): kw.update(points_kw)
        ax.scatter(coords[:,0], coords[:,1], **kw)
    return im

def draw_residual_vectors(ax, coords_xy, vec_xz_in_tf_xy, scale=1.0, color='white', alpha=0.75, lw=0.8, step=1):
    """
    在 X-Y 平面绘制短小的残差向量（提高可读性）
    coords_xy: (N,2) in transformPose (X,Y)
    vec_xz_in_tf_xy: (N,2) 残差向量（已在 X-Y 平面表示，单位 m）
    """
    coords_xy = np.asarray(coords_xy); V = np.asarray(vec_xz_in_tf_xy)
    if step > 1:
        coords_xy = coords_xy[::step]; V = V[::step]
    ax.quiver(coords_xy[:,0], coords_xy[:,1], V[:,0], V[:,1],
              angles='xy', scale_units='xy', scale=1.0/scale,
              color=color, alpha=alpha, width=0.003, linewidth=lw)

# ========= figures A/B/C already in your previous script =========

def save_panel_a(path_resampled, poses_xy, out_png):
    plt.ioff()
    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    ax.plot(path_resampled[:,0], path_resampled[:,1], '-', color='black', lw=2, label='Reference Path Γ')
    ax.plot(poses_xy[:,0], poses_xy[:,1], '-', color='#2ca02c', lw=1.5, alpha=0.9, label='Actual Trajectory X')
    ax.set_title('(a) X vs Γ', fontsize=11)
    ax.set_xlabel('X (m)'); ax.set_ylabel('Y (m)')
    ax.axis('equal'); ax.grid(True, alpha=0.3); ax.legend(loc='best', fontsize=9)
    fig.tight_layout()
    fig.savefig(out_png, dpi=300, bbox_inches='tight'); plt.close(fig)

def save_panel_b_cte_heat(path_resampled, cte_m, out_png):
    plt.ioff()
    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    sc = ax.scatter(path_resampled[:,0], path_resampled[:,1],
                    c=np.abs(cte_m)*1000.0, cmap='inferno', s=12, edgecolors='none')
    ax.plot(path_resampled[:,0], path_resampled[:,1], '-', color='black', lw=0.8, alpha=0.5)
    cb = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.04); cb.set_label('CTE (mm)')
    ax.set_title('(b) CTE heat along Γ (nearest pose)', fontsize=11)
    ax.set_xlabel('X (m)'); ax.set_ylabel('Y (m)')
    ax.axis('equal'); ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_png, dpi=300, bbox_inches='tight'); plt.close(fig)

def save_panel_c_latency(latency_ms, latency_label, out_png):
    plt.ioff()
    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    if latency_ms is not None and len(latency_ms) > 0:
        ax.hist(latency_ms, bins=40, color='#1f77b4', edgecolor='black', alpha=0.85)
        ax.set_title(f'(c) {latency_label} histogram', fontsize=11)
        ax.set_xlabel(f'{latency_label} (ms)'); ax.set_ylabel('Count'); ax.grid(True, alpha=0.3)
    else:
        ax.text(0.5, 0.5, 'No latency samples', ha='center', va='center', transform=ax.transAxes)
        ax.axis('off')
    fig.tight_layout()
    fig.savefig(out_png, dpi=300, bbox_inches='tight'); plt.close(fig)

# ========= main overlay figure =========

def draw_overlay_residual_cte(out_png, T_4x4, finalcoor_csv, path_xy, pose_xy, cte_m,
                              hm_grid_res=240, hm_k=24, hm_power=2, hm_mask_r=0.8,
                              hm_cmap='viridis', hm_vmin_mm=None, hm_vmax_mm=None,
                              cte_cmap='inferno', cte_alpha=0.65, cte_s=10,
                              vec_alpha=0.75, vec_step=4, vec_scale=0.5):
    """
    - 读取 finalcoor（tracker_x, tracker_z, [laser_x_aligned, laser_z_aligned] or err_ours_m）
    - 用 T 把 tracker(X,Z,Y=0) 变换到 transformPose X-Y
    - 残差：err_m -> mm，IDW 绘制 contourf
    - 残差向量：若有激光对齐坐标，绘制短矢量（单位 m，映射到 X-Y）
    - 叠加 CTE：在 path 与 pose 上分别散点着色（CTE mm），并叠加路径/轨迹折线
    """
    tracker_xz, err_m, df_final = load_finalcoor_csv(finalcoor_csv)
    # 残差底图坐标（X-Y）
    trk_xy_tf = apply_affine_points_2d_xy_from_tracker_xz(tracker_xz, T_4x4)

    # 残差向量（可选）
    have_vec = False
    vec_xy_tf = None
    if {"laser_x_aligned","laser_z_aligned"}.issubset(df_final.columns):
        laser_xz = df_final[["laser_x_aligned","laser_z_aligned"]].to_numpy(float)
        # 向量在 tracker 平面是 (tracker - laser) = (dx, dz) 单位 m
        vec_xz = (tracker_xz - laser_xz)  # (dx, dz) in tracker
        # 把向量也映射到 transformPose 的 X-Y：用 T 的线性部分近似
        # 构造 3D 向量 (dx, 0, dz) 在 tracker，再乘 T 的旋转缩放部分
        R = T_4x4[:3,:3]
        v3 = np.column_stack([vec_xz[:,0], np.zeros(len(vec_xz)), vec_xz[:,1]])  # (dx,0,dz)
        v_tf3 = (R @ v3.T).T
        vec_xy_tf = v_tf3[:, :2]
        have_vec = True

    # 绘图
    plt.ioff()
    fig = plt.figure(figsize=(7.8, 6.8))
    ax = fig.add_subplot(1,1,1)

    # 1) 残差等高线底图（mm）
    idw_field_on_xy(ax, trk_xy_tf, err_m*1000.0, grid_res=hm_grid_res, k=hm_k, power=hm_power,
                    mask_radius=hm_mask_r, cmap=hm_cmap,
                    vmin=hm_vmin_mm, vmax=hm_vmax_mm,
                    alpha=1.0, levels=18, show_points=True,
                    points_kw=dict(s=8, c='white', alpha=0.85, edgecolors='none'),
                    colorbar_label="Residual (mm)")

    # 2) 残差向量（m）叠加（可选）
    if have_vec and vec_xy_tf is not None:
        draw_residual_vectors(ax, trk_xy_tf, vec_xy_tf, scale=vec_scale,
                              color='white', alpha=vec_alpha, lw=0.6, step=vec_step)

    # 3) CTE 叠加：路径 Γ 与轨迹 X（mm）
    abs_cte_mm = np.abs(cte_m) * 1000.0
    # 路径 Γ
    sc1 = ax.scatter(path_xy[:,0], path_xy[:,1], c=abs_cte_mm, cmap=cte_cmap,
                     s=cte_s, edgecolors='none', alpha=cte_alpha,
                     vmin=hm_vmin_mm, vmax=hm_vmax_mm)
    ax.plot(path_xy[:,0], path_xy[:,1], '-', color='black', lw=0.9, alpha=0.6, label='Path Γ')
    # 轨迹 X
    sc2 = ax.scatter(pose_xy[:,0], pose_xy[:,1], c=abs_cte_mm[np.clip(np.arange(len(pose_xy)),0,len(abs_cte_mm)-1)],
                     cmap=cte_cmap, s=max(2, cte_s-2), edgecolors='none', alpha=0.45,
                     vmin=hm_vmin_mm, vmax=hm_vmax_mm, label='Trajectory X (colored by CTE near Γ)')
    ax.plot(pose_xy[:,0], pose_xy[:,1], '-', color='#2ca02c', lw=0.9, alpha=0.6, label='Trajectory X')

    # 第二个色条（CTE）
    cbar2 = plt.colorbar(sc1, ax=ax, fraction=0.046, pad=0.012)
    cbar2.set_label('CTE (mm)')

    ax.set_title("Residual contour (IDW, mm) with CTE overlay (mm)")
    ax.set_xlabel('X (m)'); ax.set_ylabel('Y (m)')
    ax.axis('equal'); ax.grid(True, alpha=0.25)
    ax.legend(loc='upper right', fontsize=9, framealpha=0.9)

    # 边界微调
    # 根据残差底图坐标范围稍微扩展一个 padding
    x_min, x_max = np.min(trk_xy_tf[:,0]), np.max(trk_xy_tf[:,0])
    y_min, y_max = np.min(trk_xy_tf[:,1]), np.max(trk_xy_tf[:,1])
    pad_x = 0.03*(x_max-x_min+1e-9); pad_y = 0.03*(y_max-y_min+1e-9)
    ax.set_xlim(x_min-pad_x, x_max+pad_x)
    ax.set_ylim(y_min-pad_y, y_max+pad_y)

    fig.tight_layout()
    fig.savefig(out_png, dpi=300, bbox_inches='tight'); plt.close(fig)

# ========= main =========

def main():
    ap = argparse.ArgumentParser(description="CTE + Residual overlay figure in transformPose coordinates (planar)")
    ap.add_argument("--base_dir", type=str, required=True, help="directory containing path/pose and finalcoor CSVs")
    ap.add_argument("--path_csv", type=str, default="path_20250820_192918.csv")
    ap.add_argument("--pose_csv", type=str, default="transformed_pose_20250820_192918.csv")
    ap.add_argument("--finalcoor_csv", type=str, default="final_coordinates.csv", help="finalcoor CSV filename in base_dir")
    ap.add_argument("--ds", type=float, default=0.05, help="resample spacing (m)")
    ap.add_argument("--pose_stride", type=int, default=1)
    ap.add_argument("--out_root", type=str, default="./results")
    # residual/cte drawing parameters
    ap.add_argument("--hm_grid_res", type=int, default=240)
    ap.add_argument("--hm_k", type=int, default=24)
    ap.add_argument("--hm_power", type=int, default=2)
    ap.add_argument("--hm_mask_r", type=float, default=0.8)
    ap.add_argument("--hm_cmap", type=str, default="viridis")
    ap.add_argument("--hm_vmin_mm", type=float, default=0.0)
    ap.add_argument("--hm_vmax_mm", type=float, default=50.0)
    ap.add_argument("--cte_cmap", type=str, default="inferno")
    ap.add_argument("--cte_alpha", type=float, default=0.65)
    ap.add_argument("--cte_s", type=int, default=10)
    ap.add_argument("--vec_alpha", type=float, default=0.75)
    ap.add_argument("--vec_step", type=int, default=4)
    ap.add_argument("--vec_scale", type=float, default=0.5)
    # provide T directly in code here (you可改为从文件读)
    ap.add_argument("--use_builtin_T", action="store_true", help="use the hardcoded 4x4 T in script")
    ap.add_argument("--T_file", type=str, default=None, help="optional: path to .npy or .txt 4x4 T; if set, overrides builtin")
    args = ap.parse_args()

    run_tag = os.path.basename(os.path.normpath(args.base_dir))
    out_dir = ensure_out_dir(args.out_root, run_tag)

    # load path / pose
    path_csv = os.path.join(args.base_dir, args.path_csv)
    pose_csv = os.path.join(args.base_dir, args.pose_csv)
    finalcoor_csv = os.path.join(args.base_dir, args.finalcoor_csv)

    if not os.path.exists(path_csv): raise FileNotFoundError(path_csv)
    if not os.path.exists(pose_csv): raise FileNotFoundError(pose_csv)
    if not os.path.exists(finalcoor_csv): raise FileNotFoundError(finalcoor_csv)

    P_raw = load_path_csv(path_csv)
    P_clean = clean_polyline(P_raw, dist_dup=0.01, iqr_factor=3.0)
    ds_eff = auto_adjust_ds(P_clean, args.ds)
    P_resampled = resample_polyline(P_clean, ds=ds_eff)

    X_xy = load_pose_csv(pose_csv, stride=max(1, args.pose_stride))
    if len(X_xy) == 0:
        print("ERROR: empty pose set."); sys.exit(1)

    # compute CTE in transformPose X-Y
    use_kdtree = HAS_KDTREE
    cte_m, _ = cte_by_path_to_nearest_pose(P_resampled, X_xy, use_kdtree=use_kdtree)

    # build/load T
    if args.T_file is not None and os.path.exists(args.T_file):
        ext = os.path.splitext(args.T_file)[1].lower()
        if ext == ".npy":
            T = np.load(args.T_file).astype(float)
        else:
            T = np.loadtxt(args.T_file).astype(float)
    elif args.use_builtin_T:
        T = np.array([
            [ 3.27650037e+01, -9.68207899e-01,  0.00000000e+00, -5.41650474e+01],
            [ 9.68207899e-01,  3.27650037e+01,  0.00000000e+00,  7.28873065e+01],
            [ 0.00000000e+00,  0.00000000e+00,  3.27793059e+01, -5.08468894e-02],
            [ 0.00000000e+00,  0.00000000e+00,  0.00000000e+00,  1.00000000e+00]
        ], dtype=float)
    else:
        raise ValueError("Please pass --use_builtin_T or --T_file to provide the 4x4 T matrix.")

    if T.shape != (4,4):
        raise ValueError(f"T must be 4x4, got {T.shape}")

    # draw overlay
    overlay_png = os.path.join(out_dir, "fig_overlay_residual_cte_xy.png")
    draw_overlay_residual_cte(
        out_png=overlay_png,
        T_4x4=T,
        finalcoor_csv=finalcoor_csv,
        path_xy=P_resampled,
        pose_xy=X_xy,
        cte_m=cte_m,
        hm_grid_res=args.hm_grid_res,
        hm_k=args.hm_k,
        hm_power=args.hm_power,
        hm_mask_r=args.hm_mask_r,
        hm_cmap=args.hm_cmap,
        hm_vmin_mm=args.hm_vmin_mm,
        hm_vmax_mm=args.hm_vmax_mm,
        cte_cmap=args.cte_cmap,
        cte_alpha=args.cte_alpha,
        cte_s=args.cte_s,
        vec_alpha=args.vec_alpha,
        vec_step=args.vec_step,
        vec_scale=args.vec_scale
    )

    # also save the three panels if you want
    save_panel_a(P_resampled, X_xy, os.path.join(out_dir, "fig_5_1a_path_vs_traj.png"))
    save_panel_b_cte_heat(P_resampled, cte_m, os.path.join(out_dir, "fig_5_1b_cte_heat.png"))
    # latency histogram skipped here; you can add if needed

    print("Outputs:")
    print(" - Overlay residual+CTE:", overlay_png)
    print(" - (a) Path vs Traj:", os.path.join(out_dir, "fig_5_1a_path_vs_traj.png"))
    print(" - (b) CTE heat:", os.path.join(out_dir, "fig_5_1b_cte_heat.png"))

if __name__ == "__main__":
    main()