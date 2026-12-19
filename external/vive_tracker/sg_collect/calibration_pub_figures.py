# -*- coding: utf-8 -*-
"""
Calibration publication figures (p1/p2/p3), uniform size, no main titles.

Inputs (CSV):
  - RAW pairs CSV (optional for fig a):
      base_dir/extracted_data/img_data/synchronized_raw_data.csv
      Required columns (default):
        tracker: x, z
        lidar:   distance_2, distance_3
  - Processed pairs CSV (required for figs b/c/d):
      base_dir/extracted_data/img_data/final_coordinates.csv
      Required columns (default):
        tracker: tracker_x, tracker_z
        laser:   laser_x,   laser_z

Note on CSV paths:
  - The code has built-in default CSV paths (see DEFAULT_* constants below).
  - You can still override them via CLI arguments:
      --processed-csv <path>  --raw-csv <path>

Outputs (under the output directory you specify, with timestamped subfolder):
  - fig_a_raw_pairs.png                  (optional)
  - fig_b_filtered_pre.png
  - fig_c_post_alignment.png
  - fig_d_residual_heatmap_idw.png
  - aligned_results.csv                  (optional, ours: affine+MLP)
  - svd_aligned_results.csv              (optional, baseline)
  - summary.txt                          (metrics + artifact list)

How to run (examples):
  # Use built-in default CSV paths (no need to pass CSV paths)
  python3 calibration_pub_figures.py -o ./paper_figures --dpi 600 --sample-rate 0.45

  # Or explicitly pass CSV paths (overrides defaults)
  python3 calibration_pub_figures.py \
    --raw-csv base_dir/extracted_data/img_data/synchronized_raw_data.csv \
    --processed-csv base_dir/extracted_data/img_data/final_coordinates.csv \
    -o ./paper_figures --dpi 600 --sample-rate 0.45

Legend and stats note (how to adjust sizes manually):
  - Top-left legend:
      CLI: --legend-fontsize 14
      or change DEFAULT_LEGEND_FONTSIZE below.
  - Bottom-right stats box (n, RMSE, MAE, P95):
      CLI: --stats-fontsize 13 --stats-box-alpha 0.96 --stats-box-pad 0.35
      or change DEFAULT_STATS_* constants below.

Author: Your Team
"""

import os
import argparse
import logging
from datetime import datetime
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors

# ---------------- built-in default CSV paths ----------------
DEFAULT_PROCESSED_CSV = "./extracted_data/img_data/final_coordinates.csv"
DEFAULT_RAW_CSV       = "./extracted_data/img_data/synchronized_raw_data.csv"

# ---------------- defaults for figure annotations ----------------
DEFAULT_LEGEND_FONTSIZE = 20   # larger, clearer legend (top-left)
DEFAULT_STATS_FONTSIZE  = 15   # larger, clearer stats (bottom-right)
DEFAULT_STATS_BOX_ALPHA = 0.96
DEFAULT_STATS_BOX_PAD   = 0.35  # padding inside bbox

# ---------------- style ----------------
def set_style():
    try:
        plt.style.use('seaborn-v0_8')
    except Exception:
        try:
            plt.style.use('seaborn')
        except Exception:
            plt.style.use('default')
    plt.rcParams.update({
        'axes.grid': True,
        'grid.alpha': 0.25,
        'figure.facecolor': 'white',
        'axes.facecolor': 'white',
        'savefig.facecolor': 'white',
        'font.size': 11,
        'legend.fontsize': DEFAULT_LEGEND_FONTSIZE,  # will be overridden by CLI
        'axes.labelsize': 12,
        'xtick.labelsize': 11,
        'ytick.labelsize': 11
    })

set_style()
RANDOM_STATE = 42

# Known rotation prior (2x2)
R_EULER_3D = np.array([
    [ 0.67654891, -0.73639770,  0.0],
    [ 0.73639770,  0.67654891,  0.0],
    [ 0.0       ,  0.0       ,  1.0]
])
R_KNOWN_2D = R_EULER_3D[0:2, 0:2]

# RANSAC / MLP params
RANSAC_ITERATIONS = 3000
RANSAC_MIN_SAMPLE_SIZE = 8
RANSAC_MAX_SAMPLE_SIZE = 100
RANSAC_BASE_THRESHOLD = 0.02  # meters
REGULARIZATION_LAMBDA = 1e-8

MLP_HIDDEN_LAYERS = (512, 256, 128, 64, 32)
MLP_MAX_ITER = 5000
MLP_EARLY_STOPPING = True
MLP_VALIDATION_FRACTION = 0.15
MLP_LEARNING_RATE = 0.0005
MLP_ALPHA = 0.0001

# -------------- logging --------------
def setup_logging():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

# -------------- math helpers --------------
def find_affine_transform_robust(src, tgt, regularization=REGULARIZATION_LAMBDA):
    n = src.shape[0]
    if n < 3:
        return None
    A = np.zeros((2*n, 6))
    for i in range(n):
        x, z = src[i]
        A[2*i]   = [x, z, 1, 0, 0, 0]
        A[2*i+1] = [0, 0, 0, x, z, 1]
    b = tgt.reshape(-1)
    ATA = A.T @ A + regularization * np.eye(6)
    ATb = A.T @ b
    try:
        p = np.linalg.solve(ATA, ATb)
    except np.linalg.LinAlgError:
        p, *_ = np.linalg.lstsq(A, b, rcond=regularization)
    a, b_, tx, c, d, ty = p
    T = np.array([[a, b_, tx],
                  [c, d , ty],
                  [0, 0 ,  1]])
    return T

def apply_affine(points, T):
    pts_h = np.hstack([points, np.ones((points.shape[0],1))])
    out = (T @ pts_h.T).T[:, :2]
    return out

def single_stage_ransac(src, tgt, threshold, iterations):
    n = len(src)
    sample_size = max(RANSAC_MIN_SAMPLE_SIZE, min(RANSAC_MAX_SAMPLE_SIZE, int(0.03*n)))
    best_T, best_inliers, best_score = None, None, -np.inf
    rng = np.random.default_rng(RANDOM_STATE)
    for _ in range(iterations):
        idx = rng.choice(n, sample_size, replace=False)
        T = find_affine_transform_robust(src[idx], tgt[idx])
        if T is None:
            continue
        pred = apply_affine(src, T)
        d = np.linalg.norm(tgt - pred, axis=1)
        inliers = np.where(d < threshold)[0]
        if len(inliers) == 0:
            continue
        inlier_err = float(np.mean(d[inliers]))
        score = len(inliers) - 10000*inlier_err
        if score > best_score and len(inliers) > max(sample_size, int(0.1*n)):
            best_score = score
            best_inliers = inliers
            best_T = find_affine_transform_robust(src[inliers], tgt[inliers])
    return best_T, best_inliers

def multi_stage_ransac_affine(src, tgt, base_threshold=RANSAC_BASE_THRESHOLD):
    logging.info("RANSAC affine...")
    n = len(src)
    T1, inl1 = single_stage_ransac(src, tgt, base_threshold*2, RANSAC_ITERATIONS//2)
    if T1 is None or inl1 is None or len(inl1) < 0.3*n:
        logging.warning("Coarse stage weak; using single-stage.")
        return single_stage_ransac(src, tgt, base_threshold, RANSAC_ITERATIONS)
    T2, inl2_local = single_stage_ransac(src[inl1], tgt[inl1], base_threshold, RANSAC_ITERATIONS//2)
    if T2 is None or inl2_local is None:
        return T1, inl1
    inl2 = inl1[inl2_local]
    logging.info(f"Inliers: {len(inl2)}/{n}")
    return T2, inl2

def extract_features(points, center_point=None):
    if center_point is None:
        center_point = np.mean(points, axis=0)
    cp = center_point
    feats = points.copy()
    rel = points - cp
    r = np.linalg.norm(rel, axis=1, keepdims=True)
    ang = np.arctan2(rel[:,1], rel[:,0]).reshape(-1,1)
    feats = np.hstack([feats, r, ang, np.sin(ang), np.cos(ang), rel])
    q = np.column_stack([points[:,0]**2, points[:,1]**2, points[:,0]*points[:,1]])
    c = np.column_stack([points[:,0]**3, points[:,1]**3,
                         points[:,0]**2*points[:,1], points[:,0]*points[:,1]**2])
    rp = np.column_stack([r**2, r**3, np.sqrt(r+1e-8)])
    feats = np.hstack([feats, q, c, rp])
    for freq in [0.5, 1.0, 2.0]:
        tf = np.column_stack([
            np.sin(freq*points[:,0]), np.cos(freq*points[:,0]),
            np.sin(freq*points[:,1]), np.cos(freq*points[:,1]),
            np.sin(freq*(points[:,0]+points[:,1])),
            np.cos(freq*(points[:,0]+points[:,1]))
        ])
        feats = np.hstack([feats, tf])
    return feats

def affine_mlp_align(tracker, laser):
    laser_rot = (R_KNOWN_2D @ laser.T).T
    T_aff, _ = multi_stage_ransac_affine(laser_rot, tracker)
    if T_aff is None:
        logging.warning("Affine failing; using identity.")
        T_aff = np.array([[1,0,0],[0,1,0],[0,0,1]])
    laser_aff = apply_affine(laser_rot, T_aff)
    residuals = tracker - laser_aff
    center_point = np.mean(laser_aff, axis=0)
    X = extract_features(laser_aff, center_point=center_point)
    feat_scaler = StandardScaler()
    y_scaler = StandardScaler()
    Xs = feat_scaler.fit_transform(X)
    Ys = y_scaler.fit_transform(residuals)
    mlp = MLPRegressor(
        hidden_layer_sizes=MLP_HIDDEN_LAYERS,
        activation='relu',
        solver='adam',
        max_iter=MLP_MAX_ITER,
        random_state=RANDOM_STATE,
        early_stopping=MLP_EARLY_STOPPING,
        validation_fraction=MLP_VALIDATION_FRACTION,
        learning_rate_init=MLP_LEARNING_RATE,
        alpha=MLP_ALPHA
    )
    logging.info("Training MLP residual...")
    mlp.fit(Xs, Ys)
    pred_res = y_scaler.inverse_transform(mlp.predict(Xs))
    laser_post = laser_aff + pred_res
    return laser_post, dict(T_affine=T_aff, center=center_point,
                            feat_scaler=feat_scaler, y_scaler=y_scaler, mlp=mlp)

# ---------- SVD rigid alignment baseline (2D Kabsch) ----------
def svd_rigid_align(src, tgt, allow_scale=False):
    """
    Align src (Nx2) to tgt (Nx2) with rigid transform:
    - If allow_scale=False: rotation + translation
    - If allow_scale=True: similarity (uniform scale + R + t)
    Returns: aligned_src (Nx2), dict(R, t, s)
    """
    src = np.asarray(src, dtype=float)
    tgt = np.asarray(tgt, dtype=float)
    c_src = src.mean(axis=0)
    c_tgt = tgt.mean(axis=0)
    X = src - c_src
    Y = tgt - c_tgt
    H = X.T @ Y
    U, S, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[1, :] *= -1
        R = Vt.T @ U.T
    s = 1.0
    if allow_scale:
        var = np.sum(X**2)
        s = np.sum(S) / (var + 1e-12)
    aligned = (s * (R @ X.T)).T + c_tgt
    t = c_tgt - s * (R @ c_src)
    return aligned, dict(R=R, t=t, s=s)

# -------------- plotting helpers --------------
def legend_top_left(ax, fontsize=None):
    leg = ax.legend(loc='upper left', frameon=True, fontsize=fontsize)
    if leg:
        leg.get_frame().set_alpha(0.9)
        leg.get_frame().set_facecolor('white')

def scatter_two_sets(ax, A, B, labelA, labelB, colorA, colorB,
                     markerA='o', markerB='o', alphaA=0.9, alphaB=0.9,
                     sA=10, sB=10, sample_rate=1.0, edgeB='none',
                     legend_fontsize=DEFAULT_LEGEND_FONTSIZE):
    n = min(len(A), len(B))
    if sample_rate < 1.0:
        rng = np.random.default_rng(RANDOM_STATE)
        keep = rng.random(n) < sample_rate
        A = A[keep]; B = B[keep]
    ax.scatter(A[:,0], A[:,1], s=sA, alpha=alphaA, c=colorA, marker=markerA,
               edgecolors='none', label=labelA)
    ax.scatter(B[:,0], B[:,1], s=sB, alpha=alphaB, c=colorB, marker=markerB,
               edgecolors=edgeB, linewidths=0.4 if edgeB!='none' else None, label=labelB)
    ax.axis('equal'); ax.grid(True, alpha=0.3)
    ax.set_xlabel("X [m]"); ax.set_ylabel("Z [m]")
    legend_top_left(ax, fontsize=legend_fontsize)

def add_stats_box(ax, errors_m, corner='br',
                  fontsize=DEFAULT_STATS_FONTSIZE,
                  box_alpha=DEFAULT_STATS_BOX_ALPHA,
                  box_pad=DEFAULT_STATS_BOX_PAD):
    """
    显示 n、RMSE、MAE、P95（单位 mm）
    手动调整方法：
      - 字号：调用处传入 fontsize，或在 CLI 使用 --stats-fontsize。
      - 背景透明度：传入 box_alpha 或 CLI --stats-box-alpha。
      - 内边距：传入 box_pad 或 CLI --stats-box-pad。
    """
    errors_m = np.asarray(errors_m).astype(float)
    n = len(errors_m)
    rmse = float(np.sqrt(np.mean(errors_m**2)))
    mae  = float(np.mean(np.abs(errors_m)))
    p95  = float(np.percentile(errors_m, 95))
    txt = (
        f"n={n:,}\n"
        f"RMSE={rmse*1000:.2f} mm\n"
        f"MAE={mae*1000:.2f} mm\n"
        f"P95={p95*1000:.2f} mm"
    )
    x = 0.02 if corner in ('bl','tl') else 0.98
    y = 0.02 if corner in ('bl','br') else 0.98
    ha = 'left' if x==0.02 else 'right'
    va = 'bottom' if y==0.02 else 'top'
    ax.text(x, y, txt, ha=ha, va=va, transform=ax.transAxes,
            bbox=dict(boxstyle='round', facecolor='white', alpha=box_alpha, pad=box_pad),
            fontsize=fontsize)

def draw_raw_pairs(ax, tracker_raw, lidar_raw, show_lines=False, sample_rate=1.0,
                   colorA="#1f78b4", colorB="#ff7f0e", legend_fontsize=DEFAULT_LEGEND_FONTSIZE):
    n = len(tracker_raw)
    if sample_rate < 1.0:
        rng = np.random.default_rng(RANDOM_STATE)
        keep = rng.random(n) < sample_rate
        tracker_raw = tracker_raw[keep]
        lidar_raw   = lidar_raw[keep]
    ax.scatter(tracker_raw[:,0], tracker_raw[:,1], s=10, alpha=0.9, c=colorA, marker='o',
               edgecolors='none', label='Tracker')
    ax.scatter(lidar_raw[:,0],   lidar_raw[:,1],   s=10, alpha=0.9, c=colorB, marker='o',
               edgecolors='none', label='Lidar')
    if show_lines:
        step = max(1, len(tracker_raw)//800)
        for i in range(0, len(tracker_raw), step):
            ax.plot([tracker_raw[i,0], lidar_raw[i,0]],
                    [tracker_raw[i,1], lidar_raw[i,1]],
                    color='gray', alpha=0.2, linewidth=0.5)
    ax.axis('equal'); ax.grid(True, alpha=0.3)
    ax.set_xlabel("X [m]"); ax.set_ylabel("Z [m]")
    legend_top_left(ax, fontsize=legend_fontsize)

# ---------- IDW residual heatmap ----------
def residual_heatmap_idw(ax, coords, errors_m, grid_res=200, k=24, power=2, mask_radius=0.6,
                         cmap='viridis', vmin=None, vmax=None, show_points=True):
    coords = np.asarray(coords)
    e_mm = np.asarray(errors_m) * 1000.0

    # Grid
    x_min, x_max = np.min(coords[:,0]), np.max(coords[:,0])
    z_min, z_max = np.min(coords[:,1]), np.max(coords[:,1])
    pad_x = 0.02 * (x_max - x_min + 1e-9)
    pad_z = 0.02 * (z_max - z_min + 1e-9)
    x_min -= pad_x; x_max += pad_x
    z_min -= pad_z; z_max += pad_z

    nx = int(grid_res)
    aspect = (z_max - z_min) / (x_max - x_min + 1e-9)
    nz = max(2, int(nx * aspect))
    xs = np.linspace(x_min, x_max, nx)
    zs = np.linspace(z_min, z_max, nz)
    Xg, Zg = np.meshgrid(xs, zs)
    grid_pts = np.column_stack([Xg.ravel(), Zg.ravel()])

    # Nearest neighbors
    nn = NearestNeighbors(n_neighbors=min(k, len(coords)), algorithm='kd_tree')
    nn.fit(coords)
    dists, idxs = nn.kneighbors(grid_pts, return_distance=True)

    # IDW weights
    dists = np.maximum(dists, 1e-8)
    weights = 1.0 / (dists ** power)

    # Mask far grids to avoid extrapolation
    min_dist = dists[:, 0]
    mask = min_dist <= mask_radius

    # Weighted average
    e_neighbors = e_mm[idxs]  # (M, k)
    num = np.sum(weights * e_neighbors, axis=1)
    den = np.sum(weights, axis=1)
    vals = np.full(grid_pts.shape[0], np.nan, dtype=float)
    vals[mask] = num[mask] / den[mask]

    V = vals.reshape(nz, nx)

    # Plot
    im = ax.contourf(Xg, Zg, V, levels=15, cmap=cmap, vmin=vmin, vmax=vmax)
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label('Residual (mm)')
    if show_points:
        ax.scatter(coords[:,0], coords[:,1], s=8, c='white', alpha=0.9, edgecolors='none')
    ax.set_xlabel('X [m]'); ax.set_ylabel('Z [m]')
    ax.axis('equal'); ax.set_xlim(x_min, x_max); ax.set_ylim(z_min, z_max)
    return im

# -------------- data loading --------------
def load_raw_csv(path, cols_raw):
    if path is None or not os.path.exists(path):
        return None
    df = pd.read_csv(path)
    tx = cols_raw['tracker_x']; tz = cols_raw['tracker_z']
    lx = cols_raw['lidar_x'];   lz = cols_raw['lidar_z']
    if not {tx,tz,lx,lz}.issubset(df.columns):
        raise ValueError(f"RAW CSV missing columns. Needed: {tx},{tz},{lx},{lz}")
    tracker = df[[tx,tz]].to_numpy()
    lidar   = df[[lx,lz]].to_numpy()
    return tracker, lidar, df

def load_processed_csv(path, cols_proc):
    if path is None or not os.path.exists(path):
        raise FileNotFoundError(f"processed_csv not found: {path}")
    df = pd.read_csv(path)
    tx = cols_proc['tracker_x']; tz = cols_proc['tracker_z']
    lx = cols_proc['laser_x'];   lz = cols_proc['laser_z']
    if not {tx,tz,lx,lz}.issubset(df.columns):
        raise ValueError(f"Processed CSV missing required columns: {tx},{tz},{lx},{lz}")
    tracker = df[[tx,tz]].to_numpy()
    laser   = df[[lx,lz]].to_numpy()
    return tracker, laser, df

# -------------- metrics --------------
def compute_metrics(errors_m):
    errors_m = np.asarray(errors_m)
    rmse = float(np.sqrt(np.mean(errors_m**2)))
    mae  = float(np.mean(np.abs(errors_m)))
    p95  = float(np.percentile(errors_m, 95))
    return dict(RMSE_mm=rmse*1000.0, MAE_mm=mae*1000.0, P95_mm=p95*1000.0)

def metrics_to_str(name, m):
    return f"{name}: RMSE={m['RMSE_mm']:.2f} mm | MAE={m['MAE_mm']:.2f} mm | P95={m['P95_mm']:.2f} mm"

# -------------- main generation --------------
def generate_all(args):
    # update fontsizes from CLI
    plt.rcParams['legend.fontsize'] = args.legend_fontsize

    os.makedirs(args.output, exist_ok=True)
    out_dir = os.path.join(args.output, f"pub_calib_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
    os.makedirs(out_dir, exist_ok=True)

    # Load processed (required)
    cols_proc = dict(
        tracker_x=args.proc_tracker_x,
        tracker_z=args.proc_tracker_z,
        laser_x=args.proc_laser_x,
        laser_z=args.proc_laser_z
    )
    tracker_p, laser_p, df_proc = load_processed_csv(args.processed_csv, cols_proc)

    fig_size = (args.fig_w, args.fig_h)

    # (a) RAW pairs
    pathA = None
    if not args.no_raw and args.raw_csv:
        cols_raw = dict(
            tracker_x=args.raw_tracker_x,
            tracker_z=args.raw_tracker_z,
            lidar_x=args.raw_lidar_x,
            lidar_z=args.raw_lidar_z
        )
        try:
            raw_loaded = load_raw_csv(args.raw_csv, cols_raw)
            if raw_loaded is not None:
                tracker_r, lidar_r, _ = raw_loaded
                figA, axA = plt.subplots(1,1, figsize=fig_size)
                draw_raw_pairs(axA, tracker_r, lidar_r, show_lines=args.show_raw_lines,
                               sample_rate=args.sample_rate,
                               colorA="#1f78b4", colorB="#ff7f0e",
                               legend_fontsize=args.legend_fontsize)
                add_stats_box(axA,
                              np.linalg.norm(tracker_r - lidar_r, axis=1),
                              corner='br',
                              fontsize=args.stats_fontsize,
                              box_alpha=args.stats_box_alpha,
                              box_pad=args.stats_box_pad)
                plt.tight_layout()
                pathA = os.path.join(out_dir, "fig_a_raw_pairs.png")
                plt.savefig(pathA, dpi=args.dpi, bbox_inches='tight'); plt.close(figA)
        except Exception as e:
            logging.warning(f"(a) RAW pairs skipped: {e}")

    # (b) Filtered pairs before alignment
    figB, axB = plt.subplots(1,1, figsize=fig_size)
    scatter_two_sets(axB, tracker_p, laser_p, "Tracker", "Lidar",
                     colorA="#1f78b4", colorB="#ff7f0e",
                     markerA='o', markerB='o',
                     alphaA=0.9, alphaB=0.9, sA=10, sB=10,
                     sample_rate=args.sample_rate,
                     legend_fontsize=args.legend_fontsize)
    errors_pre = np.linalg.norm(tracker_p - laser_p, axis=1)
    add_stats_box(axB, errors_pre, corner='br',
                  fontsize=args.stats_fontsize,
                  box_alpha=args.stats_box_alpha,
                  box_pad=args.stats_box_pad)
    plt.tight_layout()
    pathB = os.path.join(out_dir, "fig_b_filtered_pre.png")
    plt.savefig(pathB, dpi=args.dpi, bbox_inches='tight'); plt.close(figB)

    # (c) Alignments
    # Our method (Affine + MLP)
    laser_post, art = affine_mlp_align(tracker_p, laser_p)
    errors_post = np.linalg.norm(tracker_p - laser_post, axis=1)

    # SVD rigid baseline (2D, no scale)
    laser_svd, svd_params = svd_rigid_align(laser_p, tracker_p, allow_scale=False)
    errors_svd = np.linalg.norm(tracker_p - laser_svd, axis=1)

    figC, axC = plt.subplots(1,1, figsize=fig_size)
    # High contrast colors; optional edges on laser for separation
    scatter_two_sets(axC, tracker_p, laser_post, "Tracker", "Lidar",
                     colorA="#1f78b4", colorB="#ff7f0e",
                     markerA='o', markerB='o',
                     alphaA=0.9, alphaB=0.9, sA=10, sB=10,
                     sample_rate=args.sample_rate, edgeB='none',
                     legend_fontsize=args.legend_fontsize)
    # Optionally overlay SVD points for visual comparison
    if args.show_svd_in_c:
        axC.scatter(laser_svd[:,0], laser_svd[:,1], s=18, facecolors='none',
                    edgecolors='#111111', linewidths=0.7, alpha=0.9, label='Laser (SVD)')
        legend_top_left(axC, fontsize=args.legend_fontsize)
    add_stats_box(axC, errors_post, corner='br',
                  fontsize=args.stats_fontsize,
                  box_alpha=args.stats_box_alpha,
                  box_pad=args.stats_box_pad)
    plt.tight_layout()
    pathC = os.path.join(out_dir, "fig_c_post_alignment.png")
    plt.savefig(pathC, dpi=args.dpi, bbox_inches='tight'); plt.close(figC)

    # (d) Residual heatmap using IDW (ours residuals)
    figH, axH = plt.subplots(1,1, figsize=fig_size)
    try:
        residual_heatmap_idw(axH, coords=tracker_p, errors_m=errors_post,
                             grid_res=args.hm_grid_res, k=24, power=2,
                             mask_radius=0.6, cmap=args.hm_cmap,
                             vmin=args.hm_vmin_mm, vmax=args.hm_vmax_mm,
                             show_points=True)
        plt.tight_layout()
        pathH = os.path.join(out_dir, "fig_d_residual_heatmap_idw.png")
        plt.savefig(pathH, dpi=args.dpi, bbox_inches='tight'); plt.close(figH)
    except Exception as e:
        logging.warning(f"Residual heatmap failed: {e}")
        pathH = None

    # Metrics
    m_pre = compute_metrics(errors_pre)
    m_svd = compute_metrics(errors_svd)
    m_ours = compute_metrics(errors_post)

    # Terminal print
    print("Metrics comparison:")
    print(" -", metrics_to_str("Pre", m_pre))
    print(" -", metrics_to_str("SVD", m_svd))
    print(" -", metrics_to_str("Ours", m_ours))

    # Save aligned csvs
    pathAlignedCsv = None
    if args.save_align_results:
        out_df = df_proc.copy()
        out_df["laser_x_aligned"] = laser_post[:,0]
        out_df["laser_z_aligned"] = laser_post[:,1]
        out_df["err_ours_m"] = errors_post
        pathAlignedCsv = os.path.join(out_dir, "aligned_results.csv")
        out_df.to_csv(pathAlignedCsv, index=False)

    pathSVDCsv = None
    if args.save_svd_results:
        svd_df = df_proc.copy()
        svd_df["laser_x_svd"] = laser_svd[:,0]
        svd_df["laser_z_svd"] = laser_svd[:,1]
        svd_df["err_svd_m"] = errors_svd
        pathSVDCsv = os.path.join(out_dir, "svd_aligned_results.csv")
        svd_df.to_csv(pathSVDCsv, index=False)

    # Summary
    pathSummary = os.path.join(out_dir, "summary.txt")
    with open(pathSummary, "w", encoding="utf-8") as f:
        f.write("Publication Figures Summary\n")
        f.write("="*60 + "\n")
        f.write(f"Time: {datetime.now().isoformat()}\n")
        f.write(f"Processed CSV: {os.path.abspath(args.processed_csv)}\n")
        if args.raw_csv:
            f.write(f"RAW CSV: {os.path.abspath(args.raw_csv)}\n")
        f.write(f"Processed points: {len(df_proc)}\n\n")
        f.write("Metrics (mm):\n")
        f.write(f"  {metrics_to_str('Pre', m_pre)}\n")
        f.write(f"  {metrics_to_str('SVD', m_svd)}\n")
        f.write(f"  {metrics_to_str('Ours', m_ours)}\n\n")
        if pathA: f.write(f"a: {os.path.basename(pathA)}\n")
        f.write(f"b: {os.path.basename(pathB)}\n")
        f.write(f"c: {os.path.basename(pathC)}\n")
        if pathH: f.write(f"d: {os.path.basename(pathH)}\n")
        if pathAlignedCsv: f.write(f"Ours aligned csv: {os.path.basename(pathAlignedCsv)}\n")
        if pathSVDCsv: f.write(f"SVD aligned csv: {os.path.basename(pathSVDCsv)}\n")

    print("Outputs:")
    if pathA: print("- (a):", pathA)
    print("- (b):", pathB)
    print("- (c):", pathC)
    if pathH: print("- (d):", pathH)
    if pathAlignedCsv: print("- ours aligned csv:", pathAlignedCsv)
    if pathSVDCsv: print("- svd aligned csv:", pathSVDCsv)
    print("- summary:", pathSummary)

# -------------- CLI --------------
def build_arg_parser():
    p = argparse.ArgumentParser(description="Generate calibration publication figures (uniform size, no titles).")
    # Processed CSV (can omit to use built-in default)
    p.add_argument("--processed-csv", default=None,
                   help=f"Processed CSV path (filtered pairs). Default: {DEFAULT_PROCESSED_CSV}")
    # Optional raw (can omit to use built-in default)
    p.add_argument("--raw-csv", default=None,
                   help=f"RAW CSV path (for figure a). Default: {DEFAULT_RAW_CSV}")
    p.add_argument("--no-raw", action="store_true", help="Skip figure (a)")
    p.add_argument("--show-raw-lines", action="store_true", help="Show sparse gray pair lines in (a)")
    # Output
    p.add_argument("-o", "--output", default="paper_figures", help="Output directory")
    p.add_argument("--dpi", type=int, default=600, help="Figure dpi")
    p.add_argument("--sample-rate", type=float, default=0.5, help="Visualization subsampling (0~1)")
    p.add_argument("--save-align-results", action="store_true", help="Export aligned laser coordinates (ours)")
    p.add_argument("--save-svd-results", action="store_true", help="Export SVD aligned laser coordinates")
    p.add_argument("--show-svd-in-c", action="store_true", help="Overlay SVD points in figure (c)")
    # Uniform figure size
    p.add_argument("--fig-w", type=float, default=6.0, help="Figure width (inches)")
    p.add_argument("--fig-h", type=float, default=6.0, help="Figure height (inches)")
    # Column mappings for processed
    p.add_argument("--proc-tracker-x", default="tracker_x")
    p.add_argument("--proc-tracker-z", default="tracker_z")
    p.add_argument("--proc-laser-x",   default="laser_x")
    p.add_argument("--proc-laser-z",   default="laser_z")
    # Column mappings for raw
    p.add_argument("--raw-tracker-x", default="x")
    p.add_argument("--raw-tracker-z", default="z")
    p.add_argument("--raw-lidar-x",   default="distance_2")
    p.add_argument("--raw-lidar-z",   default="distance_3")
    # Heatmap (IDW) controls
    p.add_argument("--hm-grid-res", type=int, default=220, help="IDW grid resolution along X")
    p.add_argument("--hm-cmap", default="viridis", help="Colormap for residual heatmap")
    p.add_argument("--hm-vmin-mm", type=float, default=None, help="Heatmap color min in mm")
    p.add_argument("--hm-vmax-mm", type=float, default=None, help="Heatmap color max in mm")
    # Figure annotation size controls
    p.add_argument("--legend-fontsize", type=int, default=DEFAULT_LEGEND_FONTSIZE, help="Legend fontsize (top-left)")
    p.add_argument("--stats-fontsize",  type=int, default=DEFAULT_STATS_FONTSIZE,  help="Stats box fontsize (bottom-right)")
    p.add_argument("--stats-box-alpha", type=float, default=DEFAULT_STATS_BOX_ALPHA, help="Stats box background alpha")
    p.add_argument("--stats-box-pad",   type=float, default=DEFAULT_STATS_BOX_PAD,   help="Stats box padding")
    return p

def main():
    setup_logging()
    parser = build_arg_parser()
    args = parser.parse_args()

    # Fallback to built-in defaults if not provided via CLI
    if not args.processed_csv or args.processed_csv.strip() == "":
        args.processed_csv = DEFAULT_PROCESSED_CSV
    if not args.no_raw:
        # if user didn't pass raw_csv, try default; if user explicitly sets --no-raw, we skip it
        if not args.raw_csv or args.raw_csv.strip() == "":
            args.raw_csv = DEFAULT_RAW_CSV

    # Log which paths are used
    logging.info(f"Using processed CSV: {args.processed_csv}")
    if not args.no_raw and args.raw_csv:
        logging.info(f"Using RAW CSV: {args.raw_csv}")
    else:
        logging.info("RAW figure (a) is skipped.")

    generate_all(args)

if __name__ == "__main__":
    main()