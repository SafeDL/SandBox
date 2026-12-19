# -*- coding: utf-8 -*-
"""
Calibration Visualization & Alignment (Affine + Enhanced MLP) - Publication-ready

What this script does:
- Figure (a): Raw coverage (optional) OR Processed global distribution if raw unavailable.
- Figure (b): Filtered pairs before alignment (no lines, two colors, inset stats).
- Figure (c): Post-alignment overlay using Affine + Enhanced MLP (no lines, inset stats).
- Optional: density heatmap, error histogram/ECDF, removed vs retained overlay, train/test split.

Data expectation:
- processed_csv must have: tracker_x, tracker_z, laser_x, laser_z
- optional world_x, world_z for global plots
- raw_csv optional; if provided, we can overlay removed vs retained via timestamp

CLI examples:
  python3 calibration_viz_and_alignment.py processed.csv -o ./paper_figures
  python3 calibration_viz_and_alignment.py processed.csv --dpi 500 --sample-rate 0.5 -o ./paper_figures
  python3 calibration_viz_and_alignment.py processed.csv --no-heatmap --gen-train-test -o ./paper_figures
  python3 calibration_viz_and_alignment.py processed.csv --save-align-results -o ./paper_figures

Author: Your Team
"""

import os
import argparse
import logging
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ------------------------- Matplotlib/Style -------------------------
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
        'savefig.facecolor': 'white'
    })

set_style()

# ------------------------- Constants -------------------------
PROC_TRACKER_X = "tracker_x"
PROC_TRACKER_Z = "tracker_z"
PROC_LASER_X   = "laser_x"
PROC_LASER_Z   = "laser_z"
PROC_WORLD_X   = "world_x"
PROC_WORLD_Z   = "world_z"

RAW_TIMESTAMP  = "timestamp"

RANDOM_STATE = 42

# Rotation prior from your comparative script (only 2x2 used here)
R_EULER_3D = np.array([
    [ 0.67654891, -0.73639770,  0.0],
    [ 0.73639770,  0.67654891,  0.0],
    [ 0.0       ,  0.0       ,  1.0]
])
R_KNOWN_2D = R_EULER_3D[0:2, 0:2]

# RANSAC params
RANSAC_ITERATIONS = 3000
RANSAC_MIN_SAMPLE_SIZE = 8
RANSAC_MAX_SAMPLE_SIZE = 100
RANSAC_BASE_THRESHOLD = 0.02  # 2 cm
REGULARIZATION_LAMBDA = 1e-8

# MLP params (Enhanced)
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
MLP_HIDDEN_LAYERS = (512, 256, 128, 64, 32)
MLP_MAX_ITER = 5000
MLP_EARLY_STOPPING = True
MLP_VALIDATION_FRACTION = 0.15
MLP_LEARNING_RATE = 0.0005
MLP_ALPHA = 0.0001

# ------------------------- Logging -------------------------
def setup_logging():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s"
    )

# ------------------------- Math helpers -------------------------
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
    logging.info("Running multi-stage RANSAC affine...")
    n = len(src)
    T1, inl1 = single_stage_ransac(src, tgt, base_threshold*2, RANSAC_ITERATIONS//2)
    if T1 is None or inl1 is None or len(inl1) < 0.3*n:
        logging.warning("Coarse RANSAC weak; using single-stage with base threshold.")
        return single_stage_ransac(src, tgt, base_threshold, RANSAC_ITERATIONS)
    T2, inl2_local = single_stage_ransac(src[inl1], tgt[inl1], base_threshold, RANSAC_ITERATIONS//2)
    if T2 is None or inl2_local is None:
        return T1, inl1
    inl2 = inl1[inl2_local]
    logging.info(f"RANSAC inliers: {len(inl2)}/{n}")
    return T2, inl2

# ------------------------- Feature engineering for MLP -------------------------
def extract_comprehensive_features(points, center_point=None, degree_note=True):
    if center_point is None:
        center_point = np.mean(points, axis=0)
    cp = center_point
    # base
    feats = points.copy()
    rel = points - cp
    r = np.linalg.norm(rel, axis=1, keepdims=True)
    ang = np.arctan2(rel[:,1], rel[:,0]).reshape(-1,1)
    feats = np.hstack([feats, r, ang, np.sin(ang), np.cos(ang), rel])
    # quadratic
    q = np.column_stack([points[:,0]**2, points[:,1]**2, points[:,0]*points[:,1]])
    feats = np.hstack([feats, q])
    # cubic
    c = np.column_stack([points[:,0]**3, points[:,1]**3,
                         points[:,0]**2*points[:,1], points[:,0]*points[:,1]**2])
    feats = np.hstack([feats, c])
    # radial powers
    rp = np.column_stack([r**2, r**3, np.sqrt(r+1e-8)])
    feats = np.hstack([feats, rp])
    # trig multi-freq
    for freq in [0.5, 1.0, 2.0]:
        tf = np.column_stack([
            np.sin(freq*points[:,0]), np.cos(freq*points[:,0]),
            np.sin(freq*points[:,1]), np.cos(freq*points[:,1]),
            np.sin(freq*(points[:,0]+points[:,1])),
            np.cos(freq*(points[:,0]+points[:,1]))
        ])
        feats = np.hstack([feats, tf])
    return feats

# ------------------------- Alignment pipeline (Affine + Enhanced MLP) -------------------------
def affine_enhanced_mlp_align(tracker, laser):
    """
    Inputs:
      tracker: Nx2 (target system)
      laser  : Nx2 (source system to be mapped onto tracker)

    Returns:
      pred_post: Nx2 predicted laser->tracker after affine + mlp residual
      artifacts: dict with T_affine, center_point, scalers, mlp, metrics
    """
    # Step 1: Known rotation to laser
    laser_rot = (R_KNOWN_2D @ laser.T).T

    # Step 2: RANSAC affine on rotated laser -> tracker
    T_aff, inliers = multi_stage_ransac_affine(laser_rot, tracker)
    if T_aff is None:
        logging.warning("Affine estimation failed; using identity.")
        T_aff = np.array([[1,0,0],[0,1,0],[0,0,1]])

    laser_aff = apply_affine(laser_rot, T_aff)

    # Step 3: compute residuals and train enhanced MLP
    residuals = tracker - laser_aff
    center_point = np.mean(laser_aff, axis=0)
    X = extract_comprehensive_features(laser_aff, center_point=center_point)
    feat_scaler = StandardScaler()
    Xs = feat_scaler.fit_transform(X)
    tgt_scaler = StandardScaler()
    Ys = tgt_scaler.fit_transform(residuals)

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
    logging.info("Training Enhanced MLP for residuals...")
    mlp.fit(Xs, Ys)
    pred_res_s = mlp.predict(Xs)
    pred_res = tgt_scaler.inverse_transform(pred_res_s)

    # Step 4: final prediction
    pred_post = laser_aff + pred_res

    # Metrics
    err = np.linalg.norm(tracker - pred_post, axis=1)
    rmse = float(np.sqrt(np.mean(err**2)))
    p95  = float(np.percentile(err, 95))
    logging.info(f"Alignment done. RMSE={rmse*1000:.2f} mm, P95={p95*1000:.2f} mm")

    artifacts = dict(
        R_known_2D = R_KNOWN_2D,
        T_affine   = T_aff,
        center_point = center_point,
        feat_scaler = feat_scaler,
        tgt_scaler  = tgt_scaler,
        mlp = mlp,
        rmse = rmse,
        p95 = p95
    )
    return pred_post, artifacts

# ------------------------- Plot helpers -------------------------
def inset_stats(ax, errors_m, title=None):
    mean = float(np.mean(errors_m))
    med  = float(np.median(errors_m))
    p95  = float(np.percentile(errors_m,95))
    rmse = float(np.sqrt(np.mean(errors_m**2)))
    lines = [
        f"n={len(errors_m):,}",
        f"mean={mean*1000:.2f} mm",
        f"med={med*1000:.2f} mm",
        f"RMSE={rmse*1000:.2f} mm",
        f"95%={p95*1000:.2f} mm"
    ]
    txt = "\n".join(lines)
    ax.text(0.98, 0.02, txt, ha='right', va='bottom',
            transform=ax.transAxes,
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.9),
            fontsize=10)
    if title:
        ax.set_title(title, fontsize=14, fontweight='bold')

def scatter_two_sets(ax, A, B, colorA, colorB, alpha=0.5, s=8, sample_rate=1.0):
    n = len(A)
    if sample_rate < 1.0:
        rng = np.random.default_rng(RANDOM_STATE)
        keep = rng.random(n) < sample_rate
        A = A[keep]
        B = B[keep]
    ax.scatter(A[:,0], A[:,1], c=colorA, s=s, alpha=alpha, edgecolors='none', label='Tracker')
    ax.scatter(B[:,0], B[:,1], c=colorB, s=s, alpha=alpha, edgecolors='none', label='Laser')
    ax.axis('equal')
    ax.set_xlabel("X [m]")
    ax.set_ylabel("Z [m]")
    ax.grid(True, alpha=0.3)
    ax.legend(loc='upper right', fontsize=10)

# ------------------------- Main visualization sequence -------------------------
def generate_figures(processed_df, raw_df, out_dir, dpi=400, sample_rate=0.5,
                     gen_heatmap=True, gen_train_test=False, save_align_results=False):
    os.makedirs(out_dir, exist_ok=True)

    # 1) Figure (a): coverage
    figA, axA = plt.subplots(1,1,figsize=(6.5,6))
    titleA = "Raw coverage" if raw_df is not None and len(raw_df)>0 else "Processed coverage"
    if raw_df is not None and len(raw_df)>0 and {PROC_WORLD_X, PROC_WORLD_Z}.issubset(raw_df.columns):
        X, Z = raw_df[PROC_WORLD_X].to_numpy(), raw_df[PROC_WORLD_Z].to_numpy()
    elif {PROC_WORLD_X, PROC_WORLD_Z}.issubset(processed_df.columns):
        X, Z = processed_df[PROC_WORLD_X].to_numpy(), processed_df[PROC_WORLD_Z].to_numpy()
    else:
        # fallback to tracker coords
        X, Z = processed_df[PROC_TRACKER_X].to_numpy(), processed_df[PROC_TRACKER_Z].to_numpy()
    n = len(X)
    if sample_rate < 1.0:
        rng = np.random.default_rng(RANDOM_STATE)
        keep = rng.random(n) < sample_rate
    else:
        keep = np.ones(n, dtype=bool)
    axA.scatter(X[keep], Z[keep], s=6, alpha=0.6, c='#2E86AB', edgecolors='none')
    axA.set_title(f"(a) Spatial coverage ({keep.sum():,} points shown)", fontsize=14, fontweight='bold')
    axA.set_xlabel("X [m]"); axA.set_ylabel("Z [m]"); axA.axis('equal')
    plt.tight_layout()
    pathA = os.path.join(out_dir, "fig_calib_a.png")
    plt.savefig(pathA, dpi=dpi, bbox_inches='tight'); plt.close(figA)

    # 2) Figure (b): filtered pairs before alignment
    tracker = processed_df[[PROC_TRACKER_X, PROC_TRACKER_Z]].to_numpy()
    laser   = processed_df[[PROC_LASER_X,   PROC_LASER_Z  ]].to_numpy()

    figB, axB = plt.subplots(1,1,figsize=(6.5,6))
    scatter_two_sets(axB, tracker, laser, colorA='#1f77b4', colorB='#d62728',
                     alpha=0.45, s=8, sample_rate=sample_rate)
    # pairwise error before alignment (laser vs tracker)
    # 为了公平，先应用已知旋转+最优仿射的前置版本会改变“未对齐”定义，这里严格用原始laser与tracker误差
    errors_pre = np.linalg.norm(tracker - laser, axis=1)
    inset_stats(axB, errors_pre, title="(b) Filtered pairs before alignment")
    plt.tight_layout()
    pathB = os.path.join(out_dir, "fig_calib_b.png")
    plt.savefig(pathB, dpi=dpi, bbox_inches='tight'); plt.close(figB)

    # 3) Alignment using Affine + Enhanced MLP
    pred_post, artifacts = affine_enhanced_mlp_align(tracker, laser)

    # 4) Figure (c): post-alignment overlay
    figC, axC = plt.subplots(1,1,figsize=(6.5,6))
    scatter_two_sets(axC, tracker, pred_post, colorA='#1f77b4', colorB='#6A994E',
                     alpha=0.5, s=8, sample_rate=sample_rate)
    errors_post = np.linalg.norm(tracker - pred_post, axis=1)
    inset_stats(axC, errors_post, title="(c) Post-alignment overlay (Affine + MLP)")
    plt.tight_layout()
    pathC = os.path.join(out_dir, "fig_calib_c.png")
    plt.savefig(pathC, dpi=dpi, bbox_inches='tight'); plt.close(figC)

    artifacts_paths = {"fig_a": pathA, "fig_b": pathB, "fig_c": pathC}

    # Optional: heatmap of processed coverage
    if gen_heatmap:
        try:
            figH, axH = plt.subplots(1,1,figsize=(6.5,5.5))
            Xh = processed_df[PROC_TRACKER_X].to_numpy()
            Zh = processed_df[PROC_TRACKER_Z].to_numpy()
            # bins based on range
            xr = float(Xh.max()-Xh.min()); zr = float(Zh.max()-Zh.min())
            xb = int(np.clip(max(10, xr*100), 10, 80))
            zb = int(np.clip(max(10, zr*100), 10, 80))
            H, xe, ze = np.histogram2d(Xh, Zh, bins=[xb, zb])
            im = axH.imshow(H.T, origin='lower',
                            extent=[xe[0], xe[-1], ze[0], ze[-1]],
                            cmap='viridis', alpha=0.95, aspect='equal')
            cbar = plt.colorbar(im, ax=axH); cbar.set_label('Point density')
            axH.set_xlabel('X [m]'); axH.set_ylabel('Z [m]')
            axH.set_title("Processed density heatmap (optional)")
            plt.tight_layout()
            pathH = os.path.join(out_dir, "fig_density_heatmap.png")
            plt.savefig(pathH, dpi=dpi, bbox_inches='tight'); plt.close(figH)
            artifacts_paths["heatmap"] = pathH
        except Exception as e:
            logging.warning(f"Heatmap skipped: {e}")

    # Optional: train/test split
    if gen_train_test:
        from numpy.random import default_rng
        rng = default_rng(RANDOM_STATE)
        n = len(processed_df)
        idx = rng.permutation(n)
        n_train = int(0.8*n)
        train = processed_df.iloc[idx[:n_train]]
        test  = processed_df.iloc[idx[n_train:]]
        figT, axes = plt.subplots(1,3, figsize=(14,5))
        for ax, df, title, color in [
            (axes[0], processed_df, "All", "#2E86AB"),
            (axes[1], train, "Train", "#C73E1D"),
            (axes[2], test,  "Test",  "#6A994E"),
        ]:
            ax.scatter(df[PROC_TRACKER_X], df[PROC_TRACKER_Z], s=7, alpha=0.55, c=color, edgecolors='none')
            ax.set_title(title); ax.set_xlabel("X [m]"); ax.set_ylabel("Z [m]"); ax.axis('equal')
        plt.suptitle("Train/Test split (optional)", y=1.02, fontsize=14, fontweight='bold')
        plt.tight_layout()
        pathT = os.path.join(out_dir, "fig_train_test_optional.png")
        plt.savefig(pathT, dpi=dpi, bbox_inches='tight'); plt.close(figT)
        artifacts_paths["train_test"] = pathT

    # Optional: save aligned results
    if save_align_results:
        out_csv = os.path.join(out_dir, "aligned_results.csv")
        out_df = processed_df.copy()
        out_df["laser_x_aligned"] = pred_post[:,0]
        out_df["laser_z_aligned"] = pred_post[:,1]
        out_df.to_csv(out_csv, index=False)
        artifacts_paths["aligned_results_csv"] = out_csv

    # Save a brief summary
    summary = os.path.join(out_dir, "summary.txt")
    with open(summary, "w", encoding="utf-8") as f:
        f.write("Calibration Visualization & Alignment Summary\n")
        f.write("="*60 + "\n")
        f.write(f"Time: {datetime.now().isoformat()}\n")
        f.write(f"n points: {len(processed_df)}\n")
        f.write(f"Pre RMSE: {np.sqrt(np.mean(errors_pre**2))*1000:.2f} mm\n")
        f.write(f"Post RMSE: {np.sqrt(np.mean(errors_post**2))*1000:.2f} mm\n")
        f.write(f"Post 95% : {np.percentile(errors_post,95)*1000:.2f} mm\n")
        for k,v in artifacts_paths.items():
            f.write(f"{k}: {os.path.basename(v)}\n")
    artifacts_paths["summary"] = summary

    return artifacts_paths

# ------------------------- Data loading -------------------------
def load_csv(path):
    if not path:
        return None
    if not os.path.exists(path):
        logging.warning(f"CSV not found: {path}")
        return None
    df = pd.read_csv(path)
    return df

def check_processed_columns(df):
    need = {PROC_TRACKER_X, PROC_TRACKER_Z, PROC_LASER_X, PROC_LASER_Z}
    missing = [c for c in need if c not in df.columns]
    if missing:
        raise ValueError(f"Processed CSV missing required columns: {missing}")

# ------------------------- CLI -------------------------
def main():
    setup_logging()
    parser = argparse.ArgumentParser(
        description="Calibration visualization with Affine + Enhanced MLP alignment"
    )
    parser.add_argument("processed_csv", help="Processed CSV with tracker_x,tracker_z,laser_x,laser_z")
    parser.add_argument("--raw-csv", default=None, help="Optional raw CSV (for coverage/overlay only)")
    parser.add_argument("-o", "--output", default="paper_figures", help="Output directory")
    parser.add_argument("--dpi", type=int, default=400, help="Output DPI (default 400)")
    parser.add_argument("--sample-rate", type=float, default=0.5, help="Plot sample rate 0~1 (default 0.5)")
    parser.add_argument("--no-heatmap", action="store_true", help="Disable heatmap generation")
    parser.add_argument("--gen-train-test", action="store_true", help="Generate optional train/test split figure")
    parser.add_argument("--save-align-results", action="store_true", help="Export aligned coordinates CSV")

    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)
    ts_dir = os.path.join(args.output, f"calibration_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
    os.makedirs(ts_dir, exist_ok=True)

    proc_df = load_csv(args.processed_csv)
    if proc_df is None:
        print(f"❌ Error: processed_csv not found or unreadable: {args.processed_csv}")
        return 1

    try:
        check_processed_columns(proc_df)
    except Exception as e:
        print(f"❌ Error: {e}")
        return 1

    raw_df = load_csv(args.raw_csv) if args.raw_csv else None

    artifacts = generate_figures(
        processed_df=proc_df,
        raw_df=raw_df,
        out_dir=ts_dir,
        dpi=args.dpi,
        sample_rate=max(0.05, min(1.0, args.sample_rate)),
        gen_heatmap=(not args.no_heatmap),
        gen_train_test=args.gen_train_test,
        save_align_results=args.save_align_results
    )

    print("\nVisualization outputs:")
    for k,v in artifacts.items():
        print(f"- {k}: {v}")
    print("Done.")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())