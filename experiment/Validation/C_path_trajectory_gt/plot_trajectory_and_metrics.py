#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Lanelet2 (OSM with local_x/local_y) base map + trajectories
- Global mirroring and unified rotation (map + trajectories)
- Strong NPC trajectory cleaning (segment by jumps, endpoint trim, speed/length filtering, median)
- Ego stop detection: speed-based + position-stability (sliding window)
- Lanelet rendering: fill lanes, draw outer borders in black (or all borders in debug)
- Outputs: DATA_DIR/result/<YYYYmmdd_HHMMSS>/{map_overview.png, metrics_timeseries.png}
"""

import csv
import math
from pathlib import Path
from typing import Dict, List, Tuple
from datetime import datetime

import numpy as np
import matplotlib.pyplot as plt
from lxml import etree as ET

# ========= USER CONFIG =========
DATA_DIR = "./data/20250904_165513"
LANELET_OSM = "./data/20250904_165513/lanelet2_map.osm"

# Global mirroring for TRAJECTORIES (ego + NPC)
# MIRROR_X=True -> x := -x (left-right mirror)
# MIRROR_Y=True -> y := -y (top-bottom mirror)
MIRROR_X = False
MIRROR_Y = True

# Should MAP also apply the above mirroring?
# True: Map uses same MIRROR_X/MIRROR_Y as trajectories
# False: Map won't mirror; only MAP_YAW_DEG/TX/TY are applied
MAP_APPLY_MIRROR = False

# Map-specific transform (applied after optional map mirroring)
MAP_YAW_DEG = 0.0      # set to -90.0 if you still want an extra clockwise 90°
MAP_TX = 0.0
MAP_TY = 0.0
MAP_QUICK_ROTATE_DEG = 0.0

# Draw all borders (debug) vs. only outer borders (clean)
DEBUG_DRAW_ALL_EDGES = False

# Global extra rotation (deg) applied to BOTH map and trajectories after mirroring
# Positive is CCW. Set to 90.0 for a quarter-turn CCW.
GLOBAL_ROT_DEG = 90.0

# Lane boundary neighbor detection to hide internal edges (used when DEBUG_DRAW_ALL_EDGES=False)
NEIGHBOR_DIST = 1.5   # meters
EDGE_SAMPLE_N = 24    # 16~32

# Plot/compute params
SHOW_LEGEND = True
JUMP_THRESH = 10.0
SMOOTH_WIN = 3
NN_WINDOW = 0.15
TTC_CAP = 10.0

# Trajectory cleaning params (ego)
MAX_SPEED = 60.0      # m/s
MAX_ACCEL = 15.0      # m/s^2
MEDFILT_WIN = 5
REMOVE_ISOLATED = True
ISOLATED_WINDOW = 5

# Ego stop detection (speed-based)
STOP_V_THRESH = 0.3   # m/s
STOP_MIN_DUR = 2.0    # s

# Ego stop detection (position-stability method)
POS_STOP_WINDOW = 1.2          # s, sliding window
POS_STOP_DISP_THRESH = 0.25    # m, max displacement within window
POS_STOP_MIN_DUR = 1.0         # s, min duration for position-based stop

# NPC cleaning thresholds
NPC_MIN_SEG_LEN = 6            # min points per segment
NPC_MAX_SPEED = 60.0           # m/s
NPC_JUMP_DIST = 8.0            # m, segment by geometric breaks
NPC_ENDPOINT_TRIM = 2          # trim endpoints in each segment
NPC_MIN_KEEP_DIST = 1.5        # m, drop very short segments
NPC_MEDFILT_WIN = 5            # median filter window (odd)

# Lanelet drawing styles
LANE_FACE = "#efefef"
LANE_EDGE = "#000000"
LANE_EDGE_WIDTH = 1.1

# ========== utils ==========
def now_stamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")

def ensure_output_dir(base: Path) -> Path:
    d = base / "result" / now_stamp()
    d.mkdir(parents=True, exist_ok=True)
    return d

def read_csv_skip_meta(path: Path, expected_cols_min: int = 3) -> np.ndarray:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for i, row in enumerate(csv.reader(f)):
            if not row:
                continue
            if i == 0 and str(row[0]).startswith("#meta"):
                continue
            if len(row) >= expected_cols_min:
                rows.append(row)
    if not rows:
        return np.empty((0, 0), dtype=object)
    m = max(len(r) for r in rows)
    rows = [r + [""] * (m - len(r)) for r in rows]
    return np.array(rows, dtype=object)

def to_float_column(arr, col):
    out = np.empty((arr.shape[0],), dtype=float)
    for i in range(arr.shape[0]):
        try:
            out[i] = float(arr[i, col])
        except Exception:
            out[i] = float("nan")
    return out

def sort_by_time_unique(t, X):
    order = np.argsort(t)
    t = t[order]
    X = X[order, :]
    _, cnt = np.unique(t, return_counts=True)
    keep = np.cumsum(cnt) - 1
    return t[keep], X[keep, :]

def nearest_indices(ref_t, src_t, window):
    if src_t.size == 0:
        return np.full(ref_t.shape, -1, dtype=int)
    idx = np.full(ref_t.shape, -1, dtype=int)
    for i, t in enumerate(ref_t):
        pos = np.searchsorted(src_t, t)
        best = -1
        bd = float("inf")
        if pos < src_t.size:
            dt = abs(src_t[pos] - t)
            if dt <= window and dt < bd:
                bd = dt
                best = pos
        if pos > 0:
            dt = abs(src_t[pos - 1] - t)
            if dt <= window and dt < bd:
                bd = dt
                best = pos - 1
        idx[i] = best
    return idx

def moving_average(y, win):
    if win <= 1 or y.size == 0:
        return y
    if win % 2 == 0:
        win += 1
    pad = win // 2
    ypad = np.pad(y, (pad, pad), mode="edge")
    ker = np.ones(win) / win
    return np.convolve(ypad, ker, mode="valid")

def medfilt1(y: np.ndarray, win: int) -> np.ndarray:
    if win <= 1 or y.size == 0:
        return y
    if win % 2 == 0:
        win += 1
    pad = win // 2
    ypad = np.pad(y, (pad, pad), mode="edge")
    out = np.empty_like(y, dtype=float)
    for i in range(y.size):
        seg = ypad[i:i + 2 * pad + 1]
        out[i] = np.median(seg)
    return out

def plot_polyline_with_breaks(ax, xs, ys, jump_thresh, **kw):
    if xs.size == 0:
        return
    d = np.hypot(np.diff(xs), np.diff(ys))
    brk = np.where(d > jump_thresh)[0]
    s = 0
    for b in np.append(brk, d.size - 1):
        e = b + 1
        if e - s >= 2:
            ax.plot(xs[s:e + 1], ys[s:e + 1], **kw)
        s = e + 1
    if s < xs.size - 1:
        ax.plot(xs[s:], ys[s:], **kw)

# ========== transforms ==========
def apply_global_mirror(xy: np.ndarray) -> np.ndarray:
    pts = xy.copy()
    if MIRROR_X:
        pts[:, 0] *= -1.0
    if MIRROR_Y:
        pts[:, 1] *= -1.0
    return pts

def rot2d(theta: float) -> np.ndarray:
    c = math.cos(theta); s = math.sin(theta)
    return np.array([[c, -s], [s, c]], dtype=float)

def rigid_transform_xy(xy: np.ndarray, yaw_deg: float, tx: float, ty: float) -> np.ndarray:
    if abs(yaw_deg) > 1e-12:
        R = rot2d(math.radians(yaw_deg))
        xy = (xy @ R.T)
    if abs(tx) > 0 or abs(ty) > 0:
        xy = xy + np.array([tx, ty], dtype=float)
    return xy

def transform_map_xy(xy: np.ndarray) -> np.ndarray:
    # Optional map mirroring
    if MAP_APPLY_MIRROR:
        pts = apply_global_mirror(xy)
    else:
        pts = xy.copy()
    # Unified global rotation (map + trajectories)
    if abs(GLOBAL_ROT_DEG) > 1e-9:
        pts = rigid_transform_xy(pts, GLOBAL_ROT_DEG, 0.0, 0.0)
    # Map-only rigid transform (fine-tune)
    pts = rigid_transform_xy(pts, MAP_YAW_DEG, MAP_TX, MAP_TY)
    # Quick tweak
    if abs(MAP_QUICK_ROTATE_DEG) > 1e-9:
        pts = rigid_transform_xy(pts, MAP_QUICK_ROTATE_DEG, 0.0, 0.0)
    return pts

def transform_traj_xy(xy: np.ndarray) -> np.ndarray:
    # Global mirror for trajectories
    pts = apply_global_mirror(xy)
    # Unified global rotation
    if abs(GLOBAL_ROT_DEG) > 1e-9:
        pts = rigid_transform_xy(pts, GLOBAL_ROT_DEG, 0.0, 0.0)
    return pts

# ========== trajectory cleaning and stop detection ==========
def clean_track(t: np.ndarray, xy: np.ndarray, vxy: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    mask = np.isfinite(t) & np.isfinite(xy[:, 0]) & np.isfinite(xy[:, 1])
    t = t[mask]; xy = xy[mask]; vxy = vxy[mask]

    speed = np.linalg.norm(vxy, axis=1)
    mask = speed <= MAX_SPEED
    t = t[mask]; xy = xy[mask]; vxy = vxy[mask]

    if t.size >= 3:
        vx = np.gradient(xy[:, 0], t)
        vy = np.gradient(xy[:, 1], t)
        ax = np.gradient(vx, t)
        ay = np.gradient(vy, t)
        acc = np.hypot(ax, ay)
        mask = acc <= MAX_ACCEL
        t = t[mask]; xy = xy[mask]; vxy = vxy[mask]

    xy[:, 0] = medfilt1(xy[:, 0], MEDFILT_WIN)
    xy[:, 1] = medfilt1(xy[:, 1], MEDFILT_WIN)

    if REMOVE_ISOLATED and xy.shape[0] >= ISOLATED_WINDOW:
        keep = np.ones(xy.shape[0], dtype=bool)
        d1 = np.r_[0.0, np.hypot(np.diff(xy[:, 0]), np.diff(xy[:, 1]))]
        d2 = np.r_[np.hypot(np.diff(xy[:, 0]), np.diff(xy[:, 1])), 0.0]
        mask_iso = (d1 > JUMP_THRESH) & (d2 > JUMP_THRESH)
        keep[mask_iso] = False
        t = t[keep]; xy = xy[keep]; vxy = vxy[keep]
    return t, xy, vxy

def segment_by_jumps(t: np.ndarray, xy: np.ndarray, jump_thresh: float) -> List[Tuple[int,int]]:
    if t.size <= 1:
        return []
    d = np.hypot(np.diff(xy[:,0]), np.diff(xy[:,1]))
    brk = np.where(d > jump_thresh)[0]
    segs = []
    s = 0
    for b in brk:
        e = b + 1
        if e - s >= 2:
            segs.append((s, e))
        s = e
    if t.size - s >= 2:
        segs.append((s, t.size))
    return segs

def trim_endpoints(xy: np.ndarray, k: int) -> np.ndarray:
    if k <= 0 or xy.shape[0] <= 2*k+1:
        return xy
    return xy[k:-k]

def clean_npc_track(t: np.ndarray, xy: np.ndarray, vxy: np.ndarray) -> Tuple[np.ndarray,np.ndarray,np.ndarray]:
    # basic validity
    mask = np.isfinite(t) & np.isfinite(xy[:,0]) & np.isfinite(xy[:,1])
    t = t[mask]; xy = xy[mask]; vxy = vxy[mask]
    if t.size == 0:
        return t, xy, vxy

    segs = segment_by_jumps(t, xy, NPC_JUMP_DIST)
    T_list=[]; XY_list=[]; V_list=[]
    for s,e in segs:
        if e - s < NPC_MIN_SEG_LEN:
            continue
        t_seg = t[s:e]; xy_seg = xy[s:e].copy(); v_seg = vxy[s:e].copy()

        # trim endpoints
        if NPC_ENDPOINT_TRIM > 0 and (e - s) > 2*NPC_ENDPOINT_TRIM:
            t_seg = t_seg[NPC_ENDPOINT_TRIM: -NPC_ENDPOINT_TRIM]
            xy_seg = xy_seg[NPC_ENDPOINT_TRIM: -NPC_ENDPOINT_TRIM]
            v_seg = v_seg[NPC_ENDPOINT_TRIM: -NPC_ENDPOINT_TRIM]

        if t_seg.size < NPC_MIN_SEG_LEN:
            continue

        # speed filter
        sp = np.hypot(v_seg[:,0], v_seg[:,1])
        m = sp <= NPC_MAX_SPEED
        t_seg = t_seg[m]; xy_seg = xy_seg[m]; v_seg = v_seg[m]
        if t_seg.size < NPC_MIN_SEG_LEN:
            continue

        # median filter on position
        xy_seg[:,0] = medfilt1(xy_seg[:,0], NPC_MEDFILT_WIN)
        xy_seg[:,1] = medfilt1(xy_seg[:,1], NPC_MEDFILT_WIN)

        # drop very short path segments
        length = np.sum(np.hypot(np.diff(xy_seg[:,0]), np.diff(xy_seg[:,1])))
        if length < NPC_MIN_KEEP_DIST:
            continue

        T_list.append(t_seg); XY_list.append(xy_seg); V_list.append(v_seg)

    if not T_list:
        return np.empty((0,)), np.empty((0,2)), np.empty((0,2))
    t_out = np.concatenate(T_list)
    xy_out = np.vstack(XY_list)
    v_out = np.vstack(V_list)
    t_out, X_out = sort_by_time_unique(t_out, np.hstack([xy_out, v_out]))
    return t_out, X_out[:,0:2], X_out[:,2:4]

def merge_ranges(ranges: List[Tuple[int,int]]) -> List[Tuple[int,int]]:
    if not ranges:
        return []
    ranges.sort(key=lambda x: x[0])
    out=[ranges[0]]
    for s,e in ranges[1:]:
        ps,pe = out[-1]
        if s <= pe + 1:
            out[-1] = (ps, max(pe,e))
        else:
            out.append((s,e))
    return out

def detect_stops_speed(t: np.ndarray, vxy: np.ndarray, v_thresh: float, min_dur: float) -> List[Tuple[int,int]]:
    if t.size == 0:
        return []
    sp = np.linalg.norm(vxy, axis=1)
    is_stop = sp <= v_thresh
    rng=[]
    i=0
    while i < t.size:
        if not is_stop[i]:
            i+=1; continue
        j=i
        while j < t.size and is_stop[j]:
            j+=1
        if t[j-1]-t[i] >= min_dur:
            rng.append((i,j-1))
        i=j
    return rng

def detect_stops_position(t: np.ndarray, xy: np.ndarray, win_sec: float, disp_thresh: float, min_dur: float) -> List[Tuple[int,int]]:
    if t.size == 0:
        return []
    is_static = np.zeros(t.size, dtype=bool)
    j = 0
    for i in range(t.size):
        while j < t.size and t[j] - t[i] <= win_sec:
            j += 1
        if j - i >= 2:
            xw = xy[i:j,0]; yw = xy[i:j,1]
            dx = np.max(xw) - np.min(xw)
            dy = np.max(yw) - np.min(yw)
            if max(dx,dy) <= disp_thresh:
                is_static[i:j] = True
    rng=[]
    i=0
    while i < t.size:
        if not is_static[i]:
            i+=1; continue
        k=i
        while k < t.size and is_static[k]:
            k+=1
        if t[k-1]-t[i] >= min_dur:
            rng.append((i,k-1))
        i=k
    return rng

def detect_stops_combined(t: np.ndarray, xy: np.ndarray, vxy: np.ndarray) -> List[Tuple[int,int]]:
    r1 = detect_stops_speed(t, vxy, STOP_V_THRESH, STOP_MIN_DUR)
    r2 = detect_stops_position(t, xy, POS_STOP_WINDOW, POS_STOP_DISP_THRESH, POS_STOP_MIN_DUR)
    return merge_ranges(r1 + r2)

# ========== metrics ==========
def compute_metrics(t_ref, ego_xy, ego_vxy, npc_list):
    N = t_ref.size
    D = np.full(N, np.nan)
    Dk = np.full(N, -1, dtype=int)
    T = np.full(N, np.inf)
    Tk = np.full(N, -1, dtype=int)
    for i in range(N):
        pe = ego_xy[i]; ve = ego_vxy[i]
        if not np.isfinite(pe).all():
            continue
        bd = float("inf"); bk = -1
        bt = float("inf"); bt_k = -1
        for k, npc in enumerate(npc_list):
            j = npc["match_idx"][i]
            if j < 0:
                continue
            pn = npc["xy"][j]; vn = npc["vxy"][j]
            if not (np.isfinite(pn).all() and np.isfinite(vn).all()):
                continue
            r = pn - pe
            d = np.hypot(r[0], r[1])
            if d < bd:
                bd = d; bk = k
            vrel = vn - ve
            v2 = vrel[0] ** 2 + vrel[1] ** 2
            dot = r[0] * vrel[0] + r[1] * vrel[1]
            if v2 < 0.01 or dot >= 0:
                t = float("inf")
            else:
                t = -dot / v2
                if t < 0:
                    t = float("inf")
            if t < bt:
                bt = t; bt_k = k
        if bd < float("inf"):
            D[i] = bd; Dk[i] = bk
        T[i] = bt; Tk[i] = bt_k
    return {"D_min": D, "D_argmin": Dk, "TTC_min": T, "TTC_argmin": Tk}

# ========== Lanelet OSM parsing (local_x/local_y) ==========
def parse_lanelet_osm_localxy(osm_path: Path):
    tree = ET.parse(str(osm_path)); root = tree.getroot()
    nodes_xy: Dict[int, Tuple[float, float]] = {}
    for n in root.findall("node"):
        nid = int(n.get("id"))
        tags = {t.get("k"): t.get("v") for t in n.findall("tag")}
        if "local_x" in tags and "local_y" in tags:
            try:
                nodes_xy[nid] = (float(tags["local_x"]), float(tags["local_y"]))
            except Exception:
                pass
        else:
            try:
                lon = float(n.get("lon")); lat = float(n.get("lat"))
                scale = 111111.0
                x = lon * scale * math.cos(math.radians(lat))
                y = lat * scale
                nodes_xy[nid] = (x, y)
            except Exception:
                continue
    ways: Dict[int, List[int]] = {}
    for w in root.findall("way"):
        wid = int(w.get("id"))
        nds = [int(nd.get("ref")) for nd in w.findall("nd")]
        ways[wid] = nds
    lanelets: List[Tuple[List[int], List[int]]] = []
    for rel in root.findall("relation"):
        tags = {t.get("k"): t.get("v") for t in rel.findall("tag")}
        if tags.get("type", "") != "lanelet":
            continue
        lw = None; rw = None
        for m in rel.findall("member"):
            if m.get("type") != "way":
                continue
            role = m.get("role", "")
            if role == "left":
                lw = int(m.get("ref"))
            elif role == "right":
                rw = int(m.get("ref"))
        if lw is not None and rw is not None and lw in ways and rw in ways:
            lanelets.append((ways[lw], ways[rw]))
    return nodes_xy, lanelets

def way_nodes_to_xy(node_ids, nodes_xy):
    xs = []; ys = []
    for nid in node_ids:
        if nid in nodes_xy:
            x, y = nodes_xy[nid]
            xs.append(float(x)); ys.append(float(y))
    return np.array(xs), np.array(ys)

# ========== lanelet drawing ==========
def draw_lanelet_map(ax, nodes_xy, lanelets, face=LANE_FACE, edge=LANE_EDGE):
    def seq_to_xy(seq_nodes: List[int]) -> np.ndarray:
        xs, ys = way_nodes_to_xy(seq_nodes, nodes_xy)
        XY = np.stack([xs, ys], axis=1)
        return transform_map_xy(XY)

    lanes_polys: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    border_samples: List[Tuple[np.ndarray, dict]] = []

    # First pass: fill polygons and collect border samples
    for lw_nodes, rw_nodes in lanelets:
        L = seq_to_xy(lw_nodes)
        R = seq_to_xy(rw_nodes)
        if L.shape[0] < 2 or R.shape[0] < 2:
            continue
        # unify directions
        if np.linalg.norm(L[0] - R[0]) > np.linalg.norm(L[0] - R[-1]):
            R = R[::-1]

        poly = np.vstack([L, R[::-1]])
        # dedup
        keep = [0]
        for i in range(1, poly.shape[0]):
            if np.linalg.norm(poly[i] - poly[keep[-1]]) > 1e-3:
                keep.append(i)
        poly = poly[keep]

        # fill
        ax.fill(poly[:, 0], poly[:, 1], facecolor=face, edgecolor="none", alpha=0.95, zorder=1)
        lanes_polys.append((L, R, poly))

        # sample edges
        def sample_edge(curve: np.ndarray) -> np.ndarray:
            if curve.shape[0] <= 2:
                return curve
            s = np.linspace(0.0, 1.0, EDGE_SAMPLE_N)
            idx_f = s * (curve.shape[0] - 1)
            idx0 = np.floor(idx_f).astype(int)
            idx1 = np.minimum(idx0 + 1, curve.shape[0] - 1)
            w = idx_f - idx0
            samp = (1 - w)[:, None] * curve[idx0] + w[:, None] * curve[idx1]
            return samp
        border_samples.append((sample_edge(L), {"side": "left"}))
        border_samples.append((sample_edge(R), {"side": "right"}))

    if not border_samples:
        return

    if DEBUG_DRAW_ALL_EDGES:
        for (L, R, _) in lanes_polys:
            ax.plot(L[:, 0], L[:, 1], color=edge, linewidth=LANE_EDGE_WIDTH, zorder=2)
            ax.plot(R[:, 0], R[:, 1], color=edge, linewidth=LANE_EDGE_WIDTH, zorder=2)
        return

    # helper: nearest distance from curve_samples to all other border points
    def nearest_dist_to_other(curve_samples: np.ndarray, self_idx: int) -> float:
        min_d = float("inf")
        for k, (smp, _) in enumerate(border_samples):
            if k == self_idx:
                continue
            a = curve_samples[:, None, :]  # (m,1,2)
            b = smp[None, :, :]            # (1,n,2)
            d = np.min(np.linalg.norm(a - b, axis=2))
            if d < min_d:
                min_d = d
        return min_d

    # Second pass: draw only outer edges (no close neighbor)
    for idx, (L, R, _) in enumerate(lanes_polys):
        Ls = border_samples[2 * idx + 0][0]
        Rs = border_samples[2 * idx + 1][0]
        dL = nearest_dist_to_other(Ls, 2 * idx + 0)
        dR = nearest_dist_to_other(Rs, 2 * idx + 1)
        if dL > NEIGHBOR_DIST:
            ax.plot(L[:, 0], L[:, 1], color=edge, linewidth=LANE_EDGE_WIDTH, zorder=2)
        if dR > NEIGHBOR_DIST:
            ax.plot(R[:, 0], R[:, 1], color=edge, linewidth=LANE_EDGE_WIDTH, zorder=2)

# ========== plotting ==========
def draw_map_overview(out_path, nodes_xy, lanelets, ego_t, ego_xy, ego_vxy, npc_list,
                      D_min, D_argmin, TTC_min, TTC_argmin, stop_ranges):
    fig, ax = plt.subplots(figsize=(11, 9))
    draw_lanelet_map(ax, nodes_xy, lanelets, face=LANE_FACE, edge=LANE_EDGE)

    ex = moving_average(ego_xy[:, 0], SMOOTH_WIN)
    ey = moving_average(ego_xy[:, 1], SMOOTH_WIN)
    plot_polyline_with_breaks(ax, ex, ey, JUMP_THRESH, color="#1f77b4", linewidth=2.0, alpha=0.9, zorder=3, label="Ego")

    # highlight stops
    for s, e in stop_ranges:
        ax.plot(ex[s:e + 1], ey[s:e + 1], color="#d62728", linewidth=3.2, alpha=0.95, zorder=4, label="_Ego stop")

    if ex.size > 0:
        ax.scatter([ex[0]], [ey[0]], color="#1f77b4", s=32, marker="o", zorder=5, label="Ego start")
        ax.scatter([ex[-1]], [ey[-1]], facecolors="none", edgecolors="#1f77b4", s=64, marker="o", zorder=5, label="Ego end")
    if stop_ranges and SHOW_LEGEND:
        ax.plot([], [], color="#d62728", linewidth=3.2, label="Ego stop")

    # NPCs
    cmaps = [plt.cm.Set2, plt.cm.Set3]
    for i, npc in enumerate(npc_list):
        xy = npc["xy"]
        xs = moving_average(xy[:, 0], SMOOTH_WIN)
        ys = moving_average(xy[:, 1], SMOOTH_WIN)
        color = cmaps[(i // 8) % 2]((i % 8) / 7.0)
        plot_polyline_with_breaks(ax, xs, ys, JUMP_THRESH, color=color, linewidth=1.4, alpha=0.85, zorder=2, label=f"NPC_{i+1}")

    ax.set_aspect("equal", "box")
    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
    ax.grid(False)

    if SHOW_LEGEND:
        base_h, base_l = ax.get_legend_handles_labels()
        seen=set(); H=[]; L=[]
        for h,l in zip(base_h, base_l):
            if l in seen: continue
            seen.add(l); H.append(h); L.append(l)
        if L: ax.legend(H, L, loc="upper right", ncol=2, frameon=True, framealpha=0.9)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] Saved map: {out_path}")

def draw_metrics(out_path, t_ref, D_min, TTC_min):
    fig,(ax1,ax2)=plt.subplots(2,1,figsize=(12,6),sharex=True)
    D_s=moving_average(D_min,5)
    ax1.plot(t_ref, D_s, color="#2ca02c", linewidth=1.8, label="D_min(t) (m)")
    finD=np.isfinite(D_min)
    if np.any(finD):
        i0=int(np.nanargmin(np.where(finD,D_min,np.nan)))
        ax1.axvline(t_ref[i0], color="red", linestyle="--", linewidth=1.0, alpha=0.7)
        ax1.scatter([t_ref[i0]],[D_min[i0]], color="red", s=34, edgecolors="white", linewidths=0.8, zorder=3)
    ax1.set_ylabel("Distance (m)"); ax1.grid(True, linestyle="--", alpha=0.35)
    if SHOW_LEGEND: ax1.legend(loc="best")

    T = np.copy(TTC_min); T[~np.isfinite(T)] = np.nan
    T_s = moving_average(np.nan_to_num(T, nan=np.nan), 5)
    T_vis = np.where(np.isfinite(T_s), np.minimum(T_s, TTC_CAP), np.nan)
    ax2.plot(t_ref, T_vis, color="#ff7f0e", linewidth=1.8, label="TTC_min(t) (s)")
    ax2.axhline(TTC_CAP, color="#888", linestyle=":", linewidth=1.0, alpha=0.7)
    finT=np.isfinite(TTC_min)
    if np.any(finT):
        j0=int(np.argmin(np.where(finT,TTC_min,np.inf)))
        ax2.axvline(t_ref[j0], color="orange", linestyle="--", linewidth=1.0, alpha=0.7)
        ax2.scatter([t_ref[j0]], [min(TTC_min[j0], TTC_CAP)], color="orange", s=34, edgecolors="white", linewidths=0.8, zorder=3)
    ax2.set_ylabel("TTC (s)"); ax2.set_xlabel("time (s)")
    ax2.grid(True, linestyle="--", alpha=0.35)
    if SHOW_LEGEND: ax2.legend(loc="best")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] Saved metrics: {out_path}")

# ========== Main ==========
def main():
    plt.rcParams.update({
        "font.size": 11, "axes.labelsize": 11, "axes.titlesize": 12, "legend.fontsize": 9,
        "lines.solid_capstyle": "round", "xtick.direction": "in", "ytick.direction": "in",
        "axes.edgecolor": "#444", "xtick.color": "#222", "ytick.color": "#222", "text.color": "#222",
    })
    data_dir = Path(DATA_DIR).resolve()
    osm_path = Path(LANELET_OSM).resolve()
    if not data_dir.is_dir(): raise FileNotFoundError(f"Data dir not found: {data_dir}")
    if not osm_path.is_file(): raise FileNotFoundError(f"OSM not found: {osm_path}")
    out_dir = ensure_output_dir(data_dir)
    print(f"[plot] Output: {out_dir}")
    print(f"[config] MIRROR_X={MIRROR_X}, MIRROR_Y={MIRROR_Y}, MAP_APPLY_MIRROR={MAP_APPLY_MIRROR}, GLOBAL_ROT_DEG={GLOBAL_ROT_DEG}, MAP_YAW_DEG={MAP_YAW_DEG}, DEBUG_DRAW_ALL_EDGES={DEBUG_DRAW_ALL_EDGES}")

    # Parse lanelet
    nodes_xy, lanelets = parse_lanelet_osm_localxy(osm_path)

    # Load ego
    ego_raw = read_csv_skip_meta(data_dir / "ego_state.csv", expected_cols_min=6)
    if ego_raw.size == 0: raise RuntimeError("ego_state.csv empty")
    ego_t = to_float_column(ego_raw, 0)
    ego_x = to_float_column(ego_raw, 1)
    ego_y = to_float_column(ego_raw, 2)
    ego_vx = to_float_column(ego_raw, 4)
    ego_vy = to_float_column(ego_raw, 5)
    ego_X = np.stack([ego_x, ego_y, ego_vx, ego_vy], axis=1)
    ego_t, ego_X = sort_by_time_unique(ego_t, ego_X)

    # Apply transforms (ego)
    ego_xy = transform_traj_xy(ego_X[:, 0:2])
    ego_vxy = transform_traj_xy(ego_X[:, 2:4])
    ego_t, ego_xy, ego_vxy = clean_track(ego_t, ego_xy, ego_vxy)

    # Enhanced stop detection: speed + position stability
    stop_ranges = detect_stops_combined(ego_t, ego_xy, ego_vxy)
    t_ref = ego_t.copy()

    # NPCs
    npc_list = []
    for pf in sorted(data_dir.glob("npc_*.csv"), key=lambda p: p.name):
        raw = read_csv_skip_meta(pf, expected_cols_min=7)
        if raw.size == 0:
            continue
        t = to_float_column(raw, 0)
        x = to_float_column(raw, 1)
        y = to_float_column(raw, 2)
        vx = to_float_column(raw, 4)
        vy = to_float_column(raw, 5)
        X = np.stack([x, y, vx, vy], axis=1)
        t, X = sort_by_time_unique(t, X)

        XY = transform_traj_xy(X[:, 0:2])
        VXY = transform_traj_xy(X[:, 2:4])

        # Strong cleaning
        t, XY, VXY = clean_npc_track(t, XY, VXY)
        if t.size == 0:
            continue

        match_idx = nearest_indices(t_ref, t, NN_WINDOW)
        npc_list.append({"file": pf.name, "t": t, "xy": XY, "vxy": VXY, "match_idx": match_idx})

    # Metrics
    m = compute_metrics(t_ref, ego_xy, ego_vxy, npc_list)
    D_min, TTC_min = m["D_min"], m["TTC_min"]
    D_argmin, TTC_argmin = m["D_argmin"], m["TTC_argmin"]

    # Draw
    draw_map_overview(out_dir / "map_overview.png", nodes_xy, lanelets, ego_t, ego_xy, ego_vxy, npc_list,
                      D_min, D_argmin, TTC_min, TTC_argmin, stop_ranges)
    draw_metrics(out_dir / "metrics_timeseries.png", t_ref, D_min, TTC_min)

if __name__ == "__main__":
    main()