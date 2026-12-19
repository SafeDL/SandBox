#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Lanelet2 (OSM with local_x/local_y) base map + trajectories + metrics
- Coordinate alignment: global mirroring (trajectories) + optional map mirror + global rotation
- Strong NPC cleaning and Ego stop detection (speed + position-stability)
- Metrics: D_min(t), TTC_point_min(t), TTC_body_min(t)
- Map+path: vehicle width bands, Ego/NPC start-end markers
- New: generate "interaction snapshot" figures around key encounter times (min TTC_body and min Distance)
- Outputs:
  DATA_DIR/result/<stamp>/map_overview.png
  DATA_DIR/result/<stamp>/metrics_timeseries.png
  DATA_DIR/result/<stamp>/snapshot_TTC_body_<k>.png
  DATA_DIR/result/<stamp>/snapshot_Dmin_<k>.png
"""

import csv
import math
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from datetime import datetime

import numpy as np
import matplotlib.pyplot as plt
from lxml import etree as ET

# ========= USER CONFIG =========
DATA_DIR = "./data/20250904_165513"
LANELET_OSM = "./data/20250904_165513/lanelet2_map.osm"

# Global mirroring for TRAJECTORIES (ego + NPC)
MIRROR_X = False
MIRROR_Y = True

# Map mirroring
MAP_APPLY_MIRROR = False

# Map-specific transform (applied after optional map mirroring)
MAP_YAW_DEG = 0.0
MAP_TX = 0.0
MAP_TY = 0.0
MAP_QUICK_ROTATE_DEG = 0.0

# Global extra rotation
GLOBAL_ROT_DEG = 90.0  # CCW

# Draw all lanelet borders or only outer ones
DEBUG_DRAW_ALL_EDGES = False

# Lane boundary neighbor detection
NEIGHBOR_DIST = 1.5   # meters
EDGE_SAMPLE_N = 24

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
POS_STOP_WINDOW = 1.2          # s
POS_STOP_DISP_THRESH = 0.25    # m
POS_STOP_MIN_DUR = 1.0         # s

# NPC cleaning thresholds
NPC_MIN_SEG_LEN = 6
NPC_MAX_SPEED = 60.0
NPC_JUMP_DIST = 8.0
NPC_ENDPOINT_TRIM = 2
NPC_MIN_KEEP_DIST = 1.5
NPC_MEDFILT_WIN = 5

# Lanelet drawing styles
LANE_FACE = "#efefef"
LANE_EDGE = "#000000"
LANE_EDGE_WIDTH = 1.1

# Vehicle size (approx) in meters for CARLA blueprints (L, W)
VEH_SIZE: Dict[str, Tuple[float, float]] = {
    "vehicle.carlamotors.european_hgv":  (12.0, 2.55),
    "vehicle.mini.cooper_s":             (3.85, 1.73),
    "vehicle.nissan.patrol_2021":        (5.17, 1.99),
    "vehicle.tesla.cybertruck":          (5.88, 2.03),
    "vehicle.dodge.charger_police":      (5.08, 1.90),  # ego
}

# Optional default mapping from NPC ID to blueprint if no meta file is provided
DEFAULT_ID_TO_TYPE: Dict[int, str] = {
    60: "vehicle.carlamotors.european_hgv",
    61: "vehicle.mini.cooper_s",
    62: "vehicle.nissan.patrol_2021",
    63: "vehicle.tesla.cybertruck",
    64: "vehicle.mini.cooper_s",
}

# Width band render
DRAW_WIDTH_BAND = True
BAND_ALPHA = 0.25
BAND_COLOR_EGO = "#1f77b4"

# TTC robustness options
VREL_EPS = 0.3          # m/s: below this, treat relative speed as ~0 -> TTC = inf
APPROACH_RATE_MIN = 0.0 # m/s: minimal approaching rate - (r·v_rel)/||r|| to accept TTC; 0 disables.
DRAW_TTC_SMOOTH_MED = 3 # median smoothing window for plotted TTC (display only). 0/1 disables.

# Snapshot generation settings
SNAP_DT = 0.5          # seconds between frames in a snapshot
SNAP_HALF_SPAN = 2.0   # half time window (± seconds) around event center
SNAP_FRAMES_MAX = 7    # max frames per snapshot (odd preferred)
SNAP_ZOOM_MARGIN = 15.0  # meters around ego for axis limits
GENERATE_SNAPSHOTS = True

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
    if MAP_APPLY_MIRROR:
        pts = apply_global_mirror(xy)
    else:
        pts = xy.copy()
    if abs(GLOBAL_ROT_DEG) > 1e-9:
        pts = rigid_transform_xy(pts, GLOBAL_ROT_DEG, 0.0, 0.0)
    pts = rigid_transform_xy(pts, MAP_YAW_DEG, MAP_TX, MAP_TY)
    if abs(MAP_QUICK_ROTATE_DEG) > 1e-9:
        pts = rigid_transform_xy(pts, MAP_QUICK_ROTATE_DEG, 0.0, 0.0)
    return pts

def transform_traj_xy(xy: np.ndarray) -> np.ndarray:
    pts = apply_global_mirror(xy)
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

        if NPC_ENDPOINT_TRIM > 0 and (e - s) > 2*NPC_ENDPOINT_TRIM:
            t_seg = t_seg[NPC_ENDPOINT_TRIM: -NPC_ENDPOINT_TRIM]
            xy_seg = xy_seg[NPC_ENDPOINT_TRIM: -NPC_ENDPOINT_TRIM]
            v_seg = v_seg[NPC_ENDPOINT_TRIM: -NPC_ENDPOINT_TRIM]

        if t_seg.size < NPC_MIN_SEG_LEN:
            continue

        sp = np.hypot(v_seg[:,0], v_seg[:,1])
        m = sp <= NPC_MAX_SPEED
        t_seg = t_seg[m]; xy_seg = xy_seg[m]; v_seg = v_seg[m]
        if t_seg.size < NPC_MIN_SEG_LEN:
            continue

        xy_seg[:,0] = medfilt1(xy_seg[:,0], NPC_MEDFILT_WIN)
        xy_seg[:,1] = medfilt1(xy_seg[:,1], NPC_MEDFILT_WIN)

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
def ttc_point(r: np.ndarray, vrel: np.ndarray) -> float:
    v2 = float(vrel[0]**2 + vrel[1]**2)
    vmag = math.sqrt(v2)
    if vmag < VREL_EPS:
        return float("inf")
    dot = float(r[0]*vrel[0] + r[1]*vrel[1])
    if dot >= 0:
        return float("inf")
    if APPROACH_RATE_MIN > 0.0:
        rnorm = math.hypot(r[0], r[1])
        if rnorm > 1e-6 and (-dot / rnorm) < APPROACH_RATE_MIN:
            return float("inf")
    t = -dot / v2
    if t < 0:
        return float("inf")
    return t

def ttc_body_first_contact(r: np.ndarray, vrel: np.ndarray, r_safe: float) -> float:
    v2 = float(vrel[0]**2 + vrel[1]**2)
    vmag = math.sqrt(v2)
    if vmag < VREL_EPS:
        return float("inf")
    a = v2
    b = 2.0 * float(r[0]*vrel[0] + r[1]*vrel[1])
    c = float(r[0]**2 + r[1]**2) - r_safe**2
    if APPROACH_RATE_MIN > 0.0:
        rnorm = math.sqrt(r[0]**2 + r[1]**2)
        if rnorm > 1e-6:
            rate = -b/(2.0*rnorm)
            if rate < APPROACH_RATE_MIN:
                return float("inf")
    disc = b*b - 4.0*a*c
    if disc < 0.0:
        return float("inf")
    t = (-b - math.sqrt(max(0.0, disc))) / (2.0*a)
    if t < 0.0:
        return float("inf")
    return t

def vehicle_half_width(blueprint: Optional[str]) -> float:
    if blueprint and blueprint in VEH_SIZE:
        return VEH_SIZE[blueprint][1] / 2.0
    return 1.8 / 2.0

def compute_metrics(t_ref, ego_xy, ego_vxy, npc_list, meta_map: Dict[int,str]):
    N = t_ref.size
    D = np.full(N, np.nan)
    Dk = np.full(N, -1, dtype=int)
    T_point = np.full(N, np.inf)
    Tk_point = np.full(N, -1, dtype=int)
    T_body = np.full(N, np.inf)
    Tk_body = np.full(N, -1, dtype=int)
    ego_bp = "vehicle.dodge.charger_police"
    rE = vehicle_half_width(ego_bp)

    for i in range(N):
        pe = ego_xy[i]; ve = ego_vxy[i]
        if not np.isfinite(pe).all():
            continue
        bd = float("inf"); bk = -1
        bt_p = float("inf"); bt_p_k = -1
        bt_b = float("inf"); bt_b_k = -1
        for k, npc in enumerate(npc_list):
            j = npc["match_idx"][i]
            if j < 0:
                continue
            pn = npc["xy"][j]; vn = npc["vxy"][j]
            if not (np.isfinite(pn).all() and np.isfinite(vn).all()):
                continue
            r = pn - pe
            d = float(math.hypot(r[0], r[1]))
            if d < bd:
                bd = d; bk = k
            vrel = vn - ve
            tp = ttc_point(r, vrel)
            if tp < bt_p:
                bt_p = tp; bt_p_k = k
            npc_bp = npc.get("type", None)
            if npc_bp is None:
                try:
                    vid = int(Path(npc["file"]).stem.split("_")[1])
                    npc_bp = meta_map.get(vid, DEFAULT_ID_TO_TYPE.get(vid, None))
                except Exception:
                    npc_bp = None
            rN = vehicle_half_width(npc_bp)
            t_b = ttc_body_first_contact(r, vrel, r_safe=(rE + rN))
            if t_b < bt_b:
                bt_b = t_b; bt_b_k = k
        if bd < float("inf"):
            D[i] = bd; Dk[i] = bk
        T_point[i] = bt_p; Tk_point[i] = bt_p_k
        T_body[i] = bt_b;  Tk_body[i]  = bt_b_k

    return {
        "D_min": D, "D_argmin": Dk,
        "TTC_point_min": T_point, "TTC_point_argmin": Tk_point,
        "TTC_body_min": T_body, "TTC_body_argmin": Tk_body,
    }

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

# ========== width-band geometry ==========
def _norm2(v):
    return math.hypot(v[0], v[1])

def polyline_offset_band(xy: np.ndarray, half_width: float) -> np.ndarray:
    if xy.shape[0] < 2 or half_width <= 0:
        return np.empty((0,2))
    N = xy.shape[0]
    t = np.zeros_like(xy)
    t[0] = xy[1] - xy[0]
    t[-1] = xy[-1] - xy[-2]
    for i in range(1, N-1):
        t[i] = xy[i+1] - xy[i-1]
    n = np.zeros_like(xy, dtype=float)
    for i in range(N):
        v = t[i]
        if _norm2(v) < 1e-8:
            n[i] = np.array([0.0, 0.0])
        else:
            u = v / _norm2(v)
            n[i] = np.array([-u[1], u[0]])
    left = xy + half_width * n
    right = xy - half_width * n
    poly = np.vstack([left, right[::-1]])
    keep = [0]
    for i in range(1, poly.shape[0]):
        if np.linalg.norm(poly[i] - poly[keep[-1]]) > 1e-3:
            keep.append(i)
    return poly[keep]

# ========== lanelet drawing ==========
def draw_lanelet_map(ax, nodes_xy, lanelets, face=LANE_FACE, edge=LANE_EDGE):
    def seq_to_xy(seq_nodes: List[int]) -> np.ndarray:
        xs, ys = way_nodes_to_xy(seq_nodes, nodes_xy)
        XY = np.stack([xs, ys], axis=1)
        return transform_map_xy(XY)

    lanes_polys: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    border_samples: List[Tuple[np.ndarray, dict]] = []

    for lw_nodes, rw_nodes in lanelets:
        L = seq_to_xy(lw_nodes)
        R = seq_to_xy(rw_nodes)
        if L.shape[0] < 2 or R.shape[0] < 2:
            continue
        if np.linalg.norm(L[0] - R[0]) > np.linalg.norm(L[0] - R[-1]):
            R = R[::-1]

        poly = np.vstack([L, R[::-1]])
        keep = [0]
        for i in range(1, poly.shape[0]):
            if np.linalg.norm(poly[i] - poly[keep[-1]]) > 1e-3:
                keep.append(i)
        poly = poly[keep]

        ax.fill(poly[:, 0], poly[:, 1], facecolor=face, edgecolor="none", alpha=0.95, zorder=1)
        lanes_polys.append((L, R, poly))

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

    def nearest_dist_to_other(curve_samples: np.ndarray, self_idx: int) -> float:
        min_d = float("inf")
        for k, (smp, _) in enumerate(border_samples):
            if k == self_idx:
                continue
            a = curve_samples[:, None, :]
            b = smp[None, :, :]
            d = np.min(np.linalg.norm(a - b, axis=2))
            if d < min_d:
                min_d = d
        return min_d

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
                      D_min, D_argmin, stop_ranges,
                      npc_type_map: Dict[int, str]):
    fig, ax = plt.subplots(figsize=(11, 9))
    draw_lanelet_map(ax, nodes_xy, lanelets, face=LANE_FACE, edge=LANE_EDGE)

    ex = moving_average(ego_xy[:, 0], SMOOTH_WIN)
    ey = moving_average(ego_xy[:, 1], SMOOTH_WIN)

    if DRAW_WIDTH_BAND:
        ego_width = VEH_SIZE.get("vehicle.dodge.charger_police", (0.0, 1.90))[1]
        band = polyline_offset_band(np.column_stack([ex, ey]), half_width=ego_width/2.0)
        if band.size > 0:
            ax.fill(band[:,0], band[:,1], color=BAND_COLOR_EGO, alpha=BAND_ALPHA, zorder=2.2, linewidth=0)

    plot_polyline_with_breaks(ax, ex, ey, JUMP_THRESH, color="#1f77b4", linewidth=2.2, alpha=0.95, zorder=3.0, label="Ego")

    for s, e in stop_ranges:
        ax.plot(ex[s:e + 1], ey[s:e + 1], color="#d62728", linewidth=3.2, alpha=0.95, zorder=4, label="_Ego stop")

    # Ego start/end
    if ex.size > 0:
        ax.scatter([ex[0]], [ey[0]], color="#1f77b4", s=36, marker="o", zorder=5, label="Ego start")
        ax.scatter([ex[-1]], [ey[-1]], facecolors="none", edgecolors="#1f77b4", s=72, marker="o", zorder=5, label="Ego end")
    if stop_ranges and SHOW_LEGEND:
        ax.plot([], [], color="#d62728", linewidth=3.2, label="Ego stop")

    # NPCs
    cmaps = [plt.cm.Set2, plt.cm.Set3]
    for i, npc in enumerate(npc_list):
        xy = npc["xy"]
        xs = moving_average(xy[:, 0], SMOOTH_WIN)
        ys = moving_average(xy[:, 1], SMOOTH_WIN)
        color = cmaps[(i // 8) % 2]((i % 8) / 7.0)

        # determine npc blueprint width for band
        vid = None
        try:
            vid = int(Path(npc["file"]).stem.split("_")[1])
        except Exception:
            pass

        npc_type = None
        if vid is not None and vid in npc_type_map:
            npc_type = npc_type_map[vid]
        elif "type" in npc and npc["type"]:
            npc_type = npc["type"]
        elif vid is not None and vid in DEFAULT_ID_TO_TYPE:
            npc_type = DEFAULT_ID_TO_TYPE[vid]
        else:
            types_cycle = [
                "vehicle.mini.cooper_s",
                "vehicle.nissan.patrol_2021",
                "vehicle.tesla.cybertruck",
                "vehicle.carlamotors.european_hgv",
            ]
            npc_type = types_cycle[i % len(types_cycle)]
        width = VEH_SIZE.get(npc_type, (0.0, 1.8))[1]

        if DRAW_WIDTH_BAND:
            band = polyline_offset_band(np.column_stack([xs, ys]), half_width=width/2.0)
            if band.size > 0:
                ax.fill(band[:,0], band[:,1], color=color, alpha=BAND_ALPHA*0.8, zorder=1.8, linewidth=0)

        plot_polyline_with_breaks(ax, xs, ys, JUMP_THRESH, color=color, linewidth=1.6, alpha=0.9, zorder=2.0, label=f"NPC_{i+1}")

        # NPC start/end markers
        if xs.size > 0:
            ax.scatter([xs[0]], [ys[0]], color=color, s=28, marker="^", zorder=5, label="_npc_start")
            ax.scatter([xs[-1]], [ys[-1]], facecolors="none", edgecolors=color, s=56, marker="s", zorder=5, label="_npc_end")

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

def draw_metrics(out_path, t_ref, D_min, TTC_point_min, TTC_body_min, stop_ranges=None, ttc_cap=TTC_CAP):
    fig,(ax1,ax2)=plt.subplots(2,1,figsize=(12,6),sharex=True)

    D_s = moving_average(D_min,5)
    ax1.plot(t_ref, D_s, color="#2ca02c", linewidth=1.8, label="D_min(t) (m)")
    finD=np.isfinite(D_min)
    if np.any(finD):
        i0=int(np.nanargmin(np.where(finD,D_min,np.nan)))
        tD=t_ref[i0]; dstar=D_min[i0]
        ax1.axvline(tD, color="red", linestyle="--", linewidth=1.0, alpha=0.7)
        ax1.scatter([tD],[dstar], color="red", s=34, edgecolors="white", linewidths=0.8, zorder=3)
        ax1.text(tD, dstar, f"  min={dstar:.2f} m", va="bottom", ha="left", color="red", fontsize=9)
    ax1.set_ylabel("Distance (m)")
    ax1.grid(True, linestyle="--", alpha=0.35)
    if SHOW_LEGEND: ax1.legend(loc="best")

    if stop_ranges:
        ymin, ymax = ax1.get_ylim()
        for s,e in stop_ranges:
            ax1.axvspan(t_ref[s], t_ref[e], color="#d62728", alpha=0.08)
        ax1.set_ylim(ymin, ymax)

    def prep_ttc(T):
        Tp = np.copy(T)
        Tp = np.where(np.isfinite(Tp), np.minimum(Tp, ttc_cap), np.nan)
        if DRAW_TTC_SMOOTH_MED and DRAW_TTC_SMOOTH_MED >= 3:
            Tp = medfilt1(np.nan_to_num(Tp, nan=np.nan), DRAW_TTC_SMOOTH_MED)
        return Tp

    T_body_plot = prep_ttc(TTC_body_min)
    T_point_plot = prep_ttc(TTC_point_min)

    ax2.plot(t_ref, T_body_plot, color="#1f77b4", linewidth=1.8, label="TTC_body_min(t) (s)")
    ax2.plot(t_ref, T_point_plot, color="#ff7f0e", linewidth=1.4, alpha=0.85, label="TTC_point_min(t) (s)")
    ax2.axhline(ttc_cap, color="#888", linestyle=":", linewidth=1.0, alpha=0.7, label="_cap")

    finTb = np.isfinite(TTC_body_min)
    if np.any(finTb):
        jb = int(np.argmin(np.where(finTb, TTC_body_min, np.inf)))
        tTb=t_ref[jb]; tstar= float(TTC_body_min[jb])
        ax2.axvline(tTb, color="#1f77b4", linestyle="--", linewidth=1.0, alpha=0.7)
        ax2.scatter([tTb],[min(tstar, ttc_cap)], color="#1f77b4", s=34, edgecolors="white", linewidths=0.8, zorder=3)
        ax2.text(tTb, min(tstar, ttc_cap), f"  min_body={tstar:.2f}s", va="bottom", ha="left", color="#1f77b4", fontsize=9)

    finTp = np.isfinite(TTC_point_min)
    if np.any(finTp):
        jp = int(np.argmin(np.where(finTp, TTC_point_min, np.inf)))
        tTp=t_ref[jp]; tstarp=float(TTC_point_min[jp])
        ax2.axvline(tTp, color="#ff7f0e", linestyle="--", linewidth=1.0, alpha=0.7)
        ax2.scatter([tTp],[min(tstarp, ttc_cap)], color="#ff7f0e", s=34, edgecolors="white", linewidths=0.8, zorder=3)
        ax2.text(tTp, min(tstarp, ttc_cap), f"  min_point={tstarp:.2f}s", va="bottom", ha="left", color="#ff7f0e", fontsize=9)

    if stop_ranges:
        ymin, ymax = ax2.get_ylim()
        for s,e in stop_ranges:
            ax2.axvspan(t_ref[s], t_ref[e], color="#d62728", alpha=0.08)
        ax2.set_ylim(ymin, ymax)

    ax2.set_ylabel("TTC (s)")
    ax2.set_xlabel("time (s)")
    ax2.grid(True, linestyle="--", alpha=0.35)
    if SHOW_LEGEND: ax2.legend(loc="best")

    fig.text(0.01, 0.01,
        "Note: TTC curves break where TTC=∞ (targets receding or |v_rel| < %.1f m/s)." % VREL_EPS,
        fontsize=9, color="#444")

    fig.tight_layout(rect=(0,0.03,1,1))
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] Saved metrics: {out_path}")

# ---------- Snapshot utilities ----------
def interp_at_time(t_series: np.ndarray, arr: np.ndarray, t_query: float) -> Optional[np.ndarray]:
    """
    Linear interpolate arr (N,dim) at t_query. Assumes t_series is sorted and unique.
    Returns vector dim or None if t_query out of bounds.
    """
    if t_series.size < 2:
        return None
    if t_query < t_series[0] or t_query > t_series[-1]:
        return None
    j = np.searchsorted(t_series, t_query)
    if j < t_series.size and t_series[j] == t_query:
        return arr[j].copy()
    if j == 0:
        return arr[0].copy()
    if j >= t_series.size:
        return arr[-1].copy()
    t0, t1 = t_series[j-1], t_series[j]
    w = (t_query - t0) / max(1e-9, (t1 - t0))
    return (1 - w) * arr[j-1] + w * arr[j]

def heading_from_velocity(v: np.ndarray) -> float:
    if v is None or v.shape[0] != 2:
        return 0.0
    if abs(v[0]) + abs(v[1]) < 1e-6:
        return 0.0
    return math.atan2(v[1], v[0])

def draw_vehicle_marker(ax, pos: np.ndarray, heading: float, color: str, width: float, label: str = "", alpha=0.9, z=5):
    """
    Draw a simple oriented rectangle footprint centered at pos, with given width and fixed length ratio.
    For visualization we use length = 2*width (approx), arrow for heading.
    """
    w = width
    L = max(2.0 * w, 2.5)  # avoid too short
    c, s = math.cos(heading), math.sin(heading)
    # rectangle corners in local frame
    corners = np.array([
        [ L/2,  w/2],
        [ L/2, -w/2],
        [-L/2, -w/2],
        [-L/2,  w/2],
    ])
    R = np.array([[c, -s], [s, c]])
    poly = (corners @ R.T) + pos[None, :]
    ax.fill(poly[:,0], poly[:,1], color=color, alpha=alpha, zorder=z, linewidth=0)

    # heading arrow
    arrow_len = 1.2 * L
    arrow = np.array([[0,0], [arrow_len, 0]]) @ R.T + pos[None, :]
    ax.plot(arrow[:,0], arrow[:,1], color=color, linewidth=2.0, alpha=min(1.0, alpha+0.1), zorder=z+0.1)
    if label:
        ax.text(pos[0], pos[1], label, color=color, fontsize=9, ha="center", va="bottom", zorder=z+0.2)

def gather_key_events(t_ref: np.ndarray, D_min: np.ndarray, TTC_body_min: np.ndarray,
                      D_argmin: np.ndarray, TTC_body_argmin: np.ndarray,
                      d_thresh: float = 6.0, ttc_thresh: float = 3.0, min_gap: float = 2.0) -> List[Tuple[float, str, int]]:
    """
    Produce a small set of key event times:
      - global minima for D_min and TTC_body_min
      - local events where D_min<d_thresh or TTC_body_min<ttc_thresh
    Returns list of (t*, tag, npc_index) where tag in {"Dmin","TTC"} and npc_index is causing min at that t.
    """
    events: List[Tuple[float,str,int]] = []
    # global minima
    if np.any(np.isfinite(D_min)):
        iD = int(np.nanargmin(np.where(np.isfinite(D_min), D_min, np.nan)))
        events.append((t_ref[iD], "Dmin", D_argmin[iD]))
    if np.any(np.isfinite(TTC_body_min)):
        iT = int(np.argmin(np.where(np.isfinite(TTC_body_min), TTC_body_min, np.inf)))
        events.append((t_ref[iT], "TTC", TTC_body_argmin[iT]))

    # local threshold-based
    for i in range(t_ref.size):
        if np.isfinite(D_min[i]) and D_min[i] < d_thresh and D_argmin[i] >= 0:
            events.append((t_ref[i], "Dmin", D_argmin[i]))
        if np.isfinite(TTC_body_min[i]) and TTC_body_min[i] < ttc_thresh and TTC_body_argmin[i] >= 0:
            events.append((t_ref[i], "TTC", TTC_body_argmin[i]))

    # dedup by time (min_gap seconds)
    events.sort(key=lambda x: x[0])
    dedup=[]
    last_t = -1e9
    for t,tag,k in events:
        if t - last_t >= min_gap:
            dedup.append((t,tag,k))
            last_t = t
    return dedup[:6]  # keep at most a handful

def draw_interaction_snapshot(out_path, nodes_xy, lanelets,
                              ego_t: np.ndarray, ego_xy: np.ndarray, ego_vxy: np.ndarray,
                              npc: dict, center_time: float, tag: str,
                              bp_map: Dict[int,str], title_suffix: str = ""):
    """
    Draw multi-panel snapshots around center_time for ego and the selected npc.
    """
    # time grid
    half = SNAP_HALF_SPAN
    dt = SNAP_DT
    times = np.arange(center_time - half, center_time + half + 1e-6, dt)
    if times.size > SNAP_FRAMES_MAX:
        # downsample evenly to SNAP_FRAMES_MAX (keep center)
        mid = np.argmin(np.abs(times - center_time))
        keep = [mid]
        left = mid - 1
        right = mid + 1
        while len(keep) < SNAP_FRAMES_MAX and (left >= 0 or right < times.size):
            if right < times.size:
                keep.append(right)
                right += 1
            if len(keep) >= SNAP_FRAMES_MAX: break
            if left >= 0:
                keep.append(left)
                left -= 1
        keep = sorted(keep)
        times = times[keep]

    # npc blueprint and width
    npc_bp = npc.get("type", None)
    if npc_bp is None:
        try:
            vid = int(Path(npc["file"]).stem.split("_")[1])
            npc_bp = bp_map.get(vid, DEFAULT_ID_TO_TYPE.get(vid, None))
        except Exception:
            npc_bp = None
    npc_w = VEH_SIZE.get(npc_bp, (0.0, 1.8))[1]

    ego_w = VEH_SIZE.get("vehicle.dodge.charger_police", (0.0, 1.9))[1]

    # prepare figure
    cols = min(times.size, 4)
    rows = int(math.ceil(times.size / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.2*cols, 4.2*rows), squeeze=False)
    axes = axes.ravel()

    # map background on each subplot (light)
    for ax in axes:
        draw_lanelet_map(ax, nodes_xy, lanelets, face=LANE_FACE, edge=LANE_EDGE)

    # collect positions for zooming
    all_pts = []

    for idx, (ax, tQ) in enumerate(zip(axes, times)):
        pe = interp_at_time(ego_t, ego_xy, tQ)
        ve = interp_at_time(ego_t, ego_vxy, tQ)
        jQ = None
        # we interpolate npc own time/xy/vxy
        tn = npc["t"]; xn = npc["xy"]; vn = npc["vxy"]
        pn = interp_at_time(tn, xn, tQ)
        vnq = interp_at_time(tn, vn, tQ)

        if pe is None or pn is None:
            ax.set_axis_off()
            continue

        all_pts.append(pe); all_pts.append(pn)

        he = heading_from_velocity(ve if ve is not None else np.array([0.0,0.0]))
        hn = heading_from_velocity(vnq if vnq is not None else np.array([0.0,0.0]))

        # width bands (local short segment around tQ for better clarity):
        # build short polylines +/- 1.5s around tQ
        def short_strip(t_series, XY, half_w):
            if t_series.size < 2:
                return None
            mask = (t_series >= (tQ - 1.5)) & (t_series <= (tQ + 1.5))
            if not np.any(mask):
                # fallback to nearest few points
                j = np.searchsorted(t_series, tQ)
                lo = max(0, j-3); hi = min(t_series.size, j+3)
                seg = XY[lo:hi]
            else:
                seg = XY[mask]
            if seg.shape[0] >= 2:
                return polyline_offset_band(seg, half_w)
            return None

        ego_band = short_strip(ego_t, ego_xy, ego_w/2.0)
        if ego_band is not None:
            ax.fill(ego_band[:,0], ego_band[:,1], color=BAND_COLOR_EGO, alpha=0.2, zorder=2.1, linewidth=0)

        npc_band = short_strip(npc["t"], npc["xy"], npc_w/2.0)
        if npc_band is not None:
            ax.fill(npc_band[:,0], npc_band[:,1], color="#ff7f0e", alpha=0.18, zorder=2.0, linewidth=0)

        # draw vehicles as oriented rectangles + arrow
        draw_vehicle_marker(ax, pe, he, color="#1f77b4", width=ego_w, label="Ego", alpha=0.9, z=4.0)
        draw_vehicle_marker(ax, pn, hn, color="#ff7f0e", width=npc_w, label="NPC", alpha=0.85, z=3.8)

        # time label
        ax.set_title(f"{tag} snapshot  t={tQ:.2f}s", fontsize=10)

        ax.set_aspect("equal", "box")
        ax.grid(False)
        ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")

    # set unified zoom limits around all_pts
    if all_pts:
        pts = np.vstack(all_pts)
        xmin, ymin = np.min(pts, axis=0) - SNAP_ZOOM_MARGIN
        xmax, ymax = np.max(pts, axis=0) + SNAP_ZOOM_MARGIN
        for ax in axes:
            ax.set_xlim(xmin, xmax)
            ax.set_ylim(ymin, ymax)

    fig.suptitle(f"Interaction snapshots @ {tag}  (center={center_time:.2f}s){(' ' + title_suffix) if title_suffix else ''}", fontsize=12)
    fig.tight_layout(rect=(0,0,1,0.96))
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] Saved snapshot: {out_path.name}")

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
    print(f"[config] MIRROR_X={MIRROR_X}, MIRROR_Y={MIRROR_Y}, MAP_APPLY_MIRROR={MAP_APPLY_MIRROR}, GLOBAL_ROT_DEG={GLOBAL_ROT_DEG}")
    print(f"[band ] DRAW_WIDTH_BAND={DRAW_WIDTH_BAND}, VREL_EPS={VREL_EPS}, APPROACH_RATE_MIN={APPROACH_RATE_MIN}")

    # Optional vehicle meta (id -> blueprint)
    meta_map: Dict[int, str] = {}
    meta_path = data_dir / "vehicle_meta.csv"
    if meta_path.is_file():
        meta = read_csv_skip_meta(meta_path, expected_cols_min=2)
        for row in meta:
            try:
                vid = int(row[0]); bpt = str(row[1]).strip()
                if bpt:
                    meta_map[vid] = bpt
            except Exception:
                continue
        print(f"[meta ] Loaded vehicle_meta.csv with {len(meta_map)} entries")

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

    ego_xy = transform_traj_xy(ego_X[:, 0:2])
    ego_vxy = transform_traj_xy(ego_X[:, 2:4])
    ego_t, ego_xy, ego_vxy = clean_track(ego_t, ego_xy, ego_vxy)

    # Stop detection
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

        t, XY, VXY = clean_npc_track(t, XY, VXY)
        if t.size == 0:
            continue

        match_idx = nearest_indices(t_ref, t, NN_WINDOW)

        vid = None
        try:
            vid = int(pf.stem.split("_")[1])
        except Exception:
            pass
        npc_type = meta_map.get(vid, DEFAULT_ID_TO_TYPE.get(vid, None))

        npc_list.append({"file": pf.name, "t": t, "xy": XY, "vxy": VXY, "match_idx": match_idx, "type": npc_type})

    # Metrics
    m = compute_metrics(t_ref, ego_xy, ego_vxy, npc_list, meta_map)
    D_min = m["D_min"]
    TTC_point_min = m["TTC_point_min"]
    TTC_body_min = m["TTC_body_min"]
    D_argmin = m["D_argmin"]
    TTC_body_argmin = m["TTC_body_argmin"]

    # Draw overview map with NPC start/end markers
    draw_map_overview(out_dir / "map_overview.png", nodes_xy, lanelets, ego_t, ego_xy, ego_vxy, npc_list,
                      D_min, D_argmin, stop_ranges, npc_type_map=meta_map)

    # Draw metrics
    draw_metrics(out_dir / "metrics_timeseries.png", t_ref, D_min, TTC_point_min, TTC_body_min, stop_ranges=stop_ranges)

    # Generate snapshots around key events
    if GENERATE_SNAPSHOTS and npc_list:
        events = gather_key_events(t_ref, D_min, TTC_body_min, D_argmin, TTC_body_argmin,
                                   d_thresh=6.0, ttc_thresh=3.0, min_gap=2.0)
        if not events:
            print("[snap] No key events found for snapshots.")
        else:
            for idx, (t_star, tag, npc_k) in enumerate(events):
                if npc_k < 0 or npc_k >= len(npc_list):
                    continue
                npc = npc_list[npc_k]
                fname = f"snapshot_{tag}_{idx+1:02d}.png"
                draw_interaction_snapshot(out_dir / fname, nodes_xy, lanelets,
                                          ego_t, ego_xy, ego_vxy, npc,
                                          center_time=t_star, tag=tag,
                                          bp_map=meta_map)

if __name__ == "__main__":
    main()