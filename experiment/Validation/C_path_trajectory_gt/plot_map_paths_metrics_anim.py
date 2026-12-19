#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Dynamic visualization: trajectory grows as time advances, TTC/D_min indicators sync with a moving time cursor.

This version adds:
- Robust highlight selection: near-first with hysteresis and stickiness to avoid jumping to a far NPC
- TTC chart: red alert line at 1.5s (configurable)
- Paper Mode: journal-friendly static figure (sparse annotations) final_metrics_paper.png
- Smart label placement in Paper Mode: automatic overlap avoidance (gmin prioritized)
- Keeps improvements: TTC fallback by distance derivative, peaks/valleys annotation (engineering mode), snapshots, report

Plus customization:
- Early stop animation and metrics when NPC count decreases or becomes <5
"""

import csv
import math
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from datetime import datetime

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import animation
from lxml import etree as ET

# ===================== USER CONFIG =====================
DATA_DIR = "./data/20250904_165513"
LANELET_OSM = "./data/20250904_165513/lanelet2_map.osm"

# Global transforms
MIRROR_X = False
MIRROR_Y = True
MAP_APPLY_MIRROR = False
MAP_YAW_DEG = 0.0
MAP_TX = 0.0
MAP_TY = 0.0
MAP_QUICK_ROTATE_DEG = 0.0
GLOBAL_ROT_DEG = 90.0  # CCW, applied to map and trajectories

# Plot appearance
SHOW_LEGEND = True
JUMP_THRESH = 10.0
SMOOTH_WIN = 3
LANE_FACE = "#efefef"
LANE_EDGE = "#000000"
LANE_EDGE_WIDTH = 1.1
MAP_AXIS_MARGIN = 10.0

# Metrics and matching
TTC_CAP = 10.0
VREL_EPS = 0.15            # m/s: below which TTC = inf
APPROACH_RATE_MIN = 0.0    # m/s approaching-rate gate; 0 disables
SAFE_RADIUS_SCALE = 0.9     # scale on (rE+rN) to avoid over-conservative Δ<0

# Fallback TTC by distance derivative
D_DOT_MIN = 0.5             # m/s threshold for "clearly approaching" to use fallback TTC

# Highlight policy (base)
HIGHLIGHT_NEAR_WHEN_TTC_INF = True   # when all TTC are inf, highlight nearest NPC
HIGHLIGHT_WEIGHTED_SORT = False      # enable weighted sort for highlight
HIGHLIGHT_WD = 2.0                   # weight for distance in score
HIGHLIGHT_DREF = 10.0                # distance normalization reference (m)

# Highlight stabilization and near-first policy (new)
HIGHLIGHT_NEAR_RADIUS = 20.0      # meters; prefer NPCs within this distance
HIGHLIGHT_HYST_SEC = 0.5          # seconds; hysteresis margin on score to keep current target
HIGHLIGHT_STICK_FRAMES = 8        # frames to stick when current target stays in near set

# Animation
FPS = 10
TIME_STEP = 0.1
DURATION_MAX = 0.0
SAVE_MP4 = True
SAVE_GIF = False
BITRATE = 4000
FIG_SIZE = (13, 7.0)

# Plotting
SHOW_TTC_ALERT_LINE = True
TTC_ALERT_SEC = 1.5

# ===== Paper-mode (journal-friendly) =====
PAPER_MODE = True              # 开启论文版输出
PAPER_TTC_PROM = 1.0           # s, valley 显著性（TTC）
PAPER_D_PROM = 8.0             # m, valley 显著性（D_min）
PAPER_MIN_SEP = 5.0            # s, 相邻标注的最小时间间隔
PAPER_MAX_VALLEYS = 2          # 代表性 valley 数（除全局最小值外）
PAPER_FIG_SIZE = (7.0, 4.8)    # 单幅期刊常用尺寸（inches）
PAPER_FONT = 9                 # 字号

# Debug print
DEBUG_PRINT_EVERY = 0
DEBUG_FOCUS_NPC = None

# Vehicle sizes (L, W)
VEH_SIZE = {
    "vehicle.carlamotors.european_hgv":  (12.0, 2.55),
    "vehicle.mini.cooper_s":             (3.85, 1.73),
    "vehicle.nissan.patrol_2021":        (5.17, 1.99),
    "vehicle.tesla.cybertruck":          (5.88, 2.03),
    "vehicle.dodge.charger_police":      (5.08, 1.90),  # ego
}
DEFAULT_ID_TO_TYPE: Dict[int, str] = {}

# ===================== utils =====================
def now_stamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")

def ensure_output_dir(base: Path) -> Path:
    d = base / "result" / now_stamp()
    d.mkdir(parents=True, exist_ok=True)
    return d

def read_csv_skip_meta(path: Path, expected_cols_min: int = 3) -> np.ndarray:
    rows=[]
    with open(path,"r",encoding="utf-8") as f:
        for i,row in enumerate(csv.reader(f)):
            if not row: continue
            if i==0 and str(row[0]).startswith("#meta"): continue
            if len(row) >= expected_cols_min: rows.append(row)
    if not rows: return np.empty((0,0), dtype=object)
    m = max(len(r) for r in rows)
    rows=[r+[""]*(m-len(r)) for r in rows]
    return np.array(rows, dtype=object)

def to_float_column(arr, col):
    out=np.empty((arr.shape[0],), dtype=float)
    for i in range(arr.shape[0]):
        try: out[i]=float(arr[i,col])
        except: out[i]=float("nan")
    return out

def sort_by_time_unique(t, X):
    order=np.argsort(t)
    t=t[order]; X=X[order,:]
    _,cnt=np.unique(t, return_counts=True)
    keep=np.cumsum(cnt)-1
    return t[keep], X[keep,:]

def moving_average(y, win):
    if win<=1 or y.size==0: return y
    if win%2==0: win+=1
    pad=win//2
    ypad=np.pad(y,(pad,pad),mode="edge")
    ker=np.ones(win)/win
    return np.convolve(ypad,ker,mode="valid")

def medfilt1(y, win):
    if win<=1 or y.size==0: return y
    if win%2==0: win+=1
    pad=win//2
    ypad=np.pad(y,(pad,pad),mode="edge")
    out=np.empty_like(y,dtype=float)
    for i in range(y.size):
        seg=ypad[i:i+2*pad+1]
        out[i]=np.median(seg)
    return out

# ===================== transforms =====================
def apply_global_mirror(xy):
    pts=xy.copy()
    if MIRROR_X: pts[:,0]*=-1.0
    if MIRROR_Y: pts[:,1]*=-1.0
    return pts

def rot2d(theta):
    c=math.cos(theta); s=math.sin(theta)
    return np.array([[c,-s],[s,c]],dtype=float)

def rigid_transform_xy(xy, yaw_deg, tx, ty):
    if abs(yaw_deg)>1e-12:
        R=rot2d(math.radians(yaw_deg)); xy=(xy @ R.T)
    if abs(tx)>0 or abs(ty)>0:
        xy = xy + np.array([tx,ty], dtype=float)
    return xy

def transform_map_xy(xy):
    pts = apply_global_mirror(xy) if MAP_APPLY_MIRROR else xy.copy()
    if abs(GLOBAL_ROT_DEG)>1e-9: pts=rigid_transform_xy(pts, GLOBAL_ROT_DEG, 0,0)
    pts=rigid_transform_xy(pts, MAP_YAW_DEG, MAP_TX, MAP_TY)
    if abs(MAP_QUICK_ROTATE_DEG)>1e-9: pts=rigid_transform_xy(pts, MAP_QUICK_ROTATE_DEG, 0,0)
    return pts

def transform_traj_xy(xy):
    pts=apply_global_mirror(xy)
    if abs(GLOBAL_ROT_DEG)>1e-9: pts=rigid_transform_xy(pts, GLOBAL_ROT_DEG, 0,0)
    return pts

def transform_traj_vxy(vxy):
    v=vxy.copy()
    if MIRROR_X: v[:,0]*=-1.0
    if MIRROR_Y: v[:,1]*=-1.0
    if abs(GLOBAL_ROT_DEG)>1e-9:
        R=rot2d(math.radians(GLOBAL_ROT_DEG)); v=(v @ R.T)
    return v

# ===================== lanelet =====================
def parse_lanelet_osm_localxy(osm_path: Path):
    tree = ET.parse(str(osm_path)); root = tree.getroot()
    nodes_xy={}
    for n in root.findall("node"):
        nid=int(n.get("id"))
        tags={t.get("k"):t.get("v") for t in n.findall("tag")}
        if "local_x" in tags and "local_y" in tags:
            try: nodes_xy[nid]=(float(tags["local_x"]), float(tags["local_y"]))
            except: pass
        else:
            try:
                lon=float(n.get("lon")); lat=float(n.get("lat"))
                scale=111111.0
                x=lon*scale*math.cos(math.radians(lat)); y=lat*scale
                nodes_xy[nid]=(x,y)
            except: continue
    ways={}
    for w in root.findall("way"):
        wid=int(w.get("id"))
        nds=[int(nd.get("ref")) for nd in w.findall("nd")]
        ways[wid]=nds
    lanelets=[]
    for rel in root.findall("relation"):
        tags={t.get("k"):t.get("v") for t in rel.findall("tag")}
        if tags.get("type","")!="lanelet": continue
        lw=rw=None
        for m in rel.findall("member"):
            if m.get("type")!="way": continue
            role=m.get("role","")
            if role=="left": lw=int(m.get("ref"))
            elif role=="right": rw=int(m.get("ref"))
        if lw and rw and lw in ways and rw in ways:
            lanelets.append((ways[lw], ways[rw]))
    return nodes_xy, lanelets

def way_nodes_to_xy(node_ids, nodes_xy):
    xs=[]; ys=[]
    for nid in node_ids:
        if nid in nodes_xy:
            x,y=nodes_xy[nid]; xs.append(float(x)); ys.append(float(y))
    return np.array(xs), np.array(ys)

# ===================== data cleaning (extended) =====================
MAX_SPEED=60.0        # m/s
MAX_ACCEL=15.0        # m/s^2
MEDFILT_WIN=5
REMOVE_ISOLATED=True
ISOLATED_WINDOW=5

NPC_MIN_SEG_LEN=6
NPC_MAX_SPEED=60.0
NPC_JUMP_DIST=8.0
NPC_ENDPOINT_TRIM=2
NPC_MIN_KEEP_DIST=1.5
NPC_MEDFILT_WIN=5

# Additional spike cleaning thresholds (post-cleaning)
SPIKE_MAX_STEP=6.0
SPIKE_MAX_BURST=10.0
SPIKE_MAX_ACCEL=12.0
SPIKE_DIR_CHANGE_DEG=120
SPIKE_MAD_K=4.0
SPIKE_ITER=2

def clean_track(t, xy, vxy):
    mask = np.isfinite(t) & np.isfinite(xy[:,0]) & np.isfinite(xy[:,1]) & np.isfinite(vxy[:,0]) & np.isfinite(vxy[:,1])
    t=t[mask]; xy=xy[mask]; vxy=vxy[mask]
    sp=np.linalg.norm(vxy,axis=1); mask=(sp<=MAX_SPEED)
    t=t[mask]; xy=xy[mask]; vxy=vxy[mask]
    if t.size>=3:
        vx=np.gradient(xy[:,0],t); vy=np.gradient(xy[:,1],t)
        ax=np.gradient(vx,t); ay=np.gradient(vy,t)
        acc=np.hypot(ax,ay)
        mask=(acc<=MAX_ACCEL)
        t=t[mask]; xy=xy[mask]; vxy=vxy[mask]
    xy[:,0]=medfilt1(xy[:,0],MEDFILT_WIN); xy[:,1]=medfilt1(xy[:,1],MEDFILT_WIN)
    if REMOVE_ISOLATED and xy.shape[0]>=ISOLATED_WINDOW:
        keep=np.ones(xy.shape[0],dtype=bool)
        d1=np.r_[0.0, np.hypot(np.diff(xy[:,0]), np.diff(xy[:,1]))]
        d2=np.r_[np.hypot(np.diff(xy[:,0]), np.diff(xy[:,1])), 0.0]
        mask_iso=(d1>JUMP_THRESH) & (d2>JUMP_THRESH)
        keep[mask_iso]=False
        t=t[keep]; xy=xy[keep]; vxy=vxy[keep]
    return t, xy, vxy

def segment_by_jumps(t, xy, jump_thresh):
    if t.size<=1: return []
    d=np.hypot(np.diff(xy[:,0]), np.diff(xy[:,1]))
    brk=np.where(d>jump_thresh)[0]
    segs=[]; s=0
    for b in brk:
        e=b+1
        if e-s>=2: segs.append((s,e))
        s=e
    if t.size - s >= 2: segs.append((s,t.size))
    return segs

def clean_npc_track(t, xy, vxy):
    mask = np.isfinite(t) & np.isfinite(xy[:,0]) & np.isfinite(xy[:,1]) & np.isfinite(vxy[:,0]) & np.isfinite(vxy[:,1])
    t=t[mask]; xy=xy[mask]; vxy=vxy[mask]
    if t.size==0: return t,xy,vxy
    segs=segment_by_jumps(t, xy, NPC_JUMP_DIST)
    T_list=[]; XY_list=[]; V_list=[]
    for s,e in segs:
        if e-s < NPC_MIN_SEG_LEN: continue
        t_seg=t[s:e]; xy_seg=xy[s:e].copy(); v_seg=vxy[s:e].copy()
        if NPC_ENDPOINT_TRIM>0 and (e-s)>2*NPC_ENDPOINT_TRIM:
            t_seg=t_seg[NPC_ENDPOINT_TRIM:-NPC_ENDPOINT_TRIM]
            xy_seg=xy_seg[NPC_ENDPOINT_TRIM:-NPC_ENDPOINT_TRIM]
            v_seg=v_seg[NPC_ENDPOINT_TRIM:-NPC_ENDPOINT_TRIM]
        if t_seg.size < NPC_MIN_SEG_LEN: continue
        sp=np.hypot(v_seg[:,0], v_seg[:,1]); m=(sp<=NPC_MAX_SPEED)
        t_seg=t_seg[m]; xy_seg=xy_seg[m]; v_seg=v_seg[m]
        if t_seg.size < NPC_MIN_SEG_LEN: continue
        xy_seg[:,0]=medfilt1(xy_seg[:,0],NPC_MEDFILT_WIN); xy_seg[:,1]=medfilt1(xy_seg[:,1],NPC_MEDFILT_WIN)
        length=np.sum(np.hypot(np.diff(xy_seg[:,0]), np.diff(xy_seg[:,1])))
        if length < NPC_MIN_KEEP_DIST: continue
        T_list.append(t_seg); XY_list.append(xy_seg); V_list.append(v_seg)
    if not T_list: return np.empty((0,)), np.empty((0,2)), np.empty((0,2))
    t_out=np.concatenate(T_list); xy_out=np.vstack(XY_list); v_out=np.vstack(V_list)
    t_out, X_out = sort_by_time_unique(t_out, np.hstack([xy_out, v_out]))
    return t_out, X_out[:,0:2], X_out[:,2:4]

def denoise_track_spikes(t, xy, vxy):
    if t.size < 4:
        return t, xy, vxy
    keep = np.ones(t.size, dtype=bool)
    for it in range(SPIKE_ITER):
        if keep.sum() < 4: break
        ti = t[keep]; Xi = xy[keep]; Vi = vxy[keep]
        step = np.r_[0.0, np.hypot(np.diff(Xi[:,0]), np.diff(Xi[:,1]))]
        dir_change = np.zeros_like(step)
        vdir = np.diff(Xi, axis=0)
        if vdir.shape[0] >= 2:
            u = vdir / np.maximum(1e-6, np.linalg.norm(vdir, axis=1, keepdims=True))
            dots = np.einsum("ij,ij->i", u[:-1], u[1:])
            dots = np.clip(dots, -1.0, 1.0)
            ang = np.zeros(u.shape[0])
            ang[1:] = np.degrees(np.arccos(dots))
            dir_change[1:] = ang
        vx = np.gradient(Xi[:,0], ti); vy = np.gradient(Xi[:,1], ti)
        ax = np.gradient(vx, ti); ay = np.gradient(vy, ti)
        acc = np.hypot(ax, ay)
        med = np.median(step); mad = np.median(np.abs(step - med)) + 1e-6
        mad_mask = (np.abs(step - med) > SPIKE_MAD_K * mad)
        hard_mask = (step > SPIKE_MAX_STEP) | (acc > SPIKE_MAX_ACCEL) | (dir_change > SPIKE_DIR_CHANGE_DEG)
        burst_mask = (step > SPIKE_MAX_BURST)
        bad = mad_mask | hard_mask | burst_mask
        bad[0] = False
        if bad.sum() == 0:
            break
        idx_keep = np.where(keep)[0]
        keep[idx_keep[bad]] = False
    return t[keep], xy[keep], vxy[keep]

# ===================== interpolation + TTC =====================
def interp_at_time_fast(t_series, arr, t_query):
    N=t_series.size
    if N==0: return None
    if t_query < t_series[0] or t_query > t_series[-1]: return None
    j=np.searchsorted(t_series, t_query)
    if j < N and t_series[j]==t_query: return arr[j].copy()
    if j==0: return arr[0].copy()
    if j>=N: return arr[-1].copy()
    t0, t1 = t_series[j-1], t_series[j]
    w=(t_query - t0) / max(1e-9, (t1 - t0))
    return (1-w)*arr[j-1] + w*arr[j]

def ttc_point(r, vrel):
    v2=float(vrel[0]**2 + vrel[1]**2); vmag=math.sqrt(v2)
    if vmag < VREL_EPS: return float("inf")
    dot=float(r[0]*vrel[0] + r[1]*vrel[1])
    if dot >= 0: return float("inf")
    if APPROACH_RATE_MIN>0.0:
        rnorm=math.hypot(r[0], r[1])
        if rnorm>1e-6 and (-dot/rnorm) < APPROACH_RATE_MIN: return float("inf")
    t = -dot / v2
    return t if t>=0 else float("inf")

def ttc_body_first_contact(r, vrel, r_safe):
    v2=float(vrel[0]**2 + vrel[1]**2)
    if math.sqrt(v2) < VREL_EPS: return float("inf")
    a=v2
    b=2.0*float(r[0]*vrel[0] + r[1]*vrel[1])
    c=float(r[0]**2 + r[1]**2) - r_safe**2
    if APPROACH_RATE_MIN>0.0:
        rnorm=math.sqrt(r[0]**2 + r[1]**2)
        if rnorm>1e-6 and (-b/(2.0*rnorm)) < APPROACH_RATE_MIN: return float("inf")
    disc=b*b - 4.0*a*c
    if disc < 0.0: return float("inf")
    t = (-b - math.sqrt(max(0.0, disc))) / (2.0*a)
    return t if t>=0.0 else float("inf")

def vehicle_half_width(blueprint: Optional[str]) -> float:
    if blueprint and blueprint in VEH_SIZE:
        return VEH_SIZE[blueprint][1] / 2.0
    return 1.8/2.0

# ===================== peaks/valleys detection =====================
def find_peaks_valleys(y: np.ndarray,
                       times: np.ndarray,
                       min_separation: float = 1.0,
                       prominence: float = 0.0) -> Tuple[List[int], List[int]]:
    y = np.array(y, dtype=float)
    t = np.array(times, dtype=float)
    mask = np.isfinite(y)
    if mask.sum() < 3: return [], []
    idx = np.where(mask)[0]
    yv = y[mask]; tv = t[mask]
    yvs = moving_average(yv, 3) if yv.size >= 5 else yv.copy()
    dy = np.diff(yvs)
    peaks = []
    valleys = []
    for i in range(1, yvs.size-1):
        if dy[i-1] > 0 and dy[i] <= 0:
            peaks.append(i)
        if dy[i-1] < 0 and dy[i] >= 0:
            valleys.append(i)
    if not peaks and not valleys:
        return [], []
    peaks_idx = idx[np.array(peaks)] if peaks else np.array([], dtype=int)
    valleys_idx = idx[np.array(valleys)] if valleys else np.array([], dtype=int)

    def select_with_separation(candidates, prefer="low"):
        if candidates.size == 0: return []
        if prefer == "low":
            ordered = sorted([(ci, y[ci], t[ci]) for ci in candidates], key=lambda x: (x[1], x[2]))
        else:
            ordered = sorted([(ci, y[ci], t[ci]) for ci in candidates], key=lambda x: (-x[1], x[2]))
        selected=[]
        for ci, val, ti in ordered:
            if not selected:
                selected.append(ci); continue
            if all(abs(ti - t[sj]) >= min_separation for sj in selected):
                selected.append(ci)
        selected.sort(key=lambda i: t[i])
        return selected

    peaks_sel = select_with_separation(peaks_idx, prefer="high")
    valleys_sel = select_with_separation(valleys_idx, prefer="low")

    if prominence > 0:
        def filter_prom(sel, kind):
            kept=[]
            for ci in sel:
                lmax, lmin = y[ci], y[ci]
                j=ci-1
                while j>=0 and np.isfinite(y[j]):
                    lmax=max(lmax,y[j]); lmin=min(lmin,y[j]); j-=1
                rmax, rmin = y[ci], y[ci]
                j=ci+1
                while j<y.size and np.isfinite(y[j]):
                    rmax=max(rmax,y[j]); rmin=min(rmin,y[j]); j+=1
                if kind=="peak":
                    prom = y[ci] - max(lmin, rmin)
                else:
                    prom = min(lmax, rmax) - y[ci]
                if prom >= prominence: kept.append(ci)
            return kept
        peaks_sel = filter_prom(peaks_sel, "peak")
        valleys_sel = filter_prom(valleys_sel, "valley")

    return peaks_sel, valleys_sel

# ===================== high-level compute =====================
def load_all(data_dir: Path, osm_path: Path):
    nodes_xy, lanelets = parse_lanelet_osm_localxy(osm_path)

    ego_raw = read_csv_skip_meta(data_dir / "ego_state.csv", expected_cols_min=6)
    if ego_raw.size==0: raise RuntimeError("ego_state.csv empty")
    ego_t = to_float_column(ego_raw, 0)
    ego_x = to_float_column(ego_raw, 1)
    ego_y = to_float_column(ego_raw, 2)
    ego_vx = to_float_column(ego_raw, 4)
    ego_vy = to_float_column(ego_raw, 5)
    ego_X = np.stack([ego_x, ego_y], axis=1)
    ego_V = np.stack([ego_vx, ego_vy], axis=1)
    ego_t, ego_X = sort_by_time_unique(ego_t, ego_X)
    order = np.argsort(ego_t)
    ego_V = ego_V[order]
    ego_xy = transform_traj_xy(ego_X)
    ego_vxy = transform_traj_vxy(ego_V)
    ego_t, ego_xy, ego_vxy = clean_track(ego_t, ego_xy, ego_vxy)

    npc_list=[]
    for pf in sorted(data_dir.glob("npc_*.csv"), key=lambda p: p.name):
        raw = read_csv_skip_meta(pf, expected_cols_min=7)
        if raw.size==0: continue
        t = to_float_column(raw, 0)
        x = to_float_column(raw, 1)
        y = to_float_column(raw, 2)
        vx= to_float_column(raw, 4)
        vy= to_float_column(raw, 5)
        X = np.stack([x, y], axis=1)
        V = np.stack([vx, vy], axis=1)
        t, X = sort_by_time_unique(t, X)
        order = np.argsort(t)
        V = V[order]
        XY = transform_traj_xy(X)
        VXY = transform_traj_vxy(V)
        t, XY, VXY = clean_npc_track(t, XY, VXY)
        t, XY, VXY = denoise_track_spikes(t, XY, VXY)
        if t.size==0: continue
        npc_type=None
        try:
            vid=int(pf.stem.split("_")[1])
        except: pass
        npc_list.append({"file": pf.name, "t": t, "xy": XY, "vxy": VXY, "type": npc_type})
    return nodes_xy, lanelets, ego_t, ego_xy, ego_vxy, npc_list

def resample_times(ego_t: np.ndarray, npc_list: List[dict]) -> np.ndarray:
    t0 = float(ego_t[0]); t1 = float(ego_t[-1])
    npc_has_time = [n for n in npc_list if n["t"].size > 0]
    if npc_has_time:
        npc_min = min(n["t"][0] for n in npc_has_time)
        npc_max = max(n["t"][-1] for n in npc_has_time)
        t0 = max(t0, float(npc_min))
        t1 = min(t1, float(npc_max))
    if DURATION_MAX and DURATION_MAX > 0:
        t1 = min(t1, t0 + DURATION_MAX)
    if t1 <= t0:
        t0 = float(ego_t[0]); t1 = float(ego_t[-1])
    times = np.arange(t0, t1 + 1e-6, TIME_STEP)
    if times.size < 2:
        times = np.array([t0, min(t1, t0 + max(TIME_STEP, 1e-3))], dtype=float)
    return times

def compute_frame_state(tQ: float, ego_t, ego_xy, ego_vxy, npc_list):
    pe = interp_at_time_fast(ego_t, ego_xy, tQ)
    ve = interp_at_time_fast(ego_t, ego_vxy, tQ)
    if pe is None or ve is None:
        return None

    rE = vehicle_half_width("vehicle.dodge.charger_police")
    best = {"D": float("inf"), "Dk": -1, "TTC_body": float("inf"), "TTC_k": -1, "TTC_point": float("inf")}
    per_npc = []

    for k, npc in enumerate(npc_list):
        pn = interp_at_time_fast(npc["t"], npc["xy"], tQ)
        vn = interp_at_time_fast(npc["t"], npc["vxy"], tQ)
        if pn is None or vn is None:
            per_npc.append(None); continue
        r = pn - pe
        d = float(np.linalg.norm(r))
        if d < best["D"]:
            best["D"] = d; best["Dk"] = k
        vrel = vn - ve

        tp = ttc_point(r, vrel)

        npc_bp = npc.get("type", None)
        rN = vehicle_half_width(npc_bp)
        tb = ttc_body_first_contact(r, vrel, r_safe=SAFE_RADIUS_SCALE*(rE + rN))

        if not np.isfinite(tb):
            t_prev = tQ - TIME_STEP
            pn_prev = interp_at_time_fast(npc["t"], npc["xy"], t_prev)
            pe_prev = interp_at_time_fast(ego_t, ego_xy, t_prev)
            if (pn_prev is not None) and (pe_prev is not None):
                d_prev = float(np.linalg.norm(pn_prev - pe_prev))
                d_dot = (d - d_prev) / max(1e-6, TIME_STEP)
                if d_dot < -D_DOT_MIN:
                    tb_alt = d / abs(d_dot)
                    tb = tb_alt

        if tb < best["TTC_body"]:
            best["TTC_body"] = tb; best["TTC_k"] = k
        if tp < best["TTC_point"]:
            best["TTC_point"] = tp
        per_npc.append({"p": pn, "v": vn, "d": d, "tp": tp, "tb": tb})
    return {"pe": pe, "ve": ve, "best": best, "per_npc": per_npc}

# ===================== plotting helpers =====================
def draw_lanelet_map(ax, nodes_xy, lanelets, face=LANE_FACE, edge=LANE_EDGE):
    def seq_to_xy(seq_nodes):
        xs,ys = way_nodes_to_xy(seq_nodes, nodes_xy)
        XY=np.stack([xs,ys],axis=1)
        return transform_map_xy(XY)
    lanes_polys=[]
    for lw_nodes, rw_nodes in lanelets:
        L=seq_to_xy(lw_nodes); R=seq_to_xy(rw_nodes)
        if L.shape[0]<2 or R.shape[0]<2: continue
        if np.linalg.norm(L[0]-R[0]) > np.linalg.norm(L[0]-R[-1]): R=R[::-1]
        poly=np.vstack([L, R[::-1]])
        keep=[0]
        for i in range(1,poly.shape[0]):
            if np.linalg.norm(poly[i]-poly[keep[-1]])>1e-3: keep.append(i)
        poly=poly[keep]
        ax.fill(poly[:,0], poly[:,1], facecolor=face, edgecolor="none", alpha=0.95, zorder=1)
        lanes_polys.append((L,R,poly))
    for (L,R,_) in lanes_polys:
        ax.plot(L[:,0], L[:,1], color=edge, linewidth=LANE_EDGE_WIDTH, zorder=2)
        ax.plot(R[:,0], R[:,1], color=edge, linewidth=LANE_EDGE_WIDTH, zorder=2)

# ===================== highlight selection (near-first + hysteresis) =====================
def compute_scores(per_npc_list, TTC_CAP, weighted, wD, d_ref):
    tb_list=[]; d_list=[]
    for item in per_npc_list:
        if item is None:
            tb_list.append(np.inf); d_list.append(np.inf)
        else:
            tb_list.append(item.get("tb", np.inf))
            d_list.append(item.get("d", np.inf))
    tb_arr=np.array(tb_list, dtype=float)
    d_arr=np.array(d_list, dtype=float)

    if weighted:
        d_norm = np.clip(d_arr / max(1e-6, d_ref), 0.0, 1.5)
        t_eff = np.minimum(tb_arr, TTC_CAP)
        inf_mask = ~np.isfinite(tb_arr)
        t_eff[inf_mask] = TTC_CAP + 0.5
        score = t_eff + wD * d_norm
    else:
        score = np.minimum(tb_arr, TTC_CAP)  # smaller is better; inf stays inf
    return score, tb_arr, d_arr

def pick_best(indices, score, tb_arr, d_arr, highlight_near_when_ttc_inf):
    if len(indices)==0: return -1, np.inf
    sc = score[indices]
    tb = tb_arr[indices]
    d  = d_arr[indices]
    finite_mask = np.isfinite(tb)
    if np.any(finite_mask):
        sc2 = np.where(finite_mask, sc, np.inf)
        j = int(np.argmin(sc2))
        return indices[j], sc2[j]
    else:
        if highlight_near_when_ttc_inf and np.any(np.isfinite(d)):
            j = int(np.nanargmin(d))
            return indices[j], sc[j]
        else:
            return -1, np.inf

def choose_highlight_with_stability(per_npc_list: List[Optional[dict]],
                                    prev_k: int,
                                    prev_score: float,
                                    TTC_CAP: float,
                                    highlight_weighted_sort: bool,
                                    highlight_near_when_ttc_inf: bool,
                                    wD: float,
                                    d_ref: float,
                                    near_radius: float,
                                    hyst_sec: float,
                                    stick_frames_left: int) -> Tuple[int, float, int]:
    score, tb_arr, d_arr = compute_scores(per_npc_list, TTC_CAP, highlight_weighted_sort, wD, d_ref)

    N = len(per_npc_list)
    idx_all = [i for i in range(N) if per_npc_list[i] is not None]
    idx_near = [i for i in idx_all if np.isfinite(d_arr[i]) and d_arr[i] <= near_radius]

    k_near, sc_near = pick_best(idx_near, score, tb_arr, d_arr, highlight_near_when_ttc_inf)
    k_all, sc_all = pick_best(idx_all, score, tb_arr, d_arr, highlight_near_when_ttc_inf)
    cand_k, cand_score = (k_near, sc_near) if k_near >= 0 else (k_all, sc_all)

    if prev_k is not None and prev_k >= 0 and prev_k < N and per_npc_list[prev_k] is not None:
        prev_is_near = np.isfinite(d_arr[prev_k]) and d_arr[prev_k] <= near_radius
        prev_sc = score[prev_k]
        if prev_is_near and stick_frames_left > 0:
            return prev_k, prev_sc, stick_frames_left - 1
        if prev_sc <= (cand_score + hyst_sec):
            return prev_k, prev_sc, max(0, stick_frames_left - 1)

    if cand_k >= 0 and np.isfinite(d_arr[cand_k]) and d_arr[cand_k] <= near_radius:
        return cand_k, cand_score, HIGHLIGHT_STICK_FRAMES
    return cand_k, cand_score, 0

# ===================== helpers for early stop =====================
def count_npc_available_at_time(npc_list: List[dict], tQ: float) -> int:
    cnt = 0
    for npc in npc_list:
        if npc["t"].size == 0: 
            continue
        if npc["t"][0] <= tQ <= npc["t"][-1]:
            # 确保位置与速度均能插值
            pn = interp_at_time_fast(npc["t"], npc["xy"], tQ)
            vn = interp_at_time_fast(npc["t"], npc["vxy"], tQ)
            if pn is not None and vn is not None:
                cnt += 1
    return cnt

# ===================== animation =====================
def animate_trajectory_ttc(out_path: Path,
                           nodes_xy, lanelets,
                           ego_t, ego_xy, ego_vxy,
                           npc_list):
    times = resample_times(ego_t, npc_list)

    ex = moving_average(ego_xy[:,0], SMOOTH_WIN)
    ey = moving_average(ego_xy[:,1], SMOOTH_WIN)
    ego_smooth = np.column_stack([ex, ey]) if ex.size>0 else np.empty((0,2))

    npc_smoothed = []
    for i, npc in enumerate(npc_list):
        xs = moving_average(npc["xy"][:,0], SMOOTH_WIN)
        ys = moving_average(npc["xy"][:,1], SMOOTH_WIN)
        npc_smoothed.append((xs, ys))

    pts = [ego_smooth] if ego_smooth.size>0 else []
    for xs, ys in npc_smoothed:
        if xs.size > 0:
            pts.append(np.column_stack([xs, ys]))
    ALL = np.vstack(pts) if pts else np.array([[0,0],[1,1]], dtype=float)
    xmin, ymin = np.min(ALL, axis=0) - MAP_AXIS_MARGIN
    xmax, ymax = np.max(ALL, axis=0) + MAP_AXIS_MARGIN

    # 1) 预计算每帧状态与可用 NPC 数，用于提前停止
    available_counts = np.zeros(times.size, dtype=int)
    frame_states = []
    for idx, tQ in enumerate(times):
        available_counts[idx] = count_npc_available_at_time(npc_list, float(tQ))
        st = compute_frame_state(float(tQ), ego_t, ego_xy, ego_vxy, npc_list)
        frame_states.append(st)

    # 初始可用 NPC 数（取首帧）
    initial_npc_count = available_counts[0] if times.size > 0 else 0

    # 找到第一处 NPC 数下降或 <5 的索引
    stop_idx = None
    for i in range(times.size):
        if available_counts[i] < initial_npc_count or available_counts[i] < 5:
            stop_idx = i
            break

    if stop_idx is None:
        # 不触发提前停止，使用全部帧
        eff_times = times
        eff_frame_states = frame_states
    else:
        # 触发提前停止，保留到触发点之前的帧（不含触发帧）
        eff_times = times[:max(1, stop_idx)]  # 至少留一帧，避免空动画
        eff_frame_states = frame_states[:max(1, stop_idx)]
        print(f"[early-stop] Animation truncated at t={times[stop_idx]:.2f}s "
              f"(available NPC {available_counts[stop_idx]} vs initial {initial_npc_count}).")

    # 2) 基于有效帧序列计算 D/T 序列
    T_series = np.full(eff_times.size, np.inf)
    D_series = np.full(eff_times.size, np.nan)
    T_point_series = np.full(eff_times.size, np.inf)

    for idx, st in enumerate(eff_frame_states):
        if st is None:
            continue
        best = st["best"]
        if np.isfinite(best["D"]):
            D_series[idx] = best["D"]
        if np.isfinite(best["TTC_body"]):
            T_series[idx] = best["TTC_body"]
        if np.isfinite(best["TTC_point"]):
            T_point_series[idx] = best["TTC_point"]

    # 若有效帧数量过少，跳过动画但仍输出静态图与报告
    if eff_times.size < 2:
        print("[early-stop] Not enough frames after truncation; skip animation rendering.")
        out_dir = out_path.parent
        # 仍绘制静态结果与报告
        if PAPER_MODE:
            save_final_metrics_plot_paper(out_dir / "final_metrics_paper.png", eff_times, T_series, D_series)
        else:
            T_finite = np.where(np.isfinite(T_series), T_series, np.nan)
            T_peaks, T_valleys = find_peaks_valleys(T_finite, eff_times, min_separation=1.0, prominence=0.0)
            D_peaks, D_valleys = find_peaks_valleys(D_series, eff_times, min_separation=1.0, prominence=0.0)
            save_final_metrics_plot(out_dir / "final_metrics.png", eff_times, T_series, D_series,
                                    T_peaks, T_valleys, D_peaks, D_valleys)
        save_valley_snapshots(out_dir,
                              nodes_xy, lanelets,
                              ego_t, ego_xy, ego_vxy,
                              npc_list,
                              eff_times, T_series, D_series, TTC_CAP,
                              min_sep_s=1.0,
                              prom_T=0.0,
                              prom_D=0.0)
        save_report(out_dir / "report.txt", eff_times, T_series, D_series,
                    [], [], [], [])
        return

    # Figure and axes（改用 eff_times）
    fig = plt.figure(figsize=FIG_SIZE)
    gs = fig.add_gridspec(2, 2, height_ratios=[2.2, 1.0], width_ratios=[1.25, 1.0], hspace=0.18, wspace=0.18)
    ax_map = fig.add_subplot(gs[:, 0])
    ax_tsD = fig.add_subplot(gs[1, 1])
    ax_tsT = fig.add_subplot(gs[0, 1])

    draw_lanelet_map(ax_map, nodes_xy, lanelets, face=LANE_FACE, edge=LANE_EDGE)
    ax_map.set_aspect("equal","box")
    ax_map.set_xlim(xmin, xmax); ax_map.set_ylim(ymin, ymax)
    ax_map.set_xlabel("x (m)"); ax_map.set_ylabel("y (m)")
    ax_map.set_title("Dynamic trajectories and TTC (Ego + NPCs)")

    handles = []
    labels = []
    if ego_smooth.size>0:
        ln_ego_full, = ax_map.plot(ego_smooth[:,0], ego_smooth[:,1], color="#1f77b4", linewidth=1.8, alpha=0.30, label="Ego (full)")
        handles.append(ln_ego_full); labels.append("Ego (full)")

    npc_lines_full=[]
    cmap = plt.cm.Set2
    for i,(xs,ys) in enumerate(npc_smoothed):
        col = cmap((i % 8)/7.0)
        ln, = ax_map.plot(xs, ys, color=col, linewidth=1.2, alpha=0.25)
        npc_lines_full.append((ln, col))
    if npc_list:
        dummy_npc_full, = ax_map.plot([], [], color=cmap(0/7), linewidth=1.2, alpha=0.25)
        handles.append(dummy_npc_full); labels.append("NPC (full)")

    ego_line_prog, = ax_map.plot([], [], color="#1f77b4", linewidth=2.5, alpha=0.95)
    handles.append(ego_line_prog); labels.append("Ego (so far)")
    npc_lines_prog=[]
    for i,(xs,ys) in enumerate(npc_smoothed):
        col = npc_lines_full[i][1]
        ln, = ax_map.plot([], [], color=col, linewidth=1.8, alpha=0.9)
        npc_lines_prog.append(ln)
    if npc_list:
        dummy_npc_prog, = ax_map.plot([], [], color=cmap(0/7), linewidth=1.8, alpha=0.9)
        handles.append(dummy_npc_prog); labels.append("NPC (so far)")

    ego_dot, = ax_map.plot([], [], marker="o", color="#1f77b4", markersize=7, zorder=6)
    npc_dots_all = []
    for i in range(len(npc_list)):
        dot_i, = ax_map.plot([], [], marker="o", color="#999999", markersize=5, alpha=0.6, zorder=5)
        npc_dots_all.append(dot_i)
    npc_dot_highlight, = ax_map.plot([], [], marker="o", color="#ff7f0e", markersize=7, zorder=7)
    connect_line, = ax_map.plot([], [], color="#ff7f0e", linewidth=1.6, alpha=0.9, zorder=6)
    handles.append(npc_dot_highlight); labels.append("NPC (highlight)")

    info_text = ax_map.text(0.02, 0.02, "", transform=ax_map.transAxes, va="bottom", ha="left", fontsize=10, color="#222",
                            bbox=dict(facecolor="white", alpha=0.85, edgecolor="#ccc"))

    T_plot = np.where(np.isfinite(T_series), np.minimum(T_series, TTC_CAP), np.nan)
    ax_tsT.plot(eff_times, T_plot, color="#1f77b4", linewidth=1.8, alpha=0.95, label="TTC_body (capped)")
    ax_tsT.axhline(TTC_CAP, color="#555", linestyle="--", linewidth=1.0, alpha=0.8)
    if SHOW_TTC_ALERT_LINE:
        ax_tsT.axhline(TTC_ALERT_SEC, color="#d62728", linestyle="-", linewidth=1.2, alpha=0.85, label=f"alert {TTC_ALERT_SEC:.1f}s")
    ax_tsT.fill_between(eff_times, TTC_CAP, np.nanmax([TTC_CAP, TTC_CAP+0.001]), color="#1f77b4", alpha=0.12, label=f"> {TTC_CAP:.0f}s region")
    ax_tsT.set_ylabel("TTC_body (s)")
    ax_tsT.set_xlim(eff_times[0], eff_times[-1])
    if np.all(np.isnan(T_plot)):
        ax_tsT.set_ylim(0, 1.0)
    else:
        ymin_T = 0.0
        ymax_T = max(TTC_CAP + 0.5, float(np.nanmax(T_plot)) + 0.5)
        ax_tsT.set_ylim(ymin_T, ymax_T)
    t_cursor_T = ax_tsT.axvline(eff_times[0], color="#d62728", linestyle="--", linewidth=1.2)
    t_point_T, = ax_tsT.plot([], [], 'o', color="#d62728", label="current")

    ax_tsD.plot(eff_times, D_series, color="#2ca02c", linewidth=1.8, alpha=0.95, label="D_min")
    ax_tsD.set_ylabel("D_min (m)")
    ax_tsD.set_xlabel("time (s)")
    ax_tsD.set_xlim(eff_times[0], eff_times[-1])
    if np.all(np.isnan(D_series)):
        ax_tsD.set_ylim(0, 1.0)
    else:
        ymin_D = 0.0
        ymax_D = max(5.0, float(np.nanmax(D_series)) + 1.0)
        ax_tsD.set_ylim(ymin_D, ymax_D)
    t_cursor_D = ax_tsD.axvline(eff_times[0], color="#d62728", linestyle="--", linewidth=1.2)
    t_point_D, = ax_tsD.plot([], [], 'o', color="#d62728")

    if SHOW_LEGEND:
        ax_map.legend(handles, labels, loc="upper right", framealpha=0.85)
        ax_tsT.legend(loc="upper right", framealpha=0.85)
        ax_tsD.legend(loc="upper right", framealpha=0.85)

    def upto(ego_t, arr, tQ):
        j = np.searchsorted(ego_t, tQ, side="right")
        j = max(1, min(j, arr.shape[0]))
        return arr[:j]

    last_pn = [None] * len(npc_list)

    prev_k = -1
    prev_score = np.inf
    stick_frames_left = 0

    def init():
        ego_line_prog.set_data([], [])
        for ln in npc_lines_prog: ln.set_data([], [])
        ego_dot.set_data([], [])
        for dot in npc_dots_all: dot.set_data([], [])
        npc_dot_highlight.set_data([], [])
        connect_line.set_data([], [])
        info_text.set_text("")
        yT = ax_tsT.get_ylim(); yD = ax_tsD.get_ylim()
        t_cursor_T.set_data([eff_times[0], eff_times[0]], [yT[0], yT[1]])
        t_cursor_D.set_data([eff_times[0], eff_times[0]], [yD[0], yD[1]])
        t_point_T.set_data([], [])
        t_point_D.set_data([], [])
        return [ego_line_prog, ego_dot, npc_dot_highlight, connect_line, info_text, t_cursor_T, t_cursor_D, t_point_T, t_point_D] + npc_lines_prog + npc_dots_all

    def update(fidx):
        nonlocal prev_k, prev_score, stick_frames_left

        tQ = float(eff_times[fidx])
        st = eff_frame_states[fidx]

        if ego_smooth.size>1:
            ex_u = upto(ego_t, ego_smooth, tQ)
            ego_line_prog.set_data(ex_u[:,0], ex_u[:,1])
        else:
            ego_line_prog.set_data([], [])

        for i, npc in enumerate(npc_list):
            xs,ys = npc_smoothed[i]
            if npc["t"].size > 0 and xs.size > 0:
                j = np.searchsorted(npc["t"], tQ, side="right")
                j = max(1, min(j, npc["t"].size))
                npc_lines_prog[i].set_data(xs[:j], ys[:j])
            else:
                npc_lines_prog[i].set_data([], [])

        for dot in npc_dots_all:
            dot.set_data([], [])
        npc_dot_highlight.set_data([], [])
        connect_line.set_data([], [])

        if st is None:
            ego_dot.set_data([], [])
            info_text.set_text(f"t={tQ:.2f}s\n(no data)")
        else:
            pe = st["pe"]
            ego_dot.set_data([pe[0]],[pe[1]])

            for k, npc in enumerate(npc_list):
                pn = st["per_npc"][k]["p"] if (k < len(st["per_npc"]) and st["per_npc"][k] is not None) else None
                if pn is None: 
                    last_pn[k] = None
                    continue
                if last_pn[k] is not None and np.linalg.norm(pn - last_pn[k]) > SPIKE_MAX_STEP:
                    pn = last_pn[k]
                npc_dots_all[k].set_data([pn[0]], [pn[1]])
                last_pn[k] = pn

            k_hl, sc, stick_frames_left = choose_highlight_with_stability(
                st["per_npc"], prev_k, prev_score,
                TTC_CAP,
                HIGHLIGHT_WEIGHTED_SORT,
                HIGHLIGHT_NEAR_WHEN_TTC_INF,
                HIGHLIGHT_WD,
                HIGHLIGHT_DREF,
                HIGHLIGHT_NEAR_RADIUS,
                HIGHLIGHT_HYST_SEC,
                stick_frames_left
            )
            prev_k, prev_score = k_hl, sc

            if k_hl >= 0 and st["per_npc"][k_hl] is not None:
                pn_h = st["per_npc"][k_hl]["p"]
                if last_pn[k_hl] is not None and np.linalg.norm(pn_h - last_pn[k_hl]) > SPIKE_MAX_STEP:
                    pn_h = last_pn[k_hl]
                npc_dot_highlight.set_data([pn_h[0]],[pn_h[1]])
                ego_to_npc = np.vstack([pe, pn_h])
                connect_line.set_data(ego_to_npc[:,0], ego_to_npc[:,1])

                d_cur = st["per_npc"][k_hl]["d"]
                tb_cur = st["per_npc"][k_hl]["tb"]
                if not np.isfinite(tb_cur):
                    tb_disp = "∞"
                else:
                    tb_disp = f"{min(tb_cur, TTC_CAP):.2f}s" if tb_cur <= TTC_CAP else f">{TTC_CAP:.0f}s"
                info_text.set_text(f"t={tQ:.2f}s\nD_min={d_cur:.2f} m\nTTC_body={tb_disp}\nNPC*={k_hl+1}")
            else:
                d_cur = st["best"]["D"]
                dtxt = f"{d_cur:.2f} m" if np.isfinite(d_cur) else "NA"
                info_text.set_text(f"t={tQ:.2f}s\nD_min={dtxt}\nTTC_body=∞")

            if DEBUG_PRINT_EVERY and (fidx % DEBUG_PRINT_EVERY == 0):
                pe = st["pe"]; ve = st["ve"]
                print(f"[dbg] t={tQ:.2f}s highlight={k_hl+1 if k_hl>=0 else -1}, score={prev_score:.3f}, stick={stick_frames_left}")
                for kk, item in enumerate(st["per_npc"]):
                    if item is None: continue
                    if (DEBUG_FOCUS_NPC is not None) and (kk != DEBUG_FOCUS_NPC): continue
                    d = item["d"]; tb = item["tb"]
                    print(f"  npc#{kk+1}: d={d:6.2f}, tb={'inf' if not np.isfinite(tb) else f'{tb:.2f}'}")

        yT = ax_tsT.get_ylim(); yD = ax_tsD.get_ylim()
        t_cursor_T.set_data([tQ, tQ], [yT[0], yT[1]])
        t_cursor_D.set_data([tQ, tQ], [yD[0], yD[1]])
        curT = np.minimum(T_series[fidx], TTC_CAP)
        curD = D_series[fidx] if np.isfinite(D_series[fidx]) else np.nan
        t_point_T.set_data([tQ],[curT])
        t_point_D.set_data([tQ],[curD])

        return [ego_line_prog, ego_dot, npc_dot_highlight, connect_line, info_text, t_cursor_T, t_cursor_D, t_point_T, t_point_D] + npc_lines_prog + npc_dots_all

    ani = animation.FuncAnimation(fig, update, frames=eff_times.size, init_func=init, blit=False, interval=1000/FPS)

    # Save animation
    if SAVE_MP4:
        out_mp4 = out_path.with_suffix(".mp4")
        try:
            writer = animation.FFMpegWriter(fps=FPS, bitrate=BITRATE)
            ani.save(str(out_mp4), writer=writer)
            print(f"[anim] Saved MP4: {out_mp4}")
        except Exception as e:
            print("[anim] FFMpegWriter failed, try GIF. Error:", e)

    if SAVE_GIF:
        from matplotlib.animation import PillowWriter
        out_gif = out_path.with_suffix(".gif")
        ani.save(str(out_gif), writer=PillowWriter(fps=FPS))
        print(f"[anim] Saved GIF: {out_gif}")

    out_dir = out_path.parent
    # Peaks/valleys detection for engineering annotations and report
    T_finite = np.where(np.isfinite(T_series), T_series, np.nan)
    T_peaks, T_valleys = find_peaks_valleys(T_finite, eff_times, min_separation=1.0, prominence=0.0)
    D_peaks, D_valleys = find_peaks_valleys(D_series, eff_times, min_separation=1.0, prominence=0.0)

    # Save final metrics (paper vs engineering)
    if PAPER_MODE:
        save_final_metrics_plot_paper(out_dir / "final_metrics_paper.png", eff_times, T_series, D_series)
    else:
        save_final_metrics_plot(out_dir / "final_metrics.png", eff_times, T_series, D_series,
                                T_peaks, T_valleys, D_peaks, D_valleys)

    # Snapshots
    save_valley_snapshots(out_dir,
                          nodes_xy, lanelets,
                          ego_t, ego_xy, ego_vxy,
                          npc_list,
                          eff_times, T_series, D_series, TTC_CAP,
                          min_sep_s=1.0,
                          prom_T=0.0,
                          prom_D=0.0)

    # Report
    save_report(out_dir / "report.txt", eff_times, T_series, D_series,
                T_peaks, T_valleys, D_peaks, D_valleys)

    plt.close(fig)

# ===================== final metrics plot (engineering) =====================
def annotate_extrema(ax, times, series, idx_list, color, text_prefix, yoffset=0.0):
    if not idx_list: return
    for i, idx in enumerate(idx_list):
        t = float(times[idx])
        y = float(series[idx])
        if not np.isfinite(y): continue
        ax.plot([t], [y], 'o', color=color, markersize=5, alpha=0.95)
        ax.annotate(f"{text_prefix}{i+1}\n({t:.1f}s,{y:.2f})",
            xy=(t,y), xytext=(t, y + yoffset),
            textcoords="data",
            fontsize=8, color=color,
            ha="center", va="bottom",
            bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor=color, alpha=0.85),
            arrowprops=dict(arrowstyle="-", color=color, alpha=0.7, lw=0.8))

def save_final_metrics_plot(path: Path,
                            times: np.ndarray,
                            T_series: np.ndarray,
                            D_series: np.ndarray,
                            T_peaks: List[int],
                            T_valleys: List[int],
                            D_peaks: List[int],
                            D_valleys: List[int]):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 7.5), sharex=True)
    # TTC
    T_cap = np.minimum(T_series, TTC_CAP)
    ax1.plot(times, T_cap, color="#1f77b4", linewidth=2.0, label="TTC_body (capped)")
    ax1.axhline(TTC_CAP, color="#555", linestyle="--", linewidth=1.0, alpha=0.8, label=f"cap @ {TTC_CAP:.0f}s")
    if SHOW_TTC_ALERT_LINE:
        ax1.axhline(TTC_ALERT_SEC, color="#d62728", linestyle="-", linewidth=1.2, alpha=0.85, label=f"alert {TTC_ALERT_SEC:.1f}s")
    ax1.fill_between(times, TTC_CAP, np.nanmax([TTC_CAP, TTC_CAP+0.001]), color="#1f77b4", alpha=0.12, label=f"> {TTC_CAP:.0f}s region")
    ax1.set_ylabel("TTC_body (s)")
    ax1.set_xlim(times[0], times[-1])
    if np.all(~np.isfinite(T_cap)):
        ax1.set_ylim(0, 1.0)
    else:
        ax1.set_ylim(0.0, max(TTC_CAP + 0.5, float(np.nanmax(np.where(np.isfinite(T_cap), T_cap, np.nan))) + 0.5))
    annotate_extrema(ax1, times, T_cap, T_valleys, color="#e377c2", text_prefix="v", yoffset=0.5)
    annotate_extrema(ax1, times, T_cap, T_peaks,   color="#ff7f0e", text_prefix="p", yoffset=0.5)
    ax1.legend(loc="upper right", framealpha=0.9)

    # D_min
    ax2.plot(times, D_series, color="#2ca02c", linewidth=2.0, label="D_min")
    ax2.set_ylabel("D_min (m)")
    ax2.set_xlabel("time (s)")
    ax2.set_xlim(times[0], times[-1])
    if np.all(~np.isfinite(D_series)):
        ax2.set_ylim(0, 1.0)
    else:
        ax2.set_ylim(0.0, max(5.0, float(np.nanmax(np.where(np.isfinite(D_series), D_series, np.nan))) + 1.0))
    annotate_extrema(ax2, times, D_series, D_valleys, color="#1f77b4", text_prefix="v", yoffset=3.0)
    annotate_extrema(ax2, times, D_series, D_peaks,   color="#d62728", text_prefix="p", yoffset=3.0)
    ax2.legend(loc="upper right", framealpha=0.9)

    fig.suptitle("Final metrics (TTC_body and D_min) with peaks/valleys", fontsize=13)
    fig.tight_layout(rect=[0, 0.02, 1, 0.98])
    fig.savefig(str(path), dpi=160)
    print(f"[metrics] Saved: {path}")
    plt.close(fig)

# ===================== PAPER MODE plotting (with smart label placement) =====================
def build_paper_annotations(times, series, prom, min_sep, max_valleys):
    s = np.array(series, dtype=float)
    t = np.array(times, dtype=float)

    finite_mask = np.isfinite(s)
    if not np.any(finite_mask):
        return None, []
    g_idx = int(np.nanargmin(np.where(finite_mask, s, np.nan)))

    _, valleys_all = find_peaks_valleys(s, t, min_separation=min_sep, prominence=prom)
    valleys = [vi for vi in valleys_all if vi != g_idx]

    valleys_sorted = sorted(valleys, key=lambda i: (s[i], abs(t[i]-t[g_idx])))
    valleys_sel = []
    for vi in valleys_sorted:
        if len(valleys_sel) >= max_valleys:
            break
        if all(abs(t[vi] - t[j]) >= min_sep for j in valleys_sel + [g_idx]):
            valleys_sel.append(vi)
    return g_idx, valleys_sel

def save_final_metrics_plot_paper(path: Path,
                                  times: np.ndarray,
                                  T_series: np.ndarray,
                                  D_series: np.ndarray):
    """
    论文版简洁输出 + 智能标注避让：
      - 上：TTC_body（蓝），cap@10s（灰虚线），alert@1.5s（红实线）
      - 下：D_min（绿）
      - 仅标注：各自的全局最小与至多2个代表性 valley。标注自动避让，gmin 优先。
    """
    fs = PAPER_FONT
    plt.rcParams.update({
        "font.size": fs, "axes.labelsize": fs, "axes.titlesize": fs+1,
        "legend.fontsize": fs-1, "xtick.labelsize": fs-1, "ytick.labelsize": fs-1
    })

    T_cap = np.minimum(T_series, TTC_CAP)

    gT, vT = build_paper_annotations(times, T_cap, prom=PAPER_TTC_PROM, min_sep=PAPER_MIN_SEP, max_valleys=PAPER_MAX_VALLEYS)
    gD, vD = build_paper_annotations(times, D_series, prom=PAPER_D_PROM, min_sep=PAPER_MIN_SEP, max_valleys=PAPER_MAX_VALLEYS)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=PAPER_FIG_SIZE, sharex=True)

    # TTC
    ax1.plot(times, T_cap, color="#1f77b4", linewidth=1.6, label="TTC_body")
    ax1.axhline(TTC_CAP, color="#777", linestyle="--", linewidth=0.8, label=f"cap {TTC_CAP:.0f}s")
    if SHOW_TTC_ALERT_LINE:
        ax1.axhline(TTC_ALERT_SEC, color="#d62728", linestyle="-", linewidth=1.0, label=f"alert {TTC_ALERT_SEC:.1f}s")
    ax1.set_ylabel("TTC (s)")
    ax1.set_xlim(times[0], times[-1])
    if np.any(np.isfinite(T_cap)):
        ax1.set_ylim(0.0, max(TTC_CAP + 0.25, float(np.nanmax(T_cap)) + 0.25))
    else:
        ax1.set_ylim(0, 1.0)

    # ---- smart annotation: auto-avoid overlaps; prioritize gmin ----
    def place_labels(ax, xvals, yvals, labels, colors,
                     y_up_offset=10, y_down_offset=-12,
                     x_jitter=10, marker_ms=3.5, label_bg_alpha=0.95):
        """
        按顺序放置；先上方，若重叠则下方；若仍重叠则左右微移。
        gmin 应该先加入队列，从而优先占位。
        """
        renderer = ax.figure.canvas.get_renderer()
        placed = []  # list of bboxes (display coords)

        for (x, y, text, col) in zip(xvals, yvals, labels, colors):
            if not (np.isfinite(x) and np.isfinite(y)):
                continue
            ax.plot([x], [y], 'o', color=col, ms=marker_ms)

            # initial: up
            txt = ax.annotate(text, xy=(x, y), xytext=(0, y_up_offset),
                              textcoords="offset points",
                              ha="center", va="bottom",
                              fontsize=fs-1, color=col,
                              bbox=dict(boxstyle="round,pad=0.2", facecolor="white",
                                        edgecolor=col, alpha=label_bg_alpha),
                              arrowprops=dict(arrowstyle="-", color=col, lw=0.6, alpha=0.9))
            ax.figure.canvas.draw_idle()
            bb = txt.get_window_extent(renderer=renderer).expanded(1.00, 1.00)

            def overlapped(bbox):
                return any(bbox.overlaps(b) for b in placed)

            if overlapped(bb):
                # try down
                txt.remove()
                txt = ax.annotate(text, xy=(x, y), xytext=(0, y_down_offset),
                                  textcoords="offset points",
                                  ha="center", va="top",
                                  fontsize=fs-1, color=col,
                                  bbox=dict(boxstyle="round,pad=0.2", facecolor="white",
                                            edgecolor=col, alpha=label_bg_alpha),
                                  arrowprops=dict(arrowstyle="-", color=col, lw=0.6, alpha=0.9))
                ax.figure.canvas.draw_idle()
                bb = txt.get_window_extent(renderer=renderer).expanded(1.00, 1.00)

                # horizontal jitter if still overlaps
                shift_dir = 1
                tries = 0
                while overlapped(bb) and tries < 6:
                    dx = shift_dir * (tries + 1) * x_jitter
                    txt.set_position((dx, y_down_offset))
                    ax.figure.canvas.draw_idle()
                    bb = txt.get_window_extent(renderer=renderer).expanded(1.00, 1.00)
                    shift_dir *= -1
                    tries += 1

            placed.append(bb)

    # TTC labels: gmin first, then v1/v2
    x_ttc = []; y_ttc = []; lab_ttc = []; col_ttc = []
    if gT is not None and np.isfinite(T_cap[gT]):
        x_ttc.append(float(times[gT])); y_ttc.append(float(T_cap[gT]))
        lab_ttc.append(f"gmin\n{times[gT]:.1f}s,{T_cap[gT]:.2f}")
        col_ttc.append("#e377c2")
    for i, vi in enumerate(vT, 1):
        if vi is None or not np.isfinite(T_cap[vi]): continue
        x_ttc.append(float(times[vi])); y_ttc.append(float(T_cap[vi]))
        lab_ttc.append(f"v{i}\n{times[vi]:.1f}s,{T_cap[vi]:.2f}")
        col_ttc.append("#e377c2")
    place_labels(ax1, x_ttc, y_ttc, lab_ttc, col_ttc,
                 y_up_offset=10, y_down_offset=-12, x_jitter=10, marker_ms=3.5, label_bg_alpha=0.95)

    ax1.legend(loc="upper right", framealpha=0.9, ncol=1)

    # D_min
    ax2.plot(times, D_series, color="#2ca02c", linewidth=1.6, label="D_min")
    ax2.set_ylabel("D_min (m)")
    ax2.set_xlabel("time (s)")
    ax2.set_xlim(times[0], times[-1])
    if np.any(np.isfinite(D_series)):
        ax2.set_ylim(0.0, max(5.0, float(np.nanmax(D_series)) + 0.25))
    else:
        ax2.set_ylim(0, 1.0)

    # D labels: gmin first, then v1/v2
    x_d = []; y_d = []; lab_d = []; col_d = []
    if gD is not None and np.isfinite(D_series[gD]):
        x_d.append(float(times[gD])); y_d.append(float(D_series[gD]))
        lab_d.append(f"gmin\n{times[gD]:.1f}s,{D_series[gD]:.2f}")
        col_d.append("#d62728")
    for i, vi in enumerate(vD, 1):
        if vi is None or not np.isfinite(D_series[vi]): continue
        x_d.append(float(times[vi])); y_d.append(float(D_series[vi]))
        lab_d.append(f"v{i}\n{times[vi]:.1f}s,{D_series[vi]:.2f}")
        col_d.append("#1f77b4")
    place_labels(ax2, x_d, y_d, lab_d, col_d,
                 y_up_offset=10, y_down_offset=-12, x_jitter=10, marker_ms=3.5, label_bg_alpha=0.95)

    ax2.legend(loc="upper right", framealpha=0.9, ncol=1)

    fig.tight_layout()
    fig.savefig(str(path), dpi=300)
    print(f"[paper-metrics] Saved: {path}")
    plt.close(fig)

# ===================== valley snapshots =====================
def save_valley_snapshots(base_dir: Path,
                          nodes_xy, lanelets,
                          ego_t, ego_xy, ego_vxy,
                          npc_list,
                          times: np.ndarray,
                          T_series: np.ndarray,
                          D_series: np.ndarray,
                          TTC_CAP: float,
                          min_sep_s: float = 1.0,
                          prom_T: float = 0.0,
                          prom_D: float = 0.0):
    T_for_valley = np.where(np.isfinite(T_series), T_series, np.inf)
    _, idx_val_T = find_peaks_valleys(T_for_valley, times, min_separation=min_sep_s, prominence=prom_T)
    _, idx_val_D = find_peaks_valleys(D_series, times, min_separation=min_sep_s, prominence=prom_D)

    out_dir_T = base_dir / "snapshot" / "ttc"
    out_dir_D = base_dir / "snapshot" / "dmin"
    out_dir_T.mkdir(parents=True, exist_ok=True)
    out_dir_D.mkdir(parents=True, exist_ok=True)

    def plot_one(idx: int, tag_dir: Path, tag_short: str):
        tQ = float(times[idx])
        st = compute_frame_state(tQ, ego_t, ego_xy, ego_vxy, npc_list)
        if st is None:
            print(f"[snapshot] skip {tag_short}: no state at t={tQ:.2f}")
            return

        trajs = [ego_xy] + [n["xy"] for n in npc_list if n["xy"].size>0]
        ALL = np.vstack(trajs) if trajs else np.array([[0,0],[1,1]], dtype=float)
        xmin, ymin = np.min(ALL, axis=0) - MAP_AXIS_MARGIN
        xmax, ymax = np.max(ALL, axis=0) + MAP_AXIS_MARGIN

        T_plot = np.where(np.isfinite(T_series), np.minimum(T_series, TTC_CAP), np.nan)

        fig = plt.figure(figsize=(12.5, 6.8))
        gs = fig.add_gridspec(2, 2, height_ratios=[2.2, 1.0], width_ratios=[1.25, 1.0], hspace=0.18, wspace=0.18)
        ax_map = fig.add_subplot(gs[:, 0])
        ax_tsT = fig.add_subplot(gs[0, 1])
        ax_tsD = fig.add_subplot(gs[1, 1])

        draw_lanelet_map(ax_map, nodes_xy, lanelets, face=LANE_FACE, edge=LANE_EDGE)
        ax_map.set_aspect("equal","box")
        ax_map.set_xlim(xmin, xmax); ax_map.set_ylim(ymin, ymax)
        ax_map.set_xlabel("x (m)"); ax_map.set_ylabel("y (m)")
        ax_map.set_title(f"Snapshot at t={tQ:.2f}s ({tag_short})")

        if ego_xy.size>0:
            ax_map.plot(ego_xy[:,0], ego_xy[:,1], color="#1f77b4", alpha=0.25, linewidth=1.6, label="Ego (full)")
        cmap = plt.cm.Set2
        for i, npc in enumerate(npc_list):
            if npc["xy"].size>0:
                col = cmap((i % 8)/7.0)
                ax_map.plot(npc["xy"][:,0], npc["xy"][:,1], color=col, alpha=0.22, linewidth=1.2)

        pe = st["pe"]
        ax_map.plot([pe[0]], [pe[1]], 'o', color="#1f77b4", markersize=8, label="Ego")
        for i, npc in enumerate(npc_list):
            it = interp_at_time_fast(npc["t"], npc["xy"], tQ)
            if it is not None:
                ax_map.plot([it[0]],[it[1]], 'o', color="#999999", alpha=0.7, markersize=6)

        score, tb_arr, d_arr = compute_scores(st["per_npc"], TTC_CAP, HIGHLIGHT_WEIGHTED_SORT, HIGHLIGHT_WD, HIGHLIGHT_DREF)
        idx_all = [i for i in range(len(st["per_npc"])) if st["per_npc"][i] is not None]
        idx_near = [i for i in idx_all if np.isfinite(d_arr[i]) and d_arr[i] <= HIGHLIGHT_NEAR_RADIUS]
        k_near, _ = pick_best(idx_near, score, tb_arr, d_arr, HIGHLIGHT_NEAR_WHEN_TTC_INF)
        k_all, _  = pick_best(idx_all , score, tb_arr, d_arr, HIGHLIGHT_NEAR_WHEN_TTC_INF)
        k_hl = k_near if k_near>=0 else k_all

        if k_hl >= 0 and st["per_npc"][k_hl] is not None:
            pn = st["per_npc"][k_hl]["p"]
            ax_map.plot([pn[0]],[pn[1]], 'o', color="#ff7f0e", markersize=8, label="NPC (highlight)")
            ax_map.plot([pe[0], pn[0]], [pe[1], pn[1]], '-', color="#ff7f0e", linewidth=1.8, alpha=0.9)

        ax_tsT.plot(times, T_plot, color="#1f77b4", linewidth=1.8, alpha=0.95, label="TTC_body (capped)")
        ax_tsT.axhline(TTC_CAP, color="#555", linestyle="--", linewidth=1.0, alpha=0.8)
        if SHOW_TTC_ALERT_LINE:
            ax_tsT.axhline(TTC_ALERT_SEC, color="#d62728", linestyle="-", linewidth=1.2, alpha=0.85, label=f"alert {TTC_ALERT_SEC:.1f}s")
        ax_tsT.fill_between(times, TTC_CAP, np.nanmax([TTC_CAP, TTC_CAP+0.001]), color="#1f77b4", alpha=0.12, label=f"> {TTC_CAP:.0f}s region")
        ax_tsT.set_xlim(times[0], times[-1])
        if np.all(np.isnan(T_plot)): ax_tsT.set_ylim(0,1.0)
        else: ax_tsT.set_ylim(0.0, max(TTC_CAP + 0.5, float(np.nanmax(T_plot)) + 0.5))
        ax_tsT.axvline(times[idx], color="#d62728", linestyle="--", linewidth=1.2)
        ax_tsT.plot([times[idx]], [np.minimum(T_series[idx], TTC_CAP)], 'o', color="#d62728")
        ax_tsT.set_ylabel("TTC_body (s)")
        ax_tsT.legend(loc="upper right", framealpha=0.9)

        ax_tsD.plot(times, D_series, color="#2ca02c", linewidth=1.8, alpha=0.95, label="D_min")
        ax_tsD.set_xlim(times[0], times[-1])
        if np.all(np.isnan(D_series)): ax_tsD.set_ylim(0,1.0)
        else: ax_tsD.set_ylim(0.0, max(5.0, float(np.nanmax(D_series)) + 1.0))
        ax_tsD.axvline(times[idx], color="#d62728", linestyle="--", linewidth=1.2)
        if np.isfinite(D_series[idx]): ax_tsD.plot([times[idx]], [D_series[idx]], 'o', color="#d62728")
        ax_tsD.set_ylabel("D_min (m)"); ax_tsD.set_xlabel("time (s)")
        ax_tsD.legend(loc="upper right", framealpha=0.9)

        tb = st["best"]["TTC_body"]
        tb_txt = "∞" if not np.isfinite(tb) else (f"{tb:.2f}s" if tb <= TTC_CAP else f">{TTC_CAP:.0f}s")
        dmin_txt = f"{st['best']['D']:.2f} m" if np.isfinite(st['best']['D']) else "NA"
        fig.suptitle(f"{tag_short}: t={tQ:.2f}s | TTC_body={tb_txt} | D_min={dmin_txt}", fontsize=12.5)

        fig.tight_layout(rect=[0, 0.02, 1, 0.97])
        out_path = tag_dir / f"snap_{tag_short}_t{tQ:.2f}.png"
        fig.savefig(str(out_path), dpi=160)
        plt.close(fig)
        print(f"[snapshot] Saved: {out_path}")

    for idx in idx_val_T:
        plot_one(idx, out_dir_T, "ttc")
    for idx in idx_val_D:
        plot_one(idx, out_dir_D, "dmin")

# ===================== report =====================
def save_report(path: Path,
                times: np.ndarray,
                T_series: np.ndarray,
                D_series: np.ndarray,
                T_peaks: List[int],
                T_valleys: List[int],
                D_peaks: List[int],
                D_valleys: List[int]):
    def stats(arr):
        a = np.array(arr, dtype=float)
        a = a[np.isfinite(a)]
        if a.size == 0:
            return {"min": np.nan, "max": np.nan, "mean": np.nan}
        return {"min": float(np.min(a)), "max": float(np.max(a)), "mean": float(np.mean(a))}
    T_finite = np.where(np.isfinite(T_series), T_series, np.nan)
    s_T = stats(T_finite)
    s_D = stats(D_series)

    lines=[]
    lines.append("Scene report")
    lines.append("="*60)
    lines.append(f"time span: [{times[0]:.2f}, {times[-1]:.2f}] s")
    lines.append(f"frames: {times.size}")
    lines.append("")
    lines.append("TTC_body stats (finite only):")
    lines.append(f"  min={s_T['min']:.4g} s, max={s_T['max']:.4g} s, mean={s_T['mean']:.4g} s")
    lines.append("D_min stats (finite only):")
    lines.append(f"  min={s_D['min']:.4g} m, max={s_D['max']:.4g} m, mean={s_D['mean']:.4g} m")
    lines.append("")
    def list_extrema(name, idxs, series):
        lines.append(f"{name} ({len(idxs)}):")
        for i, idx in enumerate(idxs):
            t = float(times[idx]); v = float(series[idx])
            lines.append(f"  {i+1:02d}. t={t:.3f}s, value={v:.6g}")
        lines.append("")
    list_extrema("TTC peaks", T_peaks, T_series)
    list_extrema("TTC valleys", T_valleys, T_series)
    list_extrema("D_min peaks", D_peaks, D_series)
    list_extrema("D_min valleys", D_valleys, D_series)

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"[report] Saved: {path}")

# ===================== main =====================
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
    print(f"[anim] Output dir: {out_dir}")

    nodes_xy, lanelets, ego_t, ego_xy, ego_vxy, npc_list = load_all(data_dir, osm_path)
    print(f"[data] Ego frames: {ego_t.size}, NPC count: {len(npc_list)}")

    animate_trajectory_ttc(out_dir / "anim_ttc", nodes_xy, lanelets, ego_t, ego_xy, ego_vxy, npc_list)

if __name__ == "__main__":
    main()