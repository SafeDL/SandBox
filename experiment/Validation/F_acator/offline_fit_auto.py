#!/usr/bin/env python3
import argparse
import glob
import json
import os
import re
from typing import List, Tuple, Dict, Optional

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter, butter, filtfilt
from scipy.optimize import curve_fit
import matplotlib.pyplot as plt

# --------------------------
# Utilities
# --------------------------

def choose_time_column(df: pd.DataFrame, prefer: str = 'ros_time') -> str:
    candidates = [prefer, 'ros_time', 't', 'time', 'wall_time']
    for c in candidates:
        if c in df.columns and not df[c].isna().all():
            return c
    raise RuntimeError(f"No usable time column found. Tried {candidates}")

def unwrap_angle(rad):
    return np.unwrap(rad)

def adaptive_sg_window(fs: float, span_sec: float = 0.4, poly: int = 3, min_len: int = 7) -> tuple[int,int]:
    wl = max(min_len, int(round(span_sec * fs)))
    wl = wl + 1 if wl % 2 == 0 else wl  # odd
    wl = max(wl, (poly + 2) | 1)        # ensure > poly and odd
    return wl, poly

def lowpass_butter(x, fs, fc, order=2):
    if fc is None or fc <= 0 or fc >= fs/2.0:
        return x
    b, a = butter(order, fc/(fs/2.0), btype='low')
    return filtfilt(b, a, x, method="gust")

def compute_derivatives(t, x, fs=None, sg_span_sec=0.4, sg_poly=3):
    if fs is None:
        dt = np.diff(t)
        fs = 1.0 / max(np.median(dt), 1e-3)
    if len(x) < 7:
        dt = np.gradient(t)
        dx = np.gradient(x) / dt
        return x, dx
    wl, poly = adaptive_sg_window(fs, span_sec=sg_span_sec, poly=sg_poly)
    wl = min(wl, len(x) - (1 - len(x)%2))  # ensure wl <= len and odd
    if wl < 3:
        dt = np.gradient(t)
        dx = np.gradient(x) / dt
        return x, dx
    xs = savgol_filter(x, window_length=wl, polyorder=min(poly, wl-1))
    dt = np.gradient(t)
    dx = np.gradient(xs) / dt
    return xs, dx

def step_model(t, t0, y0, yinf, T):
    y = y0 + (yinf - y0) * (1.0 - np.exp(-(t - t0) / max(T, 1e-6)))
    y = np.array(y, copy=True)
    y[t < t0] = y0
    return y

def estimate_delay_by_xcorr(t, u, y, fs, max_delay=2.0, allow_negative=True):
    u0 = u - np.nanmean(u)
    y0 = y - np.nanmean(y)
    n = len(u0)
    if n < 10:
        return 0.0
    corr = np.correlate(y0, u0, mode='full')
    lags = np.arange(-n + 1, n)
    max_lag = int(max_delay * fs)
    if allow_negative:
        m = (lags >= -max_lag) & (lags <= max_lag)
    else:
        m = (lags >= 0) & (lags <= max_lag)
    if not np.any(m):
        return 0.0
    k = int(np.nanargmax(corr[m]))
    lag_samp = lags[m][k]
    return lag_samp / fs

def robust_step_levels(t, u, idx_step: int, fs: float, pre_sec: float = 0.4, post_sec: float = 1.0) -> Tuple[float,float]:
    n_pre = max(3, int(pre_sec * fs))
    n_post = max(3, int(post_sec * fs))
    i0 = max(0, idx_step - n_pre)
    i1 = min(len(u), idx_step + n_post)
    pre = u[i0:idx_step] if idx_step > i0 else u[max(0, idx_step-n_pre):idx_step]
    post = u[idx_step:i1]
    u0 = float(np.median(pre)) if len(pre) > 0 else float(u[0])
    u1 = float(np.median(post)) if len(post) > 0 else float(u[-1])
    return u0, u1

def fit_fopdt_segment(t, u, y, fs, L0: Optional[float], L_search: Tuple[float,float]=(0.0, 0.8)) -> Tuple[Dict, Tuple[float,float,float]]:
    du = np.diff(u)
    if len(du) == 0:
        raise RuntimeError("u too short")
    idx = int(np.argmax(np.abs(du)))
    t_step = t[idx] if idx < len(t) else t[0]
    u0, u1 = robust_step_levels(t, u, idx, fs)
    dU = (u1 - u0) if (u1 - u0) != 0 else 1e-9

    def sweep(L_low, L_high, n=25):
        Ls = np.linspace(max(0.0, L_low), max(0.0, L_high), n)
        best = dict(err=np.inf, params=None, L=None)
        for Lcand in Ls:
            t0_guess = t_step + Lcand
            m_pre = (t < t0_guess) & (t > t0_guess - 0.25)
            y0_guess = float(np.mean(y[m_pre])) if np.any(m_pre) else float(y[0])
            yinf_guess = y0_guess + np.sign(dU) * max(0.05*np.std(y), 0.1*np.abs(y0_guess) + 1e-3)
            T_guess = 0.25
            def f_model(tt, y0p, yinfp, Tp):
                return step_model(tt, t0_guess, y0p, yinfp, Tp)
            try:
                # bounds to avoid unphysical T
                popt, _ = curve_fit(
                    f_model, t, y, p0=[y0_guess, yinf_guess, T_guess],
                    bounds=([-np.inf, -np.inf, 0.03], [np.inf, np.inf, 3.0]),
                    maxfev=8000
                )
                yfit = f_model(t, *popt)
                rmse = float(np.sqrt(np.mean((y - yfit)**2)))
                if rmse < best['err']:
                    best = dict(err=rmse, params=(t0_guess, *popt), L=Lcand)
            except Exception:
                continue
        return best

    if L0 is None:
        coarse = sweep(L_search[0], L_search[1], n=31)
    else:
        coarse = sweep(max(L_search[0], L0-0.8), L0+0.8, n=31)

    if coarse['params'] is None:
        coarse = sweep(0.0, 2.0, n=41)
        if coarse['params'] is None:
            raise RuntimeError("FOPDT fit failed: no valid candidate L")

    Lc = coarse['L']
    fine = sweep(max(0.0, Lc-0.5), Lc+0.5, n=31)
    best = fine if fine['params'] is not None and fine['err'] <= coarse['err'] else coarse

    t0_opt, y0_opt, yinf_opt, T_opt = best['params']
    K_opt = (yinf_opt - y0_opt) / dU

    yfit = step_model(t, t0_opt, y0_opt, yinf_opt, T_opt)
    ss_res = float(np.sum((y - yfit)**2))
    ss_tot = float(np.sum((y - float(np.mean(y)))**2) + 1e-12)
    r2 = 1.0 - ss_res / ss_tot
    rmse = float(np.sqrt(np.mean((y - yfit)**2)))

    return dict(L=best['L'], T=T_opt, K=K_opt, rmse=rmse, r2=r2, n=len(t), dU=float(dU)), (t0_opt, y0_opt, yinf_opt)

def parse_meta(meta_str: str):
    out = {}
    if not isinstance(meta_str, str) or not meta_str:
        return out
    for p in meta_str.split(';'):
        if '=' in p:
            k, v = p.split('=', 1)
            out[k.strip()] = v.strip()
        else:
            out[p.strip()] = ''
    return out

# --------------------------
# I/O and signal building
# --------------------------

def load_v2r_csv(csv_path):
    df = pd.read_csv(csv_path)
    tcol = choose_time_column(df, prefer='ros_time')
    if tcol not in df.columns or df[tcol].isna().all():
        raise RuntimeError("V2R CSV lacks valid time column.")
    for col in ['steering_angle','speed','event_type','channel','meta']:
        if col not in df.columns:
            df[col] = ''
    df = df.sort_values(tcol).reset_index(drop=True)
    return df, tcol

def load_gts_csv(gts_csv_path):
    df = pd.read_csv(gts_csv_path)
    tcol = choose_time_column(df, prefer='ros_time')
    required = [tcol,'x','y','z','qx','qy','qz','qw','yaw']
    for c in required:
        if c not in df.columns:
            raise RuntimeError(f"GTS CSV missing column: {c}")
    df = df.sort_values(tcol).reset_index(drop=True)
    t = df[tcol].to_numpy(dtype=float)
    yaw = unwrap_angle(df['yaw'].to_numpy(dtype=float))
    return dict(t=t, yaw=yaw, df=df, tcol=tcol)

def combine_cmd_events(df: pd.DataFrame, tcol: str) -> pd.DataFrame:
    dfc = df[df['event_type'].isin(['CMD_SENT_BY_NRF','V2R_DEQUEUED_SEND','CMD_SENT'])].copy()
    if len(dfc) == 0:
        return dfc
    dfc = dfc[[tcol, 'steering_angle', 'speed', 'event_type']]
    priority = {'CMD_SENT_BY_NRF': 3, 'V2R_DEQUEUED_SEND': 2, 'CMD_SENT': 1}
    dfc['prio'] = dfc['event_type'].map(priority).fillna(0).astype(int)
    dfc = dfc.sort_values([tcol, 'prio'], ascending=[True, False])
    dfc = dfc.drop_duplicates(subset=[tcol], keep='first')
    dfc = dfc.drop(columns=['prio']).reset_index(drop=True)
    return dfc

def build_inputs_from_v2r(df: pd.DataFrame, tcol: str, t_grid: np.ndarray, u_clip: Dict[str, Tuple[float,float]] = None):
    df_cmd = combine_cmd_events(df, tcol)
    u_steer = np.zeros_like(t_grid)
    u_speed = np.zeros_like(t_grid)
    if len(df_cmd) == 0:
        return u_steer, u_speed

    times = df_cmd[tcol].to_numpy(dtype=float)
    us = df_cmd['steering_angle'].fillna(0.0).to_numpy(dtype=float)
    vs = df_cmd['speed'].fillna(0.0).to_numpy(dtype=float)

    if u_clip and 'steer' in u_clip:
        lo, hi = u_clip['steer']
        us = np.clip(us, lo, hi)
    if u_clip and 'long' in u_clip:
        lo, hi = u_clip['long']
        vs = np.clip(vs, lo, hi)

    idx_cmd = np.searchsorted(t_grid, times, side='left')
    last_i = 0
    last_u = float(us[0]) if len(us) else 0.0
    last_v = float(vs[0]) if len(vs) else 0.0
    for i, gi in enumerate(idx_cmd):
        gi = int(gi)
        if gi <= 0:
            last_u = float(us[i]); last_v = float(vs[i])
            continue
        if gi > last_i:
            u_steer[last_i:gi] = last_u
            u_speed[last_i:gi] = last_v
        if gi < len(t_grid):
            last_i = gi
            last_u = float(us[i])
            last_v = float(vs[i])
        else:
            break
    u_steer[last_i:] = last_u
    u_speed[last_i:] = last_v

    # 单位统一：steer 命令度->弧度
    u_steer = np.deg2rad(u_steer)

    return u_steer, u_speed

def resample_outputs(gts, t_grid, fs, lowpass_fc=None):
    tcol = gts['tcol']
    yaw = np.interp(t_grid, gts['t'], gts['yaw'])
    yaw = lowpass_butter(yaw, fs=fs, fc=lowpass_fc, order=2) if lowpass_fc else yaw
    # yaw_rate 导数默认更稳健的窗口
    _, r = compute_derivatives(t_grid, yaw, fs=fs, sg_span_sec=0.4, sg_poly=3)

    tx = gts['df'][tcol].to_numpy(dtype=float)
    x = gts['df']['x'].to_numpy(dtype=float)
    y = gts['df']['y'].to_numpy(dtype=float)
    xg = np.interp(t_grid, tx, x)
    yg = np.interp(t_grid, tx, y)
    xg = lowpass_butter(xg, fs=fs, fc=lowpass_fc, order=2) if lowpass_fc else xg
    yg = lowpass_butter(yg, fs=fs, fc=lowpass_fc, order=2) if lowpass_fc else yg
    _, vx = compute_derivatives(t_grid, xg, fs=fs, sg_span_sec=0.4)
    _, vy = compute_derivatives(t_grid, yg, fs=fs, sg_span_sec=0.4)
    v = np.sqrt(vx**2 + vy**2)
    return dict(r=r, v=v)

# --------------------------
# Segment discovery
# --------------------------

def find_segments_from_meta(df: pd.DataFrame, tcol: str, channel: str) -> List[Dict]:
    segs = []
    begins = df[(df['event_type'] == 'TEST_SEG_BEGIN') & (df['channel'] == channel)].sort_values(tcol)
    ends   = df[(df['event_type'] == 'TEST_SEG_END')   & (df['channel'] == channel)].sort_values(tcol)
    j = 0
    for i in range(len(begins)):
        tb = float(begins.iloc[i][tcol])
        meta = str(begins.iloc[i].get('meta', ''))
        while j < len(ends) and float(ends.iloc[j][tcol]) <= tb:
            j += 1
        if j >= len(ends):
            break
        te = float(ends.iloc[j][tcol])
        segs.append({'t_begin': tb, 't_end': te, 'meta': meta, 'channel': channel, 'src': 'meta'})
        j += 1
    return segs

def detect_segments_from_u(t_grid: np.ndarray, u: np.ndarray, fs: float, min_gap_sec: float = 0.8, pre_sec: float=0.5, post_sec: float=1.2, dU_thresh: float=5e-4) -> List[Dict]:
    du = np.diff(u, prepend=u[0])
    mad = np.median(np.abs(du - np.median(du))) + 1e-9
    thr = max(dU_thresh, 6.0 * mad)
    idxs = np.where(np.abs(du) >= thr)[0]
    if len(idxs) == 0:
        return []
    segs = []
    last_t = -1e9
    for i in idxs:
        t_i = t_grid[i]
        if t_i - last_t < min_gap_sec:
            continue
        tb = max(t_grid[0], t_i - pre_sec)
        te = min(t_grid[-1], t_i + post_sec)
        segs.append({'t_begin': float(tb), 't_end': float(te), 'meta': f'auto_step@{t_i:.3f}', 'channel': 'auto', 'src': 'auto'})
        last_t = t_i
    return segs

def merge_segments(meta_segs: List[Dict], auto_segs: List[Dict], channel: str) -> List[Dict]:
    out = []
    for s in meta_segs:
        if s['channel'] == channel:
            out.append(s)
    for s in auto_segs:
        s2 = dict(s)
        s2['channel'] = channel
        out.append(s2)
    return out

# --------------------------
# Main processing
# --------------------------

def summarize_params(arr):
    arr = np.asarray(arr)
    if len(arr) == 0:
        return dict(median=None, mean=None, p05=None, p95=None, n=0)
    return {
        'median': float(np.median(arr)),
        'mean': float(np.mean(arr)),
        'p05': float(np.percentile(arr, 5)),
        'p95': float(np.percentile(arr, 95)),
        'n': int(len(arr))
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gts_csv', required=True)
    ap.add_argument('--v2r_csv', required=False)
    ap.add_argument('--outdir', default='fit_results_csv')
    ap.add_argument('--plot', action='store_true')
    ap.add_argument('--fs', type=float, default=50.0)
    ap.add_argument('--lowpass_fc', type=float, default=0.5)
    ap.add_argument('--min_seg_len', type=float, default=1.2)
    ap.add_argument('--min_step_amp', type=float, default=1e-4, help='minimum |Δu| within segment to consider')
    ap.add_argument('--max_delay', type=float, default=2.0)
    # 物理性门限
    ap.add_argument('--T_min', type=float, default=0.03)
    ap.add_argument('--T_max', type=float, default=3.0)
    ap.add_argument('--r2_min', type=float, default=0.6)
    ap.add_argument('--K_max_steer', type=float, default=5.0)
    ap.add_argument('--K_max_long', type=float, default=5.0)
    ap.add_argument('--y_thresh_steer', type=float, default=0.01)  # rad/s
    ap.add_argument('--y_thresh_long', type=float, default=0.05)   # m/s
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    # 1) load V2R CSV
    csv_path = args.v2r_csv
    if not csv_path:
        cand = sorted(glob.glob('logs/transceiver_latency_*.csv'))
        if not cand:
            raise RuntimeError("No transceiver_latency_*.csv found in logs/. Specify --v2r_csv.")
        csv_path = cand[-1]
    df_v2r, tcol_v2r = load_v2r_csv(csv_path)
    print(f"Loaded V2R CSV: {csv_path}, rows={len(df_v2r)}, time_col={tcol_v2r}")

    # 2) load GTS CSV
    gts = load_gts_csv(args.gts_csv)
    print(f"Loaded GTS CSV: {args.gts_csv}, samples={len(gts['t'])}, time_col={gts['tcol']}")

    print(f"V2R time range: {df_v2r[tcol_v2r].min()} {df_v2r[tcol_v2r].max()}")
    print(f"GTS time range: {gts['t'].min()} {gts['t'].max()}")

    # 3) unify time window
    t_min = max(df_v2r[tcol_v2r].min(), gts['t'].min())
    t_max = min(df_v2r[tcol_v2r].max(), gts['t'].max())
    if t_max <= t_min:
        raise RuntimeError("No overlapping time between V2R CSV and GTS CSV.")
    fs = float(args.fs)
    t_grid = np.arange(t_min, t_max, 1.0/fs)

    # 4) inputs (ZOH) with clipping to reasonable ranges
    u_steer, u_speed = build_inputs_from_v2r(
        df_v2r, tcol_v2r, t_grid,
        u_clip={'steer': (-10.0, 10.0), 'long': (-1.0, 1.0)}
    )
    print(f"u_steer(rad) range: [{np.min(u_steer):.4f}, {np.max(u_steer):.4f}]  u_speed range: [{np.min(u_speed):.3f}, {np.max(u_speed):.3f}]")

    # 5) outputs
    outs = resample_outputs(gts, t_grid, fs=fs, lowpass_fc=(args.lowpass_fc if args.lowpass_fc and args.lowpass_fc > 0 else None))
    r = outs['r']
    v = outs['v']

    # 6) segments (meta + auto)
    segs_meta_steer = find_segments_from_meta(df_v2r, tcol_v2r, 'steer')
    segs_meta_long  = find_segments_from_meta(df_v2r, tcol_v2r, 'long')
    segs_auto_steer = detect_segments_from_u(t_grid, u_steer, fs, dU_thresh=args.min_step_amp)
    segs_auto_long  = detect_segments_from_u(t_grid, u_speed, fs, dU_thresh=args.min_step_amp)

    segs_steer = merge_segments(segs_meta_steer, segs_auto_steer, 'steer')
    segs_long  = merge_segments(segs_meta_long,  segs_auto_long,  'long')

    # de-duplicate overlapping segments by start time
    def dedup_segments(segs: List[Dict]) -> List[Dict]:
        segs = sorted(segs, key=lambda s: (s['t_begin'], s['t_end']))
        out = []
        last_tb = -1e9
        for s in segs:
            if s['t_begin'] - last_tb < 0.25 and len(out) > 0:
                if s['t_end'] > out[-1]['t_end']:
                    out[-1]['t_end'] = s['t_end']
                    out[-1]['meta'] += f"|{s['meta']}"
                    out[-1]['src'] += f"+{s.get('src','')}"
                continue
            out.append(dict(s))
            last_tb = s['t_begin']
        return out

    segs_steer = dedup_segments(segs_steer)
    segs_long  = dedup_segments(segs_long)

    # filter by length and window
    def filter_by_window_and_len(segs: List[Dict]) -> List[Dict]:
        out = []
        for s in segs:
            tb, te = s['t_begin'], s['t_end']
            if te <= tb:
                continue
            if te - tb < args.min_seg_len:
                continue
            if te < t_grid[0] or tb > t_grid[-1]:
                continue
            out.append(s)
        return out

    segs_steer = filter_by_window_and_len(segs_steer)
    segs_long  = filter_by_window_and_len(segs_long)

    print(f"Using segments: steer={len(segs_steer)}, long={len(segs_long)}")
    def likely_step(meta: str, channel: str) -> bool:
        kv = parse_meta(meta)
        plan = kv.get('plan', '')
        if channel == 'steer' and 'sine' in plan:
            return False
        return True

    results = {
        'steer': {'segments': [], 'L': [], 'T': [], 'K': [], 'rmse': [], 'r2': []},
        'long':  {'segments': [], 'L': [], 'T': [], 'K': [], 'rmse': [], 'r2': []}
    }

    def keep_by_physics(channel: str, fit: Dict, y_seg: np.ndarray) -> Tuple[bool, Optional[str]]:
        T, K, r2 = float(fit['T']), float(fit['K']), float(fit['r2'])
        dy = float(np.median(y_seg[-max(3, len(y_seg)//10):]) - np.median(y_seg[:max(3, len(y_seg)//10)]))
        if T < args.T_min or T > args.T_max:
            return False, f"T_out_of_bounds({T:.3f})"
        if r2 < args.r2_min:
            return False, f"low_r2({r2:.3f})"
        if channel == 'steer':
            if abs(dy) < args.y_thresh_steer:
                return False, f"small_dy({dy:.4f})"
            if abs(K) > args.K_max_steer:
                return False, f"absK_large({K:.3f})"
        else:
            if abs(dy) < args.y_thresh_long:
                return False, f"small_dy({dy:.4f})"
            if abs(K) > args.K_max_long:
                return False, f"absK_large({K:.3f})"
        return True, None

    def process_channel(channel, ysig, usig, yname):
        segs = segs_steer if channel == 'steer' else segs_long
        print(f"Processing {channel}: {len(segs)} segments...")
        for seg in segs:
            tb, te = float(seg['t_begin']), float(seg['t_end'])
            meta = seg.get('meta', '')
            if not likely_step(meta, channel):
                continue
            m = (t_grid >= tb) & (t_grid <= te)
            if np.sum(m) < int(args.min_seg_len * fs):
                continue
            t_seg_full = t_grid[m]
            u_seg_full = usig[m]
            y_seg_full = ysig[m]

            # 以最强跃迁点为中心，二次切窗（即便是 meta 段）
            du_full = np.diff(u_seg_full, prepend=u_seg_full[0])
            idx_full = int(np.argmax(np.abs(du_full)))
            w_pre, w_post = int(0.4*fs), int(1.0*fs)
            i0 = max(0, idx_full - w_pre)
            i1 = min(len(t_seg_full), idx_full + w_post)
            if i1 - i0 >= max(5, int(args.min_seg_len * fs)):
                t_seg = t_seg_full[i0:i1]
                u_seg = u_seg_full[i0:i1]
                y_seg = y_seg_full[i0:i1]
            else:
                t_seg, u_seg, y_seg = t_seg_full, u_seg_full, y_seg_full

            # dU 检查（允许 ±0.3 s 扩展）
            du = np.diff(u_seg, prepend=u_seg[0])
            idx = int(np.argmax(np.abs(du)))
            u0, u1 = robust_step_levels(t_seg, u_seg, idx, fs)
            dU = abs(u1 - u0)
            if dU < args.min_step_amp:
                tb2 = max(t_grid[0], t_seg[0] - 0.3)
                te2 = min(t_grid[-1], t_seg[-1] + 0.3)
                m2 = (t_grid >= tb2) & (t_grid <= te2)
                t2, u2, y2 = t_grid[m2], usig[m2], ysig[m2]
                du2 = np.diff(u2, prepend=u2[0])
                idx2 = int(np.argmax(np.abs(du2)))
                u0b, u1b = robust_step_levels(t2, u2, idx2, fs)
                dU2 = abs(u1b - u0b)
                if dU2 > dU:
                    t_seg, u_seg, y_seg = t2, u2, y2
                    idx, u0, u1, dU = idx2, u0b, u1b, dU2

            if dU < args.min_step_amp:
                results[channel]['segments'].append({
                    'meta': meta, 'channel': channel, 'src': seg.get('src',''),
                    't_begin': tb, 't_end': te, 'reason': 'filtered_small_step', 'dU': float(dU)
                })
                continue

            try:
                L0 = estimate_delay_by_xcorr(t_seg, u_seg, y_seg, fs=fs, max_delay=args.max_delay, allow_negative=True)
            except Exception:
                L0 = None

            try:
                fit, model_params = fit_fopdt_segment(t_seg, u_seg, y_seg, fs=fs, L0=L0, L_search=(0.0, min(0.8, args.max_delay)))
                ok = np.isfinite(fit['r2'])
            except Exception as e:
                ok = False
                fit = None
                model_params = None
                err = repr(e)

            if not ok:
                results[channel]['segments'].append({
                    'meta': meta, 'channel': channel, 'src': seg.get('src',''),
                    't_begin': tb, 't_end': te, 'reason': 'fit_failure',
                    'dU': float(dU), 'L0_xcorr': float(L0) if L0 is not None else None,
                    'error': err
                })
                continue

            # 物理性门限过滤
            keep, why = keep_by_physics(channel, fit, y_seg)
            seg_row = {
                'meta': meta, 'channel': channel, 'src': seg.get('src',''),
                't_begin': tb, 't_end': te,
                'L': float(fit['L']), 'T': float(fit['T']), 'K': float(fit['K']),
                'rmse': float(fit['rmse']), 'r2': float(fit['r2']), 'n': int(fit['n']),
                'dU': float(fit['dU']), 'L0_xcorr': float(L0) if L0 is not None else None
            }
            if keep:
                seg_row['kept_in_summary'] = True
                results[channel]['segments'].append(seg_row)
                for k in ['L','T','K','rmse','r2']:
                    results[channel][k].append(float(fit[k]))
                if args.plot and model_params is not None:
                    y0 = model_params[1]; yinf = model_params[2]
                    t0p = model_params[0]
                    yfit = step_model(t_seg, t0p, y0, yinf, fit['T'])
                    plt.figure(figsize=(9,4))
                    ttl = f"{channel} FOPDT fit ({yname}) [{seg.get('src','')}]"
                    if meta:
                        ttl += f"\n{meta}"
                    plt.title(ttl)
                    plt.plot(t_seg, y_seg, 'b-', label=f'y({yname})')
                    plt.plot(t_seg, yfit, 'r--', label='fit')
                    plt.plot(t_seg, u_seg, 'k:', label='u (input)')
                    plt.xlabel('time (s)')
                    plt.legend(loc='best')
                    fname_meta = re.sub(r'[^a-zA-Z0-9_]+','_', meta)[:100]
                    fname = f"{channel}_fit_{fname_meta}_{int(tb*1000)}_{int(te*1000)}.png"
                    plt.tight_layout()
                    plt.savefig(os.path.join(args.outdir, fname))
                    plt.close()
            else:
                seg_row['kept_in_summary'] = False
                seg_row['unphysical_reason'] = why
                results[channel]['segments'].append(seg_row)

    process_channel('steer', outs['r'], u_steer, yname='yaw_rate')
    process_channel('long',  outs['v'], u_speed, yname='speed')

    # summary
    summary = {}
    for ch in ['steer','long']:
        summary[ch] = {
            'L': summarize_params(results[ch]['L']),
            'T': summarize_params(results[ch]['T']),
            'K': summarize_params(results[ch]['K']),
            'rmse': summarize_params(results[ch]['rmse']),
            'r2': summarize_params(results[ch]['r2']),
            'n_segments': int(len([s for s in results[ch]['segments'] if s.get('kept_in_summary', False)]))
        }

    # save outputs
    with open(os.path.join(args.outdir, 'fit_summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)

    for ch in ['steer','long']:
        pd.DataFrame(results[ch]['segments']).to_csv(os.path.join(args.outdir, f'{ch}_segments.csv'), index=False)

    print("Done. Summary saved to", os.path.join(args.outdir, 'fit_summary.json'))
    print(json.dumps(summary, indent=2))

if __name__ == '__main__':
    main()