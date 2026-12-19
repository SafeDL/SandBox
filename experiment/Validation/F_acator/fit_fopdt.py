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
    candidates = [prefer, 'ros_time', 't', 'time']
    for c in candidates:
        if c in df.columns and not df[c].isna().all():
            return c
    raise RuntimeError(f"No usable time column found. Tried {candidates}")

def unwrap_angle(rad):
    return np.unwrap(rad)

def adaptive_sg_window(fs: float, span_sec: float = 0.3, poly: int = 3, min_len: int = 7) -> tuple[int,int]:
    wl = max(min_len, int(round(span_sec * fs)))
    wl = wl + 1 if wl % 2 == 0 else wl
    wl = max(wl, (poly + 2) | 1)
    return wl, poly

def lowpass_butter(x, fs, fc, order=2):
    if fc is None or fc <= 0 or fc >= fs/2.0:
        return x
    b, a = butter(order, fc/(fs/2.0), btype='low')
    # 零相位
    return filtfilt(b, a, x, method="gust")

def compute_derivatives(t, x, fs=None, sg_span_sec=0.3, sg_poly=3):
    if fs is None:
        dt = np.diff(t)
        fs = 1.0 / max(np.median(dt), 1e-3)
    if len(x) < 7:
        dt = np.gradient(t)
        dx = np.gradient(x) / dt
        return x, dx
    wl, poly = adaptive_sg_window(fs, span_sec=sg_span_sec, poly=sg_poly)
    wl = min(wl, len(x) - (1 - len(x)%2))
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

def robust_step_levels(t, u, idx_step: int, fs: float, pre_sec: float = 0.3, post_sec: float = 0.8) -> Tuple[float,float]:
    n_pre = max(3, int(pre_sec * fs))
    n_post = max(3, int(post_sec * fs))
    i0 = max(0, idx_step - n_pre)
    i1 = min(len(u), idx_step + n_post)
    pre = u[i0:idx_step] if idx_step > i0 else u[max(0, idx_step-n_pre):idx_step]
    post = u[idx_step:i1]
    u0 = float(np.median(pre)) if len(pre) > 0 else float(u[0])
    u1 = float(np.median(post)) if len(post) > 0 else float(u[-1])
    return u0, u1

# --------------------------
# I/O and signal building
# --------------------------
def load_v2r_csv(csv_path):
    df = pd.read_csv(csv_path)
    tcol = choose_time_column(df, prefer='ros_time')
    for col in ['steering_angle','speed','event_type','channel','meta','intent_time','intent_type','u_cmd_deg','steer_sign']:
        if col not in df.columns:
            df[col] = np.nan if col in ('steer_sign','u_cmd_deg','intent_time') else ''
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

def pick_input_events(df: pd.DataFrame, tcol: str, priority: List[str]) -> pd.DataFrame:
    # 支持事件：CMD_INTENT, CMD_SENT, V2R_DEQUEUED_SEND, CMD_SENT_BY_NRF
    # CMD_INTENT 使用 intent_time 替代 ros_time
    rows = []
    for _, r in df.iterrows():
        et = str(r.get('event_type',''))
        if et not in priority:
            continue
        if et == 'CMD_INTENT':
            t = r.get('intent_time', np.nan)
        else:
            t = r.get(tcol, np.nan)
        if np.isnan(t):
            continue
        rows.append({
            't': float(t),
            'event_type': et,
            'steering_angle': float(r.get('steering_angle', 0.0)) if not pd.isna(r.get('steering_angle', np.nan)) else 0.0,
            'speed': float(r.get('speed', 0.0)) if not pd.isna(r.get('speed', np.nan)) else 0.0,
            'u_cmd_deg': float(r.get('u_cmd_deg', np.nan)) if not pd.isna(r.get('u_cmd_deg', np.nan)) else np.nan,
            'steer_sign': int(r.get('steer_sign', 1)) if not pd.isna(r.get('steer_sign', np.nan)) else 1
        })
    if not rows:
        return pd.DataFrame(columns=['t','steering_angle','speed','event_type','u_cmd_deg','steer_sign'])
    dfc = pd.DataFrame(rows)
    # 同一时刻多事件，按优先级去重
    prio_map = {et: i for i, et in enumerate(priority[::-1])}  # 高优先级更大
    dfc['prio'] = dfc['event_type'].map(lambda x: prio_map.get(x, 0))
    dfc = dfc.sort_values(['t','prio'], ascending=[True, False])
    dfc = dfc.drop_duplicates(subset=['t'], keep='first')
    return dfc.drop(columns=['prio'])

def build_inputs_from_events(df_events: pd.DataFrame, t_grid: np.ndarray, steer_sign_cli: int, clip: Dict[str, Tuple[float,float]] = None):
    # u 使用 u_cmd_deg 优先（已在记录端乘过 steer_sign），否则用 steer_sign_cli * steering_angle
    times = df_events['t'].to_numpy(dtype=float)
    if 'u_cmd_deg' in df_events.columns and not df_events['u_cmd_deg'].isna().all():
        us_deg = df_events['u_cmd_deg'].to_numpy(dtype=float)
        # 对于缺失值，回退到 steer_sign*steering_angle
        mask_nan = np.isnan(us_deg)
        if np.any(mask_nan):
            us_deg[mask_nan] = steer_sign_cli * df_events['steering_angle'].to_numpy(dtype=float)[mask_nan]
    else:
        us_deg = steer_sign_cli * df_events['steering_angle'].to_numpy(dtype=float)

    vs = df_events['speed'].to_numpy(dtype=float)
    if clip and 'steer' in clip:
        lo, hi = clip['steer']
        us_deg = np.clip(us_deg, lo, hi)
    if clip and 'long' in clip:
        lo, hi = clip['long']
        vs = np.clip(vs, lo, hi)

    u_steer = np.zeros_like(t_grid)
    u_speed = np.zeros_like(t_grid)
    idx_cmd = np.searchsorted(t_grid, times, side='left')
    last_i = 0
    last_u = float(us_deg[0]) if len(us_deg) else 0.0
    last_v = float(vs[0]) if len(vs) else 0.0
    for i, gi in enumerate(idx_cmd):
        gi = int(gi)
        if gi <= 0:
            last_u = float(us_deg[i]); last_v = float(vs[i]); continue
        if gi > last_i:
            u_steer[last_i:gi] = last_u
            u_speed[last_i:gi] = last_v
        if gi < len(t_grid):
            last_i = gi
            last_u = float(us_deg[i])
            last_v = float(vs[i])
        else:
            break
    u_steer[last_i:] = last_u
    u_speed[last_i:] = last_v
    return np.deg2rad(u_steer), u_speed

def resample_outputs(gts, t_grid, fs, lowpass_fc=None, no_filter=False):
    yaw = np.interp(t_grid, gts['t'], gts['yaw'])
    if not no_filter and lowpass_fc and lowpass_fc > 0:
        yaw = lowpass_butter(yaw, fs=fs, fc=lowpass_fc, order=2)
    _, r = compute_derivatives(t_grid, yaw, fs=fs, sg_span_sec=0.25 if not no_filter else 0.15, sg_poly=3)
    tx = gts['df'][gts['tcol']].to_numpy(dtype=float)
    x = gts['df']['x'].to_numpy(dtype=float)
    y = gts['df']['y'].to_numpy(dtype=float)
    xg = np.interp(t_grid, tx, x)
    yg = np.interp(t_grid, tx, y)
    if not no_filter and lowpass_fc and lowpass_fc > 0:
        xg = lowpass_butter(xg, fs=fs, fc=lowpass_fc, order=2)
        yg = lowpass_butter(yg, fs=fs, fc=lowpass_fc, order=2)
    _, vx = compute_derivatives(t_grid, xg, fs=fs, sg_span_sec=0.25 if not no_filter else 0.15)
    _, vy = compute_derivatives(t_grid, yg, fs=fs, sg_span_sec=0.25 if not no_filter else 0.15)
    v = np.sqrt(vx**2 + vy**2)
    return dict(r=r, v=v)

# --------------------------
# Segment discovery（保持与原版类似）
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

def detect_segments_from_u(t_grid: np.ndarray, u: np.ndarray, fs: float, min_gap_sec: float = 0.8, pre_sec: float=0.4, post_sec: float=1.0, dU_thresh: float=5e-4) -> List[Dict]:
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

# --------------------------
# FOPDT fitting
# --------------------------
def fit_fopdt_segment(t, u, y, fs, L0: Optional[float], L_search: Tuple[float,float]=(0.0, 0.8)) -> Tuple[Dict, Tuple[float,float,float]]:
    du = np.diff(u)
    if len(du) == 0:
        raise RuntimeError("u too short")
    idx = int(np.argmax(np.abs(du)))
    t_step = t[idx] if idx < len(t) else t[0]
    # 估计水平
    def robust_levels(t, u, idx):
        n_pre = max(3, int(0.3*fs))
        n_post = max(3, int(0.8*fs))
        i0 = max(0, idx - n_pre)
        i1 = min(len(u), idx + n_post)
        pre = u[i0:idx] if idx > i0 else u[max(0, idx-n_pre):idx]
        post = u[idx:i1]
        u0 = float(np.median(pre)) if len(pre) else float(u[0])
        u1 = float(np.median(post)) if len(post) else float(u[-1])
        return u0, u1
    u0, u1 = robust_levels(t, u, idx)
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
        coarse = sweep(max(L_search[0], L0-0.6), min(L_search[1], L0+0.6), n=31)
    if coarse['params'] is None:
        coarse = sweep(0.0, 2.0, n=41)
        if coarse['params'] is None:
            raise RuntimeError("FOPDT fit failed: no valid candidate L")
    Lc = coarse['L']
    fine = sweep(max(0.0, Lc-0.4), Lc+0.4, n=31)
    best = fine if fine['params'] is not None and fine['err'] <= coarse['err'] else coarse

    t0_opt, y0_opt, yinf_opt, T_opt = best['params']
    K_opt = (yinf_opt - y0_opt) / dU
    yfit = step_model(t, t0_opt, y0_opt, yinf_opt, T_opt)
    ss_res = float(np.sum((y - yfit)**2))
    ss_tot = float(np.sum((y - float(np.mean(y)))**2) + 1e-12)
    r2 = 1.0 - ss_res / ss_tot
    rmse = float(np.sqrt(np.mean((y - yfit)**2)))
    return dict(L=best['L'], T=T_opt, K=K_opt, rmse=rmse, r2=r2, n=len(t), dU=float(dU)), (t0_opt, y0_opt, yinf_opt)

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
    ap.add_argument('--lowpass_fc', type=float, default=0.8)
    ap.add_argument('--no_filter', action='store_true')
    ap.add_argument('--min_seg_len', type=float, default=1.0)
    ap.add_argument('--min_step_amp', type=float, default=1e-4)
    ap.add_argument('--max_delay', type=float, default=2.0)
    ap.add_argument('--T_min', type=float, default=0.03)
    ap.add_argument('--T_max', type=float, default=3.0)
    ap.add_argument('--r2_min', type=float, default=0.6)
    ap.add_argument('--K_max_steer', type=float, default=5.0)
    ap.add_argument('--K_max_long', type=float, default=5.0)
    ap.add_argument('--y_thresh_steer', type=float, default=0.01)
    ap.add_argument('--y_thresh_long', type=float, default=0.05)
    ap.add_argument('--steer_sign', type=int, default=1, help='analysis-time sign, 1 or -1')
    ap.add_argument('--input_event_priority', type=str,
                    default='CMD_INTENT,CMD_SENT,V2R_DEQUEUED_SEND,CMD_SENT_BY_NRF',
                    help='comma-separated event types priority')
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    # load V2R CSV
    csv_path = args.v2r_csv
    if not csv_path:
        cand = sorted(glob.glob('logs/transceiver_latency_*.csv'))
        if not cand:
            raise RuntimeError("No transceiver_latency_*.csv found in logs/. Specify --v2r_csv.")
        csv_path = cand[-1]
    df_v2r, tcol_v2r = load_v2r_csv(csv_path)
    print(f"Loaded V2R CSV: {csv_path}, rows={len(df_v2r)}, time_col={tcol_v2r}")

    # load GTS CSV
    gts = load_gts_csv(args.gts_csv)
    print(f"Loaded GTS CSV: {args.gts_csv}, samples={len(gts['t'])}, time_col={gts['tcol']}")

    # time window
    t_min = max(df_v2r[tcol_v2r].min(), gts['t'].min())
    t_max = min(df_v2r[tcol_v2r].max(), gts['t'].max())
    if t_max <= t_min:
        raise RuntimeError("No overlapping time between V2R CSV and GTS CSV.")
    fs = float(args.fs)
    t_grid = np.arange(t_min, t_max, 1.0/fs)

    # pick input events
    priority = [p.strip() for p in args.input_event_priority.split(',') if p.strip()]
    df_events = pick_input_events(df_v2r, tcol_v2r, priority)
    if len(df_events) == 0:
        raise RuntimeError("No input events found with the given priority order.")
    # build inputs
    u_steer, u_speed = build_inputs_from_events(
        df_events, t_grid,
        steer_sign_cli=1 if args.steer_sign not in (-1,1) else args.steer_sign,
        clip={'steer': (-15.0, 15.0), 'long': (-2.0, 2.0)}
    )
    print(f"u_steer(rad) range: [{np.min(u_steer):.4f}, {np.max(u_steer):.4f}]  u_speed range: [{np.min(u_speed):.3f}, {np.max(u_speed):.3f}]")

    # outputs
    outs = resample_outputs(gts, t_grid, fs=fs, lowpass_fc=(None if args.no_filter else args.lowpass_fc), no_filter=args.no_filter)
    r = outs['r']
    v = outs['v']

    # segments
    segs_meta_steer = find_segments_from_meta(df_v2r, tcol_v2r, 'steer')
    segs_meta_long  = find_segments_from_meta(df_v2r, tcol_v2r, 'long')

    # 辅助：自动段
    def detect_segments_from_u_local(u):
        return detect_segments_from_u(t_grid, u, fs, dU_thresh=args.min_step_amp)

    segs_auto_steer = detect_segments_from_u_local(u_steer)
    segs_auto_long  = detect_segments_from_u_local(u_speed)

    def merge_and_filter(segs_meta, segs_auto, channel):
        segs = []
        for s in segs_meta: segs.append(s)
        for s in segs_auto:
            s2 = dict(s); s2['channel'] = channel; segs.append(s2)
        # 去重
        segs = sorted(segs, key=lambda s: (s['t_begin'], s['t_end']))
        out = []
        last_tb = -1e9
        for s in segs:
            if s['t_begin'] - last_tb < 0.2 and len(out) > 0:
                if s['t_end'] > out[-1]['t_end']:
                    out[-1]['t_end'] = s['t_end']
                    out[-1]['meta'] = (out[-1].get('meta','') + '|' + s.get('meta','')).strip('|')
                    out[-1]['src'] = (out[-1].get('src','') + '+' + s.get('src','')).strip('+')
                continue
            out.append(dict(s))
            last_tb = s['t_begin']
        # 长度过滤
        fout = []
        for s in out:
            if s['t_end'] <= s['t_begin']: continue
            if s['t_end'] - s['t_begin'] < args.min_seg_len: continue
            if s['t_end'] < t_grid[0] or s['t_begin'] > t_grid[-1]: continue
            fout.append(s)
        return fout

    segs_steer = merge_and_filter(segs_meta_steer, segs_auto_steer, 'steer')
    segs_long  = merge_and_filter(segs_meta_long,  segs_auto_long,  'long')
    print(f"Using segments: steer={len(segs_steer)}, long={len(segs_long)}")

    # 是否跳过正弦等非阶跃段（基于 meta plan）
    def likely_step(meta: str, channel: str) -> bool:
        if not isinstance(meta, str): return True
        return not ('sine' in meta or 'sweep' in meta)

    results = {'steer': {'segments': [], 'L': [], 'T': [], 'K': [], 'rmse': [], 'r2': []},
               'long':  {'segments': [], 'L': [], 'T': [], 'K': [], 'rmse': [], 'r2': []}}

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

            du = np.diff(u_seg, prepend=u_seg[0])
            idx = int(np.argmax(np.abs(du)))
            u0, u1 = robust_step_levels(t_seg, u_seg, idx, fs)
            dU = abs(u1 - u0)
            if dU < args.min_step_amp:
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

    with open(os.path.join(args.outdir, 'fit_summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)
    for ch in ['steer','long']:
        pd.DataFrame(results[ch]['segments']).to_csv(os.path.join(args.outdir, f'{ch}_segments.csv'), index=False)
    print("Done. Summary saved to", os.path.join(args.outdir, 'fit_summary.json'))
    print(json.dumps(summary, indent=2))

if __name__ == '__main__':
    main()