#!/usr/bin/env python3
#!/usr/bin/env python3
import argparse
import glob
import json
import os
import re

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter, butter, filtfilt
from scipy.optimize import curve_fit
import matplotlib.pyplot as plt

def unwrap_angle(rad):
    return np.unwrap(rad)

def adaptive_sg_window(fs: float, span_sec: float = 0.25, poly: int = 3, min_len: int = 7) -> tuple[int,int]:
    """
    根据采样频率自适应选择 Savitzky–Golay 窗口长度（奇数）。
    span_sec: 期望平滑时间窗（秒）
    返回 (window_length, polyorder)
    """
    wl = max(min_len, int(round(span_sec * fs)))
    wl = wl + 1 if wl % 2 == 0 else wl  # odd
    wl = max(wl, poly + 2 | 1)          # ensure > poly and odd
    return wl, poly

def lowpass_butter(x, fs, fc, order=2):
    if fc is None or fc <= 0 or fc >= fs/2.0:
        return x
    b, a = butter(order, fc/(fs/2.0), btype='low')
    return filtfilt(b, a, x, method="gust")

def compute_derivatives(t, x, fs=None, sg_span_sec=0.25, sg_poly=3):
    """
    先用 SG 滤波平滑，再用梯度求导。fs 可选（用于自适应窗口）。
    """
    if fs is None:
        # 从平均 dt 估计 fs
        dt = np.diff(t)
        fs = 1.0 / max(np.median(dt), 1e-3)
    wl, poly = adaptive_sg_window(fs, span_sec=sg_span_sec, poly=sg_poly)
    if len(x) < max(wl, 7):
        dt = np.gradient(t)
        dx = np.gradient(x) / dt
        return x, dx
    xs = savgol_filter(x, window_length=wl, polyorder=poly)
    dt = np.gradient(t)
    dx = np.gradient(xs) / dt
    return xs, dx

def step_model(t, t0, y0, yinf, T):
    y = y0 + (yinf - y0) * (1.0 - np.exp(-(t - t0) / max(T, 1e-6)))
    y[t < t0] = y0
    return y

def estimate_delay_by_xcorr(t, u, y, fs, max_delay=0.8):
    """
    用互相关粗估滞后 L（y 相对 u 的滞后，秒）。
    正常车辆响应 y 会落后 u，返回 L >= 0。
    """
    # 去均值，避免 DC 分量影响
    u0 = u - np.mean(u)
    y0 = y - np.mean(y)
    n = len(u0)
    if n < 10:
        return 0.0
    # 限制最大滞后到 +/- max_delay
    max_lag = int(max_delay * fs)
    # 互相关（full），但只寻找正滞后方向的峰值（y 滞后 u）
    corr = np.correlate(y0, u0, mode='full')
    lags = np.arange(-n + 1, n)
    # 只考虑 [0, max_lag] 的滞后
    m = (lags >= 0) & (lags <= max_lag)
    if not np.any(m):
        return 0.0
    k = np.argmax(corr[m])
    lag_samp = lags[m][k]
    return lag_samp / fs

def fit_fopdt_segment(t, u, y, u0, u1, fs, L_guess=None, L_range=0.3):
    """
    在 L_guess 附近窄范围网格（或默认 [0,0.5]）搜索纯滞后 L，并拟合 FOPDT。
    """
    if L_guess is None:
        L_candidates = np.linspace(0.0, 0.5, 26)
    else:
        L_low = max(0.0, L_guess - L_range/2)
        L_high = L_guess + L_range/2
        L_candidates = np.linspace(L_low, L_high, 21)

    # 阶跃时间用 u 的最大导数位置
    du = np.diff(u)
    idx = np.argmax(np.abs(du)) if len(du) > 0 else 0
    t_step = t[idx] if idx < len(t) else t[0]

    best_L, best_err, best_params = 0.0, 1e18, None
    for Lcand in L_candidates:
        t0_guess = t_step + Lcand
        # 以 t0 附近的短窗估计 y0
        m_pre = (t < t0_guess) & (t > t0_guess - 0.15)
        y0_guess = np.mean(y[m_pre]) if np.any(m_pre) else y[0]
        dy_guess = (u1 - u0)
        yinf_guess = y0_guess + dy_guess  # 先假设单位增益
        T_guess = 0.20

        def f_model(tt, y0p, yinfp, Tp):
            return step_model(tt, t0_guess, y0p, yinfp, Tp)

        try:
            popt, _ = curve_fit(f_model, t, y, p0=[y0_guess, yinf_guess, T_guess], maxfev=4000)
            yfit = f_model(t, *popt)
            rmse = np.sqrt(np.mean((y - yfit)**2))
            if rmse < best_err:
                best_err = rmse
                best_L = Lcand
                best_params = (t0_guess, *popt)
        except Exception:
            continue

    if best_params is None:
        raise RuntimeError("FOPDT fit failed for all L candidates.")

    t0_opt, y0_opt, yinf_opt, T_opt = best_params
    du = (u1 - u0) if (u1 - u0) != 0 else 1e-6
    K_opt = (yinf_opt - y0_opt) / du

    yfit = step_model(t, t0_opt, y0_opt, yinf_opt, T_opt)
    ss_res = np.sum((y - yfit)**2)
    ss_tot = np.sum((y - np.mean(y))**2) + 1e-12
    r2 = 1.0 - ss_res / ss_tot
    rmse = np.sqrt(np.mean((y - yfit)**2))

    return dict(L=best_L, T=T_opt, K=K_opt, rmse=rmse, r2=r2, n=len(t)), (t0_opt, y0_opt, yinf_opt)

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

def load_v2r_csv(csv_path):
    df = pd.read_csv(csv_path)
    if 'ros_time' not in df.columns or df['ros_time'].isna().all():
        raise RuntimeError("V2R CSV lacks valid ros_time. Ensure /clock anchor is set and ros_time is logged.")
    # 填齐需要的列
    for col in ['steering_angle','speed','event_type','channel','meta']:
        if col not in df.columns:
            df[col] = ''
    return df

def load_gts_csv(gts_csv_path):
    df = pd.read_csv(gts_csv_path)
    required = ['ros_time','x','y','z','qx','qy','qz','qw','yaw']
    for c in required:
        if c not in df.columns:
            raise RuntimeError(f"GTS CSV missing column: {c}")
    df = df.sort_values('ros_time')
    t = df['ros_time'].to_numpy(dtype=float)
    yaw = df['yaw'].to_numpy(dtype=float)
    yaw = unwrap_angle(yaw)
    # 速度用位置导数更稳健的话，可以在这里按需计算；此处沿用外部生成的 v 可选
    return dict(t=t, yaw=yaw, df=df)

def build_inputs_from_v2r(df, t_grid):
    """
    用零阶保持构造输入 u_steer/u_speed。沿用你的思路并处理边界。
    """
    df_cmd = df[df['event_type'].isin(['CMD_SENT','V2R_DEQUEUED_SEND'])].copy().sort_values('ros_time')
    u_steer = np.zeros_like(t_grid)
    u_speed = np.zeros_like(t_grid)
    if len(df_cmd) == 0:
        return u_steer, u_speed

    times = df_cmd['ros_time'].to_numpy(dtype=float)
    us = df_cmd['steering_angle'].fillna(0.0).to_numpy(dtype=float)
    vs = df_cmd['speed'].fillna(0.0).to_numpy(dtype=float)
    idx_cmd = np.searchsorted(t_grid, times, side='left')
    last_i = 0
    last_u = 0.0
    last_v = 0.0
    for i, gi in enumerate(idx_cmd):
        gi = int(gi)
        if gi >= len(t_grid):
            break
        if gi > last_i:
            u_steer[last_i:gi] = last_u
            u_speed[last_i:gi] = last_v
        last_i = gi
        last_u = float(us[i])
        last_v = float(vs[i])
    u_steer[last_i:] = last_u
    u_speed[last_i:] = last_v
    return u_steer, u_speed

def resample_outputs(gts, t_grid, fs, lowpass_fc=None):
    yaw = np.interp(t_grid, gts['t'], gts['yaw'])
    # 可选低通（对 yaw 再导数前平滑）
    yaw = lowpass_butter(yaw, fs=fs, fc=lowpass_fc, order=2) if lowpass_fc else yaw
    # 导数得到 r
    _, r = compute_derivatives(t_grid, yaw, fs=fs, sg_span_sec=0.25, sg_poly=3)
    # 若需要纵向速度，可在外部提供 v 列并插值；这里示例从 GTS df 推导 v（可选）
    if 'x' in gts['df'].columns and 'y' in gts['df'].columns:
        tx = gts['df']['ros_time'].to_numpy(dtype=float)
        x = gts['df']['x'].to_numpy(dtype=float)
        y = gts['df']['y'].to_numpy(dtype=float)
        xg = np.interp(t_grid, tx, x)
        yg = np.interp(t_grid, tx, y)
        # 对位置低通后求导更稳健
        xg = lowpass_butter(xg, fs=fs, fc=lowpass_fc, order=2) if lowpass_fc else xg
        yg = lowpass_butter(yg, fs=fs, fc=lowpass_fc, order=2) if lowpass_fc else yg
        _, vx = compute_derivatives(t_grid, xg, fs=fs)
        _, vy = compute_derivatives(t_grid, yg, fs=fs)
        v = np.sqrt(vx**2 + vy**2)
    else:
        v = None
    return dict(r=r, v=v)

def find_segments_from_meta(df, channel):
    segs = []
    begins = df[(df['event_type'] == 'TEST_SEG_BEGIN') & (df['channel'] == channel)].sort_values('ros_time')
    ends   = df[(df['event_type'] == 'TEST_SEG_END')   & (df['channel'] == channel)].sort_values('ros_time')
    j = 0
    for i in range(len(begins)):
        tb = float(begins.iloc[i]['ros_time'])
        meta = str(begins.iloc[i]['meta'])
        while j < len(ends) and float(ends.iloc[j]['ros_time']) <= tb:
            j += 1
        if j >= len(ends):
            break
        te = float(ends.iloc[j]['ros_time'])
        segs.append({'t_begin': tb, 't_end': te, 'meta': meta, 'channel': channel})
        j += 1
    return segs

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
    ap.add_argument('--gts_csv', required=True, help='GTS pose CSV file recorded by gts_record_to_csv.py')
    ap.add_argument('--v2r_csv', required=False, help='V2R transceiver_latency_*.csv; if omitted, auto-pick latest in logs/')
    ap.add_argument('--outdir', default='fit_results_csv', help='output directory')
    ap.add_argument('--plot', action='store_true', help='save diagnostic plots')
    ap.add_argument('--fs', type=float, default=50.0, help='resample frequency (Hz)')
    ap.add_argument('--lowpass_fc', type=float, default=1.0, help='optional lowpass cutoff (Hz) for outputs; 0/None to disable')
    ap.add_argument('--min_step_amp', type=float, default=1e-3, help='minimum input step amplitude to consider (units of u)')
    ap.add_argument('--min_seg_len', type=float, default=1.5, help='minimum segment duration (s)')
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    # 1) load V2R CSV
    csv_path = args.v2r_csv
    if not csv_path:
        cand = sorted(glob.glob('logs/transceiver_latency_*.csv'))
        if not cand:
            raise RuntimeError("No transceiver_latency_*.csv found in logs/. Specify --v2r_csv.")
        csv_path = cand[-1]
    df = load_v2r_csv(csv_path)
    print(f"Loaded V2R CSV: {csv_path}, rows={len(df)}")

    # 2) load GTS CSV
    gts = load_gts_csv(args.gts_csv)
    print(f"Loaded GTS CSV: {args.gts_csv}, samples={len(gts['t'])}")
    print("V2R ros_time range:", df['ros_time'].min(), df['ros_time'].max())
    print("GTS ros_time range:", gts['t'].min(), gts['t'].max())
    print("Event types:", df['event_type'].unique()[:20])
    print("Channels:", df['channel'].unique()[:20])
    segs_steer = find_segments_from_meta(df, 'steer')
    segs_long = find_segments_from_meta(df, 'long')
    print("Found segs steer/long:", len(segs_steer), len(segs_long))
    if segs_steer: print("Example steer seg:", segs_steer[0])
    if segs_long: print("Example long seg:", segs_long[0])

    # 3) unify time window
    t_min = max(df['ros_time'].min(), gts['t'].min())
    t_max = min(df['ros_time'].max(), gts['t'].max())
    if t_max <= t_min:
        raise RuntimeError("No overlapping time between V2R CSV and GTS CSV.")
    fs = args.fs
    t_grid = np.arange(t_min, t_max, 1.0/fs)

    # 4) inputs (ZOH)
    u_steer, u_speed = build_inputs_from_v2r(df, t_grid)

    # 5) outputs
    outs = resample_outputs(gts, t_grid, fs=fs, lowpass_fc=(args.lowpass_fc if args.lowpass_fc and args.lowpass_fc > 0 else None))
    r = outs['r']
    v = outs['v'] if outs['v'] is not None else np.interp(t_grid, gts['t'], np.zeros_like(gts['t']))  # fallback

    results = {
        'steer': {'segments': [], 'L': [], 'T': [], 'K': [], 'rmse': [], 'r2': []},
        'long':  {'segments': [], 'L': [], 'T': [], 'K': [], 'rmse': [], 'r2': []}
    }

    def process_channel(channel, ysig, usig, yname):
        segs = find_segments_from_meta(df, channel)
        print(f"Found {len(segs)} segments for channel={channel}")
        for seg in segs:
            tb, te = seg['t_begin'], seg['t_end']
            meta = seg['meta']
            meta_kv = parse_meta(meta)
            # 跳过扫频段
            if meta_kv.get('plan','') == 'steer_sine':
                continue
            # 段遮罩与时长
            m = (t_grid >= tb) & (t_grid <= te)
            if np.sum(m) < int(args.min_seg_len * fs):
                continue
            t_seg = t_grid[m]
            u_seg = usig[m]
            y_seg = ysig[m]

            # 阶跃幅值检查
            u0 = float(np.median(u_seg[:max(3, len(u_seg)//10)]))
            u1 = float(np.median(u_seg[-max(3, len(u_seg)//10):]))
            if np.abs(u1 - u0) < args.min_step_amp:
                continue

            # 互相关粗估滞后
            try:
                L0 = estimate_delay_by_xcorr(t_seg, u_seg, y_seg, fs=fs, max_delay=0.8)
            except Exception:
                L0 = None

            try:
                fit, model_params = fit_fopdt_segment(t_seg, u_seg, y_seg, u0, u1, fs=fs, L_guess=L0, L_range=0.3)
                results[channel]['segments'].append({
                    'meta': meta,
                    'L': fit['L'], 'T': fit['T'], 'K': fit['K'],
                    'rmse': fit['rmse'], 'r2': fit['r2'], 'n': fit['n'],
                    'u0': u0, 'u1': u1, 'L0_xcorr': L0
                })
                for k in ['L','T','K','rmse','r2']:
                    results[channel][k].append(fit[k])

                if args.plot:
                    y0 = model_params[1]; yinf = model_params[2]
                    yfit = step_model(t_seg, model_params[0], y0, yinf, fit['T'])
                    plt.figure(figsize=(9,4))
                    plt.title(f"{channel} FOPDT fit ({yname})\n{meta}")
                    plt.plot(t_seg, y_seg, 'b-', label=f'y({yname})')
                    plt.plot(t_seg, yfit, 'r--', label='fit')
                    plt.plot(t_seg, u_seg, 'k:', label='u (input)')
                    plt.xlabel('time (s)')
                    plt.legend()
                    fname = re.sub(r'[^a-zA-Z0-9_]+','_', meta)[:120]
                    plt.tight_layout()
                    plt.savefig(os.path.join(args.outdir, f"{channel}_fit_{fname}.png"))
                    plt.close()
            except Exception as e:
                print(f"Fit failed for segment: {meta}: {e}")

    # steer 用 r（yaw rate），long 用 v（速度）
    process_channel('steer', r, u_steer, yname='yaw_rate')
    process_channel('long', v, u_speed, yname='speed')

    # summary
    summary = {}
    for ch in ['steer','long']:
        summary[ch] = {
            'L': summarize_params(results[ch]['L']),
            'T': summarize_params(results[ch]['T']),
            'K': summarize_params(results[ch]['K']),
            'rmse': summarize_params(results[ch]['rmse']),
            'r2': summarize_params(results[ch]['r2']),
            'n_segments': len(results[ch]['segments'])
        }

    with open(os.path.join(args.outdir, 'fit_summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)
    for ch in ['steer','long']:
        pd.DataFrame(results[ch]['segments']).to_csv(os.path.join(args.outdir, f'{ch}_segments.csv'), index=False)

    print("Done. Summary saved to", os.path.join(args.outdir, 'fit_summary.json'))
    print(json.dumps(summary, indent=2))

if __name__ == '__main__':
    main()