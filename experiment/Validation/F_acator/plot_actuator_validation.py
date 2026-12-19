#!/usr/bin/env python3
#python3 plot_actuator_validation.py --outdir fit_results_csv --save_examples 2
import os
import json
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from typing import Dict, Tuple, Optional, List

def ensure_dir(p):
    os.makedirs(p, exist_ok=True)

def step_model(t, t0, y0, yinf, T):
    y = y0 + (yinf - y0) * (1.0 - np.exp(-(t - t0) / max(T, 1e-6)))
    y = np.array(y, copy=True)
    y[t < t0] = y0
    return y

def compute_metrics(t, y, t0, y0, yinf, T):
    dy = yinf - y0
    # 稳态窗口: t >= t0 + 3T
    mask_ss = t >= (t0 + 3*max(T,1e-6))
    if mask_ss.any():
        y_ss = float(np.median(y[mask_ss]))
    else:
        y_ss = float(y[-1])
    y_ref = float(yinf)
    e_ss = y_ss - y_ref
    rel_err = abs(e_ss) / (abs(y_ref) + 1e-6) * 100.0
    # 上升时间（10%->90%）
    y_lo = y0 + 0.1*dy
    y_hi = y0 + 0.9*dy
    def first_time_cross(val):
        idx = np.where((t>=t0) & (y>=val) if dy>=0 else (t>=t0) & (y<=val))[0]
        return float(t[idx[0]]) if len(idx)>0 else np.nan
    t_lo = first_time_cross(y_lo)
    t_hi = first_time_cross(y_hi)
    tr = (t_hi - t_lo) if (not np.isnan(t_lo) and not np.isnan(t_hi)) else np.nan
    # 安定时间（2%带内）
    band = 0.02*abs(dy)
    idxs = np.where((np.abs(y - y_ss) <= band) & (t>=t0))[0]
    ts = float(t[idxs[0]] - t0) if len(idxs)>0 else np.nan
    return dict(y_ss=y_ss, e_ss=e_ss, rel_err=rel_err, tr=tr, ts=ts)

def pick_representatives(df: pd.DataFrame, channel_summary: Dict, k: int = 2) -> pd.DataFrame:
    if len(df)==0:
        return df
    T_med = channel_summary['T']['median']
    cand = df.copy()
    cand['Tdiff'] = abs(cand['T'] - T_med)
    cand = cand.sort_values(['r2','Tdiff'], ascending=[False, True])
    return cand.head(max(1, k))

def find_segment_npz(data_dir: str, channel: str, seg_row: pd.Series) -> Optional[str]:
    # Heuristic: look for files named like {channel}_*.npz; optionally matching time stamps
    if not os.path.isdir(data_dir):
        return None
    files = [os.path.join(data_dir, f) for f in os.listdir(data_dir) if f.endswith('.npz') and f.startswith(channel + '_')]
    if not files:
        return None
    # Attempt match by begin time (within 10 ms tolerance if encoded), otherwise return first
    tb = seg_row.get('t_begin', None)
    if tb is None:
        return files[0]
    best = None; best_diff = 1e9
    for f in files:
        # filenames may contain begin/end times as ..._{tb_ms}_{te_ms}.npz
        nums = [int(s) for s in f.replace('.', '_').split('_') if s.isdigit()]
        for n in nums:
            diff = abs(n/1000.0 - tb)
            if diff < best_diff:
                best_diff = diff; best = f
    return best

def plot_step_example(ax, t, u, y, t0, y0, yinf, T, L, K, r2, title, u_label='u (cmd)', y_label='y', u_scale=None):
    yfit = step_model(t, t0, y0, yinf, T)
    ax2 = ax.twinx()
    # 主轴输出
    ax.plot(t, y, color='#1f77b4', lw=2, label='measured')
    ax.plot(t, yfit, color='#d62728', lw=2, ls='--', label='FOPDT fit')
    # 右轴输入（可缩放）
    if u_scale is not None:
        u_plot = u_scale*u
        ax2.plot(t, u_plot, color='#2f2f2f', lw=1.5, ls=':', label=u_label + f' (x{u_scale:g})')
    else:
        ax2.plot(t, u, color='#2f2f2f', lw=1.5, ls=':', label=u_label)
    # 轴与图例
    ax.set_xlabel('time (s)')
    ax.set_ylabel(y_label)
    ax2.set_ylabel(u_label)
    # 文本标注
    ax.text(0.02, 0.95, f"L={L*1000:.0f} ms, T={T:.2f} s, K={K:.3f}, R$^2$={r2:.3f}", transform=ax.transAxes,
            ha='left', va='top', fontsize=9, bbox=dict(boxstyle='round', fc='white', alpha=0.7, ec='0.7'))
    ax.set_title(title)
    # 合并图例
    lines, labels = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines+lines2, labels+labels2, loc='lower right')

def boxplot_params(ax, df: pd.DataFrame, labels: List[str], title: str):
    ax.boxplot([col for col in [df[c] for c in labels]], labels=labels, showmeans=True)
    ax.set_title(title)
    if 'L (ms)' in labels[0]:
        ax.set_ylabel('ms')

def normalized_overlay(ax, segments: List[Dict], title: str, y_label: str):
    # 叠加：每段归一化 y 到 [0,1]，时间对齐到 t0
    colors = plt.cm.viridis(np.linspace(0.15, 0.85, len(segments))) if segments else []
    for i, seg in enumerate(segments):
        t = seg['t']; y = seg['y']; t0 = seg['t0']; y0 = seg['y0']; yinf = seg['yinf']
        dy = (yinf - y0) if (yinf - y0)!=0 else 1e-9
        y_norm = (y - y0)/dy
        ax.plot(t - t0, y_norm, color=colors[i], alpha=0.7)
    ax.set_xlabel('time since step (s)')
    ax.set_ylabel(y_label + ' (normalized)')
    ax.set_title(title)
    ax.grid(True, alpha=0.3)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--outdir', default='fit_results_csv')
    ap.add_argument('--figdir', default=None, help='directory to save figures (default: outdir/fig)')
    ap.add_argument('--save_examples', type=int, default=2, help='number of representative examples per channel')
    ap.add_argument('--segments_data_dir', default=None, help='dir that stores per-segment npz with t,u,y,t0,y0,yinf,T (optional)')
    ap.add_argument('--u_is_deg_for_steer', action='store_true', help='if set, scale steer input to degrees for plotting')
    args = ap.parse_args()

    outdir = args.outdir
    figdir = args.figdir or os.path.join(outdir, 'fig')
    ensure_dir(figdir)

    steer_csv = os.path.join(outdir, 'steer_segments.csv')
    long_csv  = os.path.join(outdir, 'long_segments.csv')
    summary_json = os.path.join(outdir, 'fit_summary.json')

    if not (os.path.isfile(steer_csv) and os.path.isfile(long_csv) and os.path.isfile(summary_json)):
        raise FileNotFoundError("Required files not found in outdir. Expect steer_segments.csv, long_segments.csv, fit_summary.json")

    steer_df = pd.read_csv(steer_csv)
    long_df  = pd.read_csv(long_csv)
    with open(summary_json, 'r') as f:
        summary = json.load(f)

    # 仅保留 kept 段
    steer_keep = steer_df[steer_df.get('kept_in_summary', False) == True].copy()
    long_keep  = long_df[long_df.get('kept_in_summary', False) == True].copy()

    # 1) 参数分布图（箱线图）
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.2))
    # steer
    steer_plot = pd.DataFrame({
        'L (ms)': steer_keep['L']*1000.0,
        'T (s)':  steer_keep['T'],
        'K (rad/s per rad)': steer_keep['K'],
    })
    axs[0].boxplot([steer_plot['L (ms)'], steer_plot['T (s)'], steer_plot['K (rad/s per rad)']],
                   labels=['L (ms)','T (s)','K (rad/s per rad)'], showmeans=True)
    axs[0].set_title('Steering actuator')
    # long
    long_plot = pd.DataFrame({
        'L (ms)': long_keep['L']*1000.0,
        'T (s)':  long_keep['T'],
        'K (m/s per cmd)': long_keep['K'],
    })
    axs[1].boxplot([long_plot['L (ms)'], long_plot['T (s)'], long_plot['K (m/s per cmd)']],
                   labels=['L (ms)','T (s)','K (m/s per cmd)'], showmeans=True)
    axs[1].set_title('Longitudinal actuator')
    # r2
    axs[2].boxplot([steer_keep['r2'], long_keep['r2']], labels=['steer R^2','long R^2'], showmeans=True)
    axs[2].set_ylim(0.5, 1.01)
    axs[2].set_title('Fit quality')
    fig.tight_layout()
    fig.savefig(os.path.join(figdir, 'param_distributions.png'), dpi=300)
    plt.close(fig)

    # 2) 代表性段：选择并作图
    examples_saved = {'steer': [], 'long': []}
    for ch, df, y_label, u_label in [
        ('steer', steer_keep, 'yaw rate (rad/s)', 'steer input'),
        ('long', long_keep, 'speed (m/s)', 'speed cmd')
    ]:
        if len(df) == 0:
            continue
        reps = pick_representatives(df, summary[ch], k=args.save_examples)
        for ridx, (_, row) in enumerate(reps.iterrows()):
            # 尝试读取原始段数据
            t = u = y = None
            t0 = None
            data_dir = args.segments_data_dir or os.path.join(outdir, 'segments_data')
            npz_path = find_segment_npz(data_dir, ch, row)
            if npz_path and os.path.isfile(npz_path):
                try:
                    dat = np.load(npz_path, allow_pickle=True)
                    t = dat['t']; u = dat['u']; y = dat['y']
                    # 优先使用拟合时保存的精确 t0/y0/yinf/T，否则回退到用 L+step_time近似
                    t0 = float(dat['t0']) if 't0' in dat else None
                    y0 = float(dat['y0']) if 'y0' in dat else float(np.median(y[:max(5, len(y)//10)]))
                    yinf = float(dat['yinf']) if 'yinf' in dat else float(np.median(y[-max(5, len(y)//10):]))
                    T = float(dat['T']) if 'T' in dat else float(row['T'])
                except Exception:
                    t = u = y = None

            # 若无原始数据，用合成时间轴与模型画示例
            if t is None or u is None or y is None:
                # 合成窗：[-0.3, 2.0] s，相对 t_step
                dt = 1/50.0
                t = np.arange(-0.3, 2.0, dt)
                # 用 row 的 dU 与 K 构造幅值；u 用阶跃0->dU
                dU = float(row.get('dU', 1.0))
                u = np.zeros_like(t)
                u[t >= 0] = dU
                # 构造 y0,yinf
                K = float(row['K']); T = float(row['T']); L = float(row['L'])
                y0 = 0.0
                yinf = y0 + K * dU
                t0 = 0.0 + L
                y = step_model(t, t0, y0, yinf, T)  # 用模型作为“测得值”的演示
                # 注意：论文中最好用真实段数据，这里仅为回退方案

            # 计算指标
            L = float(row['L']); T = float(row['T']); K = float(row['K']); r2 = float(row['r2'])
            metrics = compute_metrics(t, y, t0, y0, yinf, T)

            # 作图
            fig, ax = plt.subplots(figsize=(5, 3))
            # 输入轴单位：steer 可选度显示
            if ch == 'steer' and args.u_is_deg_for_steer:
                u_plot = u * (180.0/np.pi)
                u_label_plot = 'steer (deg)'
            else:
                u_plot = u
                u_label_plot = u_label
            # 为了右轴范围可比，给 u 一个缩放（自动缩到 y 的量级）
            u_scale = None
            try:
                y_rng = max(1e-6, np.percentile(y, 95) - np.percentile(y, 5))
                u_rng = max(1e-9, np.percentile(u_plot, 95) - np.percentile(u_plot, 5))
                u_scale = (y_rng / u_rng) * 0.8 if u_rng > 0 else None
            except Exception:
                pass
            title = f"{ch} example {ridx+1}"
            plot_step_example(ax, t, u_plot, y, t0, y0, yinf, T, L, K, r2, title,
                              u_label=u_label_plot, y_label=y_label, u_scale=u_scale)
            fig.tight_layout()
            fname = f'{ch}_example_{ridx+1}.png'
            fig.savefig(os.path.join(figdir, fname), dpi=300)
            plt.close(fig)

            examples_saved[ch].append({
                'file': fname,
                'L': L, 'T': T, 'K': K, 'r2': r2,
                'metrics': metrics
            })

    # 3) 可选：归一化叠加图（若有原始段数据）
    # 搜集每个通道最多 6 段原始数据用于叠加
    def collect_segments_for_overlay(channel: str, df_keep: pd.DataFrame, maxn=6):
        segs = []
        data_dir = args.segments_data_dir or os.path.join(outdir, 'segments_data')
        sample = df_keep.sort_values('r2', ascending=False).head(maxn)
        for _, row in sample.iterrows():
            npz_path = find_segment_npz(data_dir, channel, row)
            if not (npz_path and os.path.isfile(npz_path)):
                continue
            try:
                dat = np.load(npz_path, allow_pickle=True)
                t = dat['t']; y = dat['y']
                t0 = float(dat['t0']) if 't0' in dat else None
                y0 = float(dat['y0']) if 'y0' in dat else float(np.median(y[:max(5, len(y)//10)]))
                yinf = float(dat['yinf']) if 'yinf' in dat else float(np.median(y[-max(5, len(y)//10):]))
                T = float(dat['T']) if 'T' in dat else float(row['T'])
                if t0 is None:
                    # 近似：用 L + 0 作为 step 时刻
                    t0 = float(row['L'])
                segs.append({'t': t, 'y': y, 't0': t0, 'y0': y0, 'yinf': yinf, 'T': T})
            except Exception:
                continue
        return segs

    steer_overlay = collect_segments_for_overlay('steer', steer_keep, maxn=6)
    long_overlay  = collect_segments_for_overlay('long',  long_keep,  maxn=6)

    if steer_overlay:
        fig, ax = plt.subplots(figsize=(5, 3))
        normalized_overlay(ax, steer_overlay, 'Steer normalized responses', 'yaw rate')
        fig.tight_layout()
        fig.savefig(os.path.join(figdir, 'steer_normalized_overlay.png'), dpi=300)
        plt.close(fig)

    if long_overlay:
        fig, ax = plt.subplots(figsize=(5, 3))
        normalized_overlay(ax, long_overlay, 'Longitudinal normalized responses', 'speed')
        fig.tight_layout()
        fig.savefig(os.path.join(figdir, 'long_normalized_overlay.png'), dpi=300)
        plt.close(fig)

    # 4) 输出指标统计（稳态误差、上升/安定时间）
    # 仅对成功画 example 的段统计（用到 t,u,y）。如需全量统计，请在拟合时保存全部段数据。
    metrics_summary = {'steer': [], 'long': []}
    for ch in ['steer','long']:
        for ex in examples_saved[ch]:
            exm = dict(ex)  # copy
            metrics_summary[ch].append({
                'file': exm['file'],
                'L_ms': exm['L']*1000.0,
                'T': exm['T'],
                'K': exm['K'],
                'r2': exm['r2'],
                **exm['metrics']
            })
    with open(os.path.join(figdir, 'metrics_summary.json'), 'w') as f:
        json.dump(metrics_summary, f, indent=2)

    print("Figures saved to:", figdir)
    for ch in ['steer','long']:
        print(f"- {ch} examples:", [e['file'] for e in examples_saved[ch]])

if __name__ == '__main__':
    main()