#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# transceiver_latency_analyzer.py (V2R-focused, paper-ready)
# Visual + quantitative analysis for V2R latency, with auditability and closure tests.
# Input CSV from EnhancedTimingLogger with columns:
# event_type,sequence_id,pc_time,wall_time,ros_time,arduino_time,
# delay_ms,e2e_latency_ms,serial_latency_ms,nrf_latency_us,
# steering_angle,speed,trumpet_on
#python3 transceiver_latency_analyzer.py ./logs/transceiver_latency_20250820_193054.csv 
#
# Copyright (c) 2025
# License: MIT

import argparse
import os
import sys
import json
import platform
from datetime import datetime
import base64
from io import BytesIO

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

VERSION = "paper-v2r-2025-09-03"


# -------------------- Utilities --------------------

def load_csv(path):
    df = pd.read_csv(path)
    if 'event_type' in df.columns:
        df = df[df['event_type'].astype(str) != '#meta'].copy()
    for c in ['event_type', 'trumpet_on']:
        if c in df.columns:
            df[c] = df[c].astype(str)
    num_cols = [
        'sequence_id', 'pc_time', 'wall_time', 'ros_time', 'arduino_time',
        'delay_ms', 'nrf_latency_us', 'steering_angle', 'speed',
        'e2e_latency_ms', 'serial_latency_ms'
    ]
    for c in num_cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors='coerce')
    return df


def _bool_from_str(x):
    if pd.isna(x):
        return False
    xs = str(x).strip().lower()
    if xs in ['true', '1', 'yes', 'y', 'on']:
        return True
    if xs in ['false', '0', 'no', 'n', 'off', '']:
        return False
    try:
        return bool(int(xs))
    except Exception:
        return False


def derive_time_offset(df):
    # single monotonic-like domain preference
    for c in ['pc_time', 'ros_time', 'wall_time']:
        if c in df.columns and df[c].notna().any():
            base = df[c].min()
            return df[c] - base, c
    return pd.Series(np.arange(len(df)), index=df.index, dtype=float), None


def apply_warmup_cut(df, warmup_sec=0.0):
    if warmup_sec <= 0:
        return df.copy()
    df2 = df.copy()
    df2['time_offset_s'], _ = derive_time_offset(df2)
    return df2[df2['time_offset_s'] >= warmup_sec].copy()


def build_wide_table(df, serial_oneway_factor=0.5, warmup_sec=0.0):
    df_recv = df[df['event_type'] == 'CMD_RECEIVED'].copy()
    must = [c for c in ['sequence_id', 'e2e_latency_ms'] if c in df_recv.columns]
    if must:
        df_recv = df_recv.dropna(subset=must)

    # Base V2R and components
    df_recv['v2r_latency_ms'] = df_recv.get('e2e_latency_ms')
    df_recv['nrf_ms'] = df_recv['nrf_latency_us'] / 1000.0 if 'nrf_latency_us' in df_recv.columns else np.nan
    if 'serial_latency_ms' in df_recv.columns:
        df_recv['serial_1way_ms'] = df_recv['serial_latency_ms'] * float(serial_oneway_factor)
    else:
        df_recv['serial_1way_ms'] = np.nan

    # Derived
    df_recv['one_way_ms_est'] = df_recv['v2r_latency_ms'] / 2.0
    # "Other" overhead (v2r - (wireless + serial_1way)); may include scheduler/driver/OS
    df_recv['comm_overhead_ms'] = df_recv['v2r_latency_ms'] - (df_recv['nrf_ms'] + df_recv['serial_1way_ms'])

    if 'trumpet_on' in df_recv.columns:
        df_recv['trumpet_on_bool'] = df_recv['trumpet_on'].apply(_bool_from_str)
    else:
        df_recv['trumpet_on_bool'] = False

    df_recv['time_offset_s'], src_col = derive_time_offset(df_recv)
    if src_col is not None:
        df_recv = df_recv.sort_values(src_col).reset_index(drop=True)
    elif 'sequence_id' in df_recv.columns:
        df_recv = df_recv.sort_values('sequence_id').reset_index(drop=True)

    # jitter = absolute first difference of V2R
    df_recv['v2r_diff_ms'] = df_recv['v2r_latency_ms'].diff().abs()

    # Warmup cut (steady-state window)
    df_recv = apply_warmup_cut(df_recv, warmup_sec=warmup_sec)
    return df_recv


def describe_metric(series, clamp_01=False):
    s = series.dropna().astype(float)
    if clamp_01:
        s = s.clip(0.0, 1.0)
    if len(s) == 0:
        return None
    return {
        'count': int(len(s)),
        'mean': float(s.mean()),
        'median': float(s.median()),
        'std': float(s.std(ddof=1)) if len(s) > 1 else 0.0,
        'min': float(s.min()),
        'p90': float(s.quantile(0.90)),
        'p95': float(s.quantile(0.95)),
        'p99': float(s.quantile(0.99)),
        'max': float(s.max())
    }


def compute_statistics(df_raw, dfw):
    # global sent/recv unique IDs and drop
    sent_unique = 0
    recv_unique = 0
    if 'event_type' in df_raw.columns and 'sequence_id' in df_raw.columns:
        sent_unique = df_raw[df_raw['event_type'] == 'CMD_SENT']['sequence_id'].nunique()
        recv_unique = df_raw[df_raw['event_type'] == 'CMD_RECEIVED']['sequence_id'].nunique()
    drop_ratio = None
    if sent_unique and sent_unique > 0:
        drop_ratio = float(1.0 - (recv_unique / sent_unique))

    neg_overhead_ratio = float((dfw['comm_overhead_ms'] < 0).mean()) if len(dfw) > 0 else None
    missing_nrf_ratio = float(dfw['nrf_ms'].isna().mean()) if len(dfw) > 0 else None
    nrf_available_ratio = float((~dfw['nrf_ms'].isna()).mean()) if len(dfw) > 0 else None

    # time offset for process periods
    df_all = df_raw.copy()
    t_all, _ = derive_time_offset(df_all)
    df_all['time_offset_s'] = t_all
    sent_ts = df_all[df_all['event_type'] == 'CMD_SENT']['time_offset_s'].sort_values()
    recv_ts = df_all[df_all['event_type'] == 'CMD_RECEIVED']['time_offset_s'].sort_values()
    sent_period = sent_ts.diff().dropna() if len(sent_ts) > 1 else pd.Series(dtype=float)
    recv_period = recv_ts.diff().dropna() if len(recv_ts) > 1 else pd.Series(dtype=float)

    stats = {
        'v2r_ms': describe_metric(dfw['v2r_latency_ms']),
        'serial_rtt_ms': describe_metric(dfw['serial_1way_ms'] * 2.0) if 'serial_1way_ms' in dfw.columns else None,
        'serial_1way_ms': describe_metric(dfw['serial_1way_ms']) if 'serial_1way_ms' in dfw.columns else None,
        'nrf_ms': describe_metric(dfw['nrf_ms']),
        'one_way_ms_est': describe_metric(dfw['one_way_ms_est']),
        'comm_overhead_ms': describe_metric(dfw['comm_overhead_ms']),
        'jitter_abs_ms': describe_metric(dfw['v2r_diff_ms'])
    }
    process_stats = {
        'sent_period_s': describe_metric(sent_period),
        'recv_period_s': describe_metric(recv_period),
        'nrf_available_ratio': nrf_available_ratio
    }
    meta = {
        'received_unique': int(recv_unique),
        'sent_unique': int(sent_unique),
        'drop_ratio': drop_ratio,
        'neg_overhead_ratio': neg_overhead_ratio,
        'missing_nrf_ratio': missing_nrf_ratio
    }
    return stats, meta, process_stats


def compute_windowed_kpis(df_raw, dfw, time_window_s=2.0):
    df2 = df_raw.copy()
    df2['time_offset_s'], _ = derive_time_offset(df2)
    sent = df2[df2['event_type'] == 'CMD_SENT'][['sequence_id', 'time_offset_s']].dropna()
    recv = df2[df2['event_type'] == 'CMD_RECEIVED'][['sequence_id', 'time_offset_s']].dropna()

    times = np.sort(np.unique(np.concatenate([sent['time_offset_s'].values, recv['time_offset_s'].values])))
    if len(times) == 0:
        return None, None

    half = time_window_s / 2.0
    centers, loss_rate, neg_over_rate, miss_nrf_rate, jitter_mean = [], [], [], [], []
    recv_wide = dfw[['time_offset_s', 'comm_overhead_ms', 'nrf_ms', 'v2r_diff_ms']].copy()

    sent_t = np.sort(sent['time_offset_s'].values)
    recv_t = np.sort(recv['time_offset_s'].values)
    rwide_t = np.sort(recv_wide['time_offset_s'].values)

    for t in times:
        t0, t1 = t - half, t + half
        ls = np.searchsorted(sent_t, t0, side='left'); rs = np.searchsorted(sent_t, t1, side='right')
        lr = np.searchsorted(recv_t, t0, side='left'); rr = np.searchsorted(recv_t, t1, side='right')
        lw = np.searchsorted(rwide_t, t0, side='left'); rw = np.searchsorted(rwide_t, t1, side='right')

        s_cnt = len(pd.unique(sent_t[ls:rs]))
        r_cnt = len(pd.unique(recv_t[lr:rr]))
        loss = np.nan if s_cnt < 1 else 1.0 - (r_cnt / s_cnt)

        wide_win = recv_wide.iloc[lw:rw]
        neg_rate = wide_win['comm_overhead_ms'].lt(0).mean() if len(wide_win) > 0 else np.nan
        miss_rate = wide_win['nrf_ms'].isna().mean() if len(wide_win) > 0 else np.nan
        jit_mean = wide_win['v2r_diff_ms'].mean() if len(wide_win) > 0 else np.nan

        centers.append(t); loss_rate.append(loss); neg_over_rate.append(neg_rate)
        miss_nrf_rate.append(miss_rate); jitter_mean.append(jit_mean)

    kdf = pd.DataFrame({
        'time_offset_s': centers,
        'loss_rate': loss_rate,
        'neg_overhead_rate': neg_over_rate,
        'missing_nrf_rate': miss_nrf_rate,
        'jitter_mean_ms': jitter_mean
    })
    kstats = {
        'loss_rate': describe_metric(kdf['loss_rate'], clamp_01=True),
        'neg_overhead_rate': describe_metric(kdf['neg_overhead_rate'], clamp_01=True),
        'missing_nrf_rate': describe_metric(kdf['missing_nrf_rate'], clamp_01=True),
        'jitter_mean_ms': describe_metric(kdf['jitter_mean_ms'])
    }
    return kdf, kstats


def compute_bucket_accounting(df_raw, bucket_s=1.0):
    df2 = df_raw.copy()
    df2['time_offset_s'], _ = derive_time_offset(df2)
    df2['bucket_start_s'] = np.floor(df2['time_offset_s'] / bucket_s) * bucket_s

    sent = df2[df2['event_type'] == 'CMD_SENT'][['bucket_start_s', 'sequence_id']]
    recv = df2[df2['event_type'] == 'CMD_RECEIVED'][['bucket_start_s', 'sequence_id']]

    sent_cnt = sent.groupby('bucket_start_s')['sequence_id'].nunique().rename('sent_unique')
    recv_cnt = recv.groupby('bucket_start_s')['sequence_id'].nunique().rename('recv_unique')

    buckets = pd.concat([sent_cnt, recv_cnt], axis=1).fillna(0)
    buckets['loss_rate'] = np.where(buckets['sent_unique'] > 0,
                                    1.0 - (buckets['recv_unique'] / buckets['sent_unique']),
                                    np.nan)
    buckets = buckets.reset_index().sort_values('bucket_start_s')
    return buckets


# ---------- Closure error (model completeness) ----------

def compute_closure_error(dfw):
    dfc = dfw.copy()
    # explainable portion: wireless + serial_1way
    explainable = pd.Series(0.0, index=dfc.index)
    if 'nrf_ms' in dfc.columns:
        explainable = explainable.add(dfc['nrf_ms'].fillna(0.0), fill_value=0.0)
    if 'serial_1way_ms' in dfc.columns:
        explainable = explainable.add(dfc['serial_1way_ms'].fillna(0.0), fill_value=0.0)

    dfc['closure_error_ms'] = dfc['v2r_latency_ms'] - explainable
    cerr_stats = describe_metric(dfc['closure_error_ms'])
    return dfc[['time_offset_s', 'closure_error_ms']], cerr_stats


# -------------------- Plot helpers --------------------

# Global Matplotlib typography for bigger, bold titles/labels/legends
plt.rcParams.update({
    "axes.titlesize": 16,
    "axes.titleweight": "bold",
    "axes.labelsize": 15,
    "axes.labelweight": "bold",
    "legend.fontsize": 13,
    "legend.title_fontsize": 14,
    "legend.frameon": True,
    "legend.edgecolor": "#333333",
    "xtick.labelsize": 12,
    "ytick.labelsize": 12
})

def _legend_bold(ax, loc="upper right"):
    leg = ax.legend(loc=loc)
    if leg is not None:
        for txt in leg.get_texts():
            txt.set_fontweight("bold")
        frame = leg.get_frame()
        frame.set_linewidth(1.0)
        frame.set_edgecolor("#333333")
    return leg

def _save_fig(fig, out_path):
    fig.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved plot: {out_path}")
    return out_path


def _fig_to_base64(fig):
    buf = BytesIO()
    fig.savefig(buf, format='png', dpi=200, bbox_inches='tight')
    plt.close(fig)
    b64 = base64.b64encode(buf.getvalue()).decode('ascii')
    return f"data:image/png;base64,{b64}"


def plot_distributions(dfw, out_dir):
    sns.set_style("whitegrid")
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('Latency Distributions', fontsize=18, fontweight='bold', y=0.98)
    metrics = [
        ('v2r_latency_ms', 'V2R Latency (ms)'),
        ('serial_1way_ms', 'Serial One-way (ms)'),
        ('nrf_ms', 'Wireless (nRF) Latency (ms)'),
        ('one_way_ms_est', 'One-way Latency (est, ms)')
    ]
    for ax, (col, label) in zip(axes.flat, metrics):
        if col not in dfw.columns:
            ax.set_title(f'Distribution: {label}\n(n/a)', fontsize=20, fontweight='bold')
            ax.set_xlabel(label, fontsize=15, fontweight='bold'); ax.set_ylabel('Count', fontsize=15, fontweight='bold'); continue
        data = dfw[col].dropna().astype(float)
        ax.hist(data, bins=50, alpha=0.75, color='steelblue', edgecolor='black')
        if len(data) > 0:
            line1 = ax.axvline(data.mean(), color='red', linestyle='--', lw=1.8, label=f"Mean {data.mean():.2f}")
            line2 = ax.axvline(data.quantile(0.95), color='orange', linestyle='--', lw=1.8, label=f"P95 {data.quantile(0.95):.2f}")
            _legend_bold(ax, loc="upper right")
        ax.set_title(f'Distribution: {label}', fontsize=20, fontweight='bold')
        ax.set_xlabel(label, fontsize=15, fontweight='bold'); ax.set_ylabel('Count', fontsize=15, fontweight='bold')
    plt.tight_layout()
    path = os.path.join(out_dir, 'distributions.png')
    return _save_fig(fig, path)


def plot_timeseries_v2r(dfw, out_dir, mark_anomalies=True):
    sns.set_style("whitegrid")
    fig, ax = plt.subplots(figsize=(16, 5))
    x = dfw['time_offset_s'] if 'time_offset_s' in dfw.columns else np.arange(len(dfw))
    y = dfw['v2r_latency_ms']
    ax.plot(x, y, color='tab:blue', alpha=0.4, label='V2R ms')

    # rolling mean window: ~2% of length or at least 10
    w = max(10, max(1, len(dfw)//50))
    ax.plot(x, y.rolling(window=w, min_periods=1).mean(),
            color='red', lw=2, label=f'Rolling mean (w={w} pts)')

    if mark_anomalies and len(y.dropna()) > 10:
        thr = y.quantile(0.99)
        mu, sd = y.mean(), y.std(ddof=1)
        thr3 = mu + 3 * sd
        mask = (y >= max(thr, thr3))
        ax.scatter(x[mask], y[mask], color='crimson', s=28, label=f'Anomalies (>=max(P99,μ+3σ)) n={int(mask.sum())}')

    ax.set_title('V2R Latency over time (single monotonic domain τ)', fontsize=20, fontweight='bold')
    ax.set_xlabel('Time offset (s)', fontsize=20, fontweight='bold'); ax.set_ylabel('Latency (ms)', fontsize=15, fontweight='bold')
    _legend_bold(ax, loc="upper right")
    path = os.path.join(out_dir, 'timeseries_v2r.png')
    return _save_fig(fig, path)


def plot_jitter(dfw, out_dir):
    if 'v2r_diff_ms' not in dfw.columns:
        return None
    sns.set_style("whitegrid")
    fig, ax = plt.subplots(figsize=(16, 4))
    x = dfw['time_offset_s'] if 'time_offset_s' in dfw.columns else np.arange(len(dfw))
    ax.plot(x, dfw['v2r_diff_ms'], color='tab:purple', alpha=0.7, label='|Δ V2R| (ms)')
    w = max(10, max(1, len(dfw)//50))
    ax.plot(x, dfw['v2r_diff_ms'].rolling(window=w, min_periods=1).mean(),
            color='black', lw=2, label=f'Rolling mean (w={w})')
    ax.set_title('V2R Jitter (absolute first difference)', fontsize=20, fontweight='bold')
    ax.set_xlabel('Time offset (s)', fontsize=20, fontweight='bold'); ax.set_ylabel('Jitter (ms)', fontsize=15, fontweight='bold')
    _legend_bold(ax, loc="upper right")
    path = os.path.join(out_dir, 'jitter_timeseries.png')
    return _save_fig(fig, path)


def plot_correlations(dfw, out_dir):
    sns.set_style("whitegrid")
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle('Latency Correlations', fontsize=18, fontweight='bold', y=0.98)
    pairs = [
        ('v2r_latency_ms', 'nrf_ms', 'V2R vs nRF (ms)'),
        ('v2r_latency_ms', 'serial_1way_ms', 'V2R vs Serial 1-way (ms)'),
        ('comm_overhead_ms', 'nrf_ms', 'Comm overhead vs nRF (ms)')
    ]
    for ax, (xcol, ycol, title) in zip(axes.flat, pairs):
        if xcol not in dfw.columns or ycol not in dfw.columns:
            ax.set_title(f"{title}\n(n/a)", fontsize=20, fontweight='bold')
            ax.set_xlabel(xcol, fontsize=20, fontweight='bold'); ax.set_ylabel(ycol, fontsize=15, fontweight='bold'); continue
        sub = dfw[[xcol, ycol, 'time_offset_s']].copy().dropna(how='any')
        if len(sub) == 0:
            ax.set_title(f"{title}\n(n/a)", fontsize=16, fontweight='bold'); ax.set_xlabel(xcol, fontsize=15, fontweight='bold'); ax.set_ylabel(ycol, fontsize=15, fontweight='bold'); continue
        x = sub[xcol].astype(float).to_numpy()
        y = sub[ycol].astype(float).to_numpy()
        c = sub['time_offset_s'].astype(float).to_numpy()
        sc = ax.scatter(x, y, c=c, s=22, alpha=0.65, cmap='viridis')
        cb = plt.colorbar(sc, ax=ax, label='Time offset (s)')
        # Make colorbar label bigger/bold
        cb.ax.yaxis.label.set_size(14)
        cb.ax.yaxis.label.set_fontweight('bold')
        if len(x) > 2:
            try:
                corr = np.corrcoef(x, y)[0, 1]
                ax.set_title(f"{title}\nPearson r={corr:.2f} (n={len(x)})", fontsize=20, fontweight='bold')
            except Exception:
                ax.set_title(f"{title}\n(n={len(x)})", fontsize=20, fontweight='bold')
        else:
            ax.set_title(f"{title}\n(n={len(x)})", fontsize=20, fontweight='bold')
        ax.set_xlabel(xcol, fontsize=15, fontweight='bold'); ax.set_ylabel(ycol, fontsize=15, fontweight='bold')
    path = os.path.join(out_dir, 'correlations.png')
    return _save_fig(fig, path)


def plot_kpi_timeseries(kdf, out_dir, smooth_window_pts=25):
    if kdf is None or len(kdf) == 0:
        return None
    sns.set_style("whitegrid")
    fig, axes = plt.subplots(4, 1, figsize=(16, 12), sharex=True)
    fig.suptitle('Windowed KPI Time Series', fontsize=18, fontweight='bold', y=0.98)
    x = kdf['time_offset_s']
    def _plot(ax, y, label, color):
        ax.plot(x, y, color=color, alpha=0.35, label=label)
        if smooth_window_pts and len(y.dropna()) > 1:
            ax.plot(x, y.rolling(window=smooth_window_pts, min_periods=1).mean(),
                    color=color, lw=2, label=f"{label} (rolling {smooth_window_pts})")
        ax.set_ylabel(label, fontsize=15, fontweight='bold'); ax.grid(True, alpha=0.3)
        _legend_bold(ax, loc="upper right")
    _plot(axes[0], kdf['loss_rate'], 'Loss rate', 'tab:red')
    _plot(axes[1], kdf['neg_overhead_rate'], 'Neg overhead rate', 'tab:orange')
    _plot(axes[2], kdf['missing_nrf_rate'], 'Missing nRF rate', 'tab:purple')
    _plot(axes[3], kdf['jitter_mean_ms'], 'Jitter mean (ms)', 'tab:green')
    axes[-1].set_xlabel('Time offset (s)', fontsize=15, fontweight='bold')
    for ax in axes: ax.set_ylim(bottom=0)
    path = os.path.join(out_dir, 'time_series_metrics.png')
    return _save_fig(fig, path)


def plot_bucket_loss(buckets, out_dir, bucket_s):
    sns.set_style("whitegrid")
    fig, ax1 = plt.subplots(figsize=(16, 5))
    t = buckets['bucket_start_s']
    ax1.bar(t, buckets['sent_unique'], width=bucket_s*0.9, color='lightgray', label='SENT unique')
    ax1.bar(t, buckets['recv_unique'], width=bucket_s*0.9, color='steelblue', label='RECV unique', alpha=0.8)
    ax1.set_ylabel('Count', fontsize=15, fontweight='bold'); ax1.set_xlabel('Bucket start (s)', fontsize=15, fontweight='bold')
    ax2 = ax1.twinx()
    ax2.plot(t, buckets['loss_rate'], color='tab:red', marker='o', lw=1.8, label='Loss rate')
    ax2.set_ylabel('Loss rate', fontsize=15, fontweight='bold'); ax2.set_ylim(0, 1)
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    leg = ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper right')
    if leg is not None:
        for txt in leg.get_texts():
            txt.set_fontweight('bold')
    ax1.set_title('Bucket-level Sent/Recv and Loss Rate', fontsize=20, fontweight='bold')
    path = os.path.join(out_dir, 'bucket_loss_overview.png')
    return _save_fig(fig, path)


def plot_closure_error(dfce, out_dir):
    if dfce is None or len(dfce) == 0:
        return None, None
    sns.set_style("whitegrid")
    # Timeseries + distribution side-by-side
    fig1, ax1 = plt.subplots(figsize=(16, 4))
    ax1.plot(dfce['time_offset_s'], dfce['closure_error_ms'], color='tab:gray', alpha=0.7)
    ax1.axhline(0.0, color='black', lw=1, linestyle='--')
    ax1.set_title('Closure error ε over time: ε = v2r − (nRF + serial_oneway)', fontsize=20, fontweight='bold')
    ax1.set_xlabel('Time offset (s)', fontsize=15, fontweight='bold'); ax1.set_ylabel('ε (ms)', fontsize=15, fontweight='bold')
    p1 = os.path.join(out_dir, 'closure_error_timeseries.png')
    _save_fig(fig1, p1)

    fig2, ax2 = plt.subplots(figsize=(8, 5))
    x = dfce['closure_error_ms'].dropna().astype(float)
    ax2.hist(x, bins=50, color='steelblue', edgecolor='black', alpha=0.85)
    if len(x) > 0:
        ax2.axvline(x.mean(), color='red', ls='--', lw=1.8, label=f"Mean {x.mean():.2f}")
        ax2.axvline(x.quantile(0.95), color='orange', ls='--', lw=1.8, label=f"P95 {x.quantile(0.95):.2f}")
        _legend_bold(ax2, loc="upper right")
    ax2.set_title('Distribution of closure error ε', fontsize=18, fontweight='bold'); ax2.set_xlabel('ε (ms)', fontsize=20, fontweight='bold'); ax2.set_ylabel('Count', fontsize=15, fontweight='bold')
    p2 = os.path.join(out_dir, 'closure_error.png')
    _save_fig(fig2, p2)
    return p1, p2


# -------------------- Exports and report --------------------

def export_wide_csv(dfw, out_dir):
    path = os.path.join(out_dir, 'transceiver_latency_wide.csv')
    dfw.to_csv(path, index=False); print(f"Saved wide CSV: {path}"); return path


def export_kpi_timeseries(kdf, out_dir):
    if kdf is None: return None
    path = os.path.join(out_dir, 'time_series_metrics.csv')
    kdf.to_csv(path, index=False); print(f"Saved KPI time-series CSV: {path}"); return path


def export_bucket_csv(buckets, out_dir, bucket_s):
    replace_str = str(bucket_s).replace('.', 'p')
    path = os.path.join(out_dir, f'bucket_metrics_{replace_str}s.csv')
    buckets.to_csv(path, index=False); print(f"Saved bucket CSV: {path}"); return path


def export_anomalies(dfw, out_dir):
    y = dfw['v2r_latency_ms'].dropna()
    if len(y) < 10:
        return None
    thr = y.quantile(0.99); mu, sd = y.mean(), y.std(ddof=1)
    thr3 = mu + 3*sd
    mask = dfw['v2r_latency_ms'] >= max(thr, thr3)
    anomalies = dfw.loc[mask, ['time_offset_s','sequence_id','v2r_latency_ms','nrf_ms','serial_1way_ms','comm_overhead_ms']]
    path = os.path.join(out_dir, 'anomalies.csv')
    anomalies.to_csv(path, index=False)
    print(f"Saved anomalies CSV: {path} (n={len(anomalies)})")
    return path, len(anomalies)


def save_statistics_json(args, stats, meta, process_stats, kstats, cerr_stats, out_dir, source_file, dfw):
    # Duration and sample count for auditability
    duration_sec = float(dfw['time_offset_s'].max() - dfw['time_offset_s'].min()) if len(dfw) > 1 else 0.0
    n_samples = int(len(dfw))
    sys_info = {
        'python': sys.version.split()[0],
        'platform': platform.platform(),
        'machine': platform.machine()
    }

    out_stats_json = {
        'generated_at': datetime.now().isoformat(),
        'analyzer_version': VERSION,
        'source_file': os.path.basename(source_file),
        'cmd_args': vars(args),
        'system': sys_info,
        'meta': {
            'records_sent': meta.get('sent_unique', 0),
            'records_received': meta.get('received_unique', 0),
            'global_drop_ratio': meta.get('drop_ratio', None),
            'neg_overhead_ratio': meta.get('neg_overhead_ratio', None),
            'missing_nrf_ratio': meta.get('missing_nrf_ratio', None),
            'nrf_available_ratio': process_stats.get('nrf_available_ratio', None),
            'duration_sec': duration_sec,
            'n_samples': n_samples
        },
        'latency_stats': stats,
        'process_stats': process_stats,
        'window_kpi_stats': kstats,
        'closure_error_stats': cerr_stats
    }
    path_json = os.path.join(out_dir, 'statistics.json')
    with open(path_json, 'w') as f:
        json.dump(out_stats_json, f, indent=2)
    print(f"Saved statistics: {path_json}")
    return path_json


def fmt_optional(v):
    if v is None or (isinstance(v, float) and (np.isnan(v) or np.isinf(v))):
        return "n/a"
    return f"{v:.4f}" if isinstance(v, (int, float, np.floating)) else str(v)


def _fmt_stat_line(name, st):
    if not st:
        return f"{name:<22} n/a"
    return (f"{name:<22} N={st['count']:4d}  mean={st['mean']:.3f}  med={st['median']:.3f}  std={st['std']:.3f}  "
            f"p90={st['p90']:.3f}  p95={st['p95']:.3f}  p99={st['p99']:.3f}  min={st['min']:.3f}  max={st['max']:.3f}")


def render_text_report(args, stats, meta, process_stats, out_dir, kpi_window_stats=None, bucket_stats=None, cerr_stats=None, n_anom=None, dfw=None):
    lines = []
    duration_sec = float(dfw['time_offset_s'].max() - dfw['time_offset_s'].min()) if (dfw is not None and len(dfw) > 1) else 0.0
    lines.append("="*100)
    lines.append("Transceiver V2R Latency Analysis Report (paper-ready)")
    lines.append("="*100)
    lines.append(f"Analyzer version: {VERSION}")
    lines.append(f"Args: {vars(args)}")
    lines.append(f"Duration (s): {duration_sec:.2f} | Samples: {len(dfw) if dfw is not None else 'n/a'} | Warmup cut (s): {args.warmup_sec}")
    lines.append("")
    lines.append("== Meta ==")
    lines.append(f"Records SENT: {meta.get('sent_unique', 0)} | RECEIVED: {meta.get('received_unique', 0)}")
    lines.append(f"Global drop ratio:        {fmt_optional(meta.get('drop_ratio'))}")
    lines.append(f"Negative overhead ratio:  {fmt_optional(meta.get('neg_overhead_ratio'))}")
    lines.append(f"Missing nRF ratio:        {fmt_optional(meta.get('missing_nrf_ratio'))}")
    lines.append(f"nRF available ratio:      {fmt_optional(process_stats.get('nrf_available_ratio'))}")
    lines.append(f"Detected anomalies (P99/3σ): {n_anom if n_anom is not None else 'n/a'}")
    lines.append("")
    lines.append("== Latency & jitter (received) ==")
    lines.append(_fmt_stat_line("V2R (ms)", stats.get('v2r_ms')))
    lines.append(_fmt_stat_line("Serial 1-way (ms)", stats.get('serial_1way_ms')))
    lines.append(_fmt_stat_line("Serial RTT (ms)", stats.get('serial_rtt_ms')))
    lines.append(_fmt_stat_line("nRF (ms)", stats.get('nrf_ms')))
    lines.append(_fmt_stat_line("One-way est (ms)", stats.get('one_way_ms_est')))
    lines.append(_fmt_stat_line("Comm overhead (ms)", stats.get('comm_overhead_ms')))
    lines.append(_fmt_stat_line("Jitter |ΔV2R| (ms)", stats.get('jitter_abs_ms')))
    lines.append("")
    lines.append("== Process statistics ==")
    lines.append(_fmt_stat_line("SENT period (s)", process_stats.get('sent_period_s')))
    lines.append(_fmt_stat_line("RECV period (s)", process_stats.get('recv_period_s')))
    lines.append("")
    if kpi_window_stats:
        lines.append("== Windowed KPI statistics (rates in [0,1]) ==")
        lines.append(_fmt_stat_line("Loss rate (window)", kpi_window_stats.get('loss_rate')))
        lines.append(_fmt_stat_line("Neg overhead rate", kpi_window_stats.get('neg_overhead_rate')))
        lines.append(_fmt_stat_line("Missing nRF rate", kpi_window_stats.get('missing_nrf_rate')))
        lines.append(_fmt_stat_line("Jitter mean (ms)", kpi_window_stats.get('jitter_mean_ms')))
        lines.append("")
    if cerr_stats:
        lines.append("== Closure error ε statistics ==")
        lines.append(_fmt_stat_line("ε (ms)", cerr_stats))
        lines.append("Definition: ε = v2r_latency_ms − (nrf_ms + serial_1way_ms)")
    if bucket_stats is not None and len(bucket_stats) > 0:
        br = bucket_stats['loss_rate'].dropna()
        lines.append("")
        lines.append("== Fixed-bucket loss statistics ==")
        lines.append(_fmt_stat_line("Bucket loss rate", describe_metric(br, clamp_01=True)))
        lines.append(f"Non-empty buckets: {int((~bucket_stats['loss_rate'].isna()).sum())}")
    path = os.path.join(out_dir, 'report.txt')
    with open(path, 'w') as f:
        f.write("\n".join(lines))
    print(f"Saved report: {path}")
    return path


# -------------------- HTML Report --------------------

def embed_image(path):
    with open(path, 'rb') as f:
        b64 = base64.b64encode(f.read()).decode('ascii')
    return f"data:image/png;base64,{b64}"


def stat_table_html(title, stat_dict):
    rows = []
    order = ['count','mean','median','std','min','p90','p95','p99','max']
    key_alias = [
        ('v2r_ms','V2R (ms)'),
        ('serial_1way_ms','Serial 1-way (ms)'),
        ('serial_rtt_ms','Serial RTT (ms)'),
        ('nrf_ms','nRF (ms)'),
        ('one_way_ms_est','One-way est (ms)'),
        ('comm_overhead_ms','Comm overhead (ms)'),
        ('jitter_abs_ms','Jitter |ΔV2R| (ms)'),
    ]
    for key, label in key_alias:
        sd = stat_dict.get(key, None)
        if not sd:
            continue
        rr = "".join([f"<td>{sd.get(x,'')}</td>" for x in order])
        rows.append(f"<tr><th>{label}</th>{rr}</tr>")
    header = "<tr><th>Metric</th>" + "".join([f"<th>{h}</th>" for h in ['count','mean','median','std','min','p90','p95','p99','max']]) + "</tr>"
    return f"<h3>{title}</h3><table class='tbl'>{header}{''.join(rows)}</table>"


def simple_kpi(name, value):
    return f"<div class='kpi'><div class='kpi-name'>{name}</div><div class='kpi-val'>{value}</div></div>"


def table_from_statdict(title, dct):
    if not dct: return ""
    rows = []
    order = ['count','mean','median','std','min','p90','p95','p99','max']
    alias = {
        'loss_rate':'Loss rate (window)',
        'neg_overhead_rate':'Neg overhead rate',
        'missing_nrf_rate':'Missing nRF rate',
        'jitter_mean_ms':'Jitter mean (ms)'
    }
    header = "<tr><th>Metric</th>" + "".join([f"<th>{h}</th>" for h in order]) + "</tr>"
    for k, v in dct.items():
        if not v: continue
        rr = "".join([f"<td>{fmt_optional(v.get(x))}</td>" for x in order])
        rows.append(f"<tr><th>{alias.get(k,k)}</th>{rr}</tr>")
    return f"<h3>{title}</h3><table class='tbl'>{header}{''.join(rows)}</table>"


def render_html_report(out_dir, source_file, args, meta, process_stats, stats, kstats, paths, bucket_s, cerr_stats, preview_csvs=None, dfw=None):
    css = """
    body{font-family: -apple-system,BlinkMacSystemFont,Segoe UI,Roboto,Helvetica,Arial,sans-serif; margin:0; padding:0; color:#222;}
    .wrap{max-width:1200px; margin:0 auto; padding:16px;}
    h1{font-size:24px; margin:8px 0 12px;}
    h2{font-size:20px; margin:24px 0 8px;}
    h3{font-size:16px; margin:16px 0 8px;}
    .grid{display:grid; grid-template-columns: repeat(auto-fit, minmax(220px,1fr)); gap:12px; margin:12px 0;}
    .kpi{background:#f7f7f9; border:1px solid #e6e6ef; border-radius:8px; padding:12px;}
    .kpi-name{font-size:12px; color:#555;}
    .kpi-val{font-size:18px; font-weight:600;}
    .img{width:100%; height:auto; border:1px solid #eee; border-radius:6px; background:#fff; margin:8px 0;}
    .tbl{border-collapse:collapse; width:100%; font-size:13px;}
    .tbl th, .tbl td{border:1px solid #ddd; padding:6px 8px; text-align:right;}
    .tbl th:first-child, .tbl td:first-child{text-align:left;}
    .note{font-size:12px; color:#666;}
    footer{margin:24px 0 8px; font-size:12px; color:#888;}
    @media (max-width:600px){ .col{flex:1 1 100%;} }
    """
    duration_sec = float(dfw['time_offset_s'].max() - dfw['time_offset_s'].min()) if (dfw is not None and len(dfw) > 1) else 0.0

    kpi_html = "".join([
        simple_kpi("Global drop ratio", fmt_optional(meta.get('drop_ratio'))),
        simple_kpi("Neg overhead ratio", fmt_optional(meta.get('neg_overhead_ratio'))),
        simple_kpi("Missing nRF ratio", fmt_optional(meta.get('missing_nrf_ratio'))),
        simple_kpi("nRF available ratio", fmt_optional(process_stats.get('nrf_available_ratio'))),
        simple_kpi("Records SENT", meta.get('sent_unique',0)),
        simple_kpi("Records RECEIVED", meta.get('received_unique',0)),
        simple_kpi("Duration (s)", f"{duration_sec:.2f}"),
        simple_kpi("Samples (RECV)", len(dfw) if dfw is not None else "n/a"),
        simple_kpi("Warmup cut (s)", args.warmup_sec),
    ])

    lat_tbl = stat_table_html("Latency and jitter statistics", stats)
    kpi_tbl = table_from_statdict("Windowed KPI statistics", kstats)

    # Closure error table
    cerr_tbl = ""
    if cerr_stats:
        order = ['count','mean','median','std','min','p90','p95','p99','max']
        rr = "".join([f"<td>{fmt_optional(cerr_stats.get(x))}</td>" for x in order])
        header = "<tr><th>Metric</th>" + "".join([f"<th>{h}</th>" for h in order]) + "</tr>"
        cerr_tbl = f"<h3>Closure error ε statistics</h3><table class='tbl'>{header}<tr><th>ε (ms)</th>{rr}</tr></table><div class='note'>Definition: ε = v2r_latency_ms − (nrf_ms + serial_1way_ms)</div>"

    img_tags = []
    for key in ['distributions','timeseries_v2r','jitter_timeseries','correlations','time_series_metrics','bucket_loss_overview','closure_error','closure_error_ts']:
        p = paths.get(key)
        if p and os.path.exists(p):
            title = key.replace('_',' ').title()
            img_tags.append(f"<h3>{title}</h3><img class='img' src='{embed_image(p)}'/>")

    previews_html = ""
    if preview_csvs:
        for title, df in preview_csvs:
            try:
                head = df.head(30).copy()
                table_html = head.to_html(classes='tbl', index=False, border=0)
                previews_html += f"<h3>Preview: {title}</h3>{table_html}"
            except Exception:
                continue

    html = f"""
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>V2R Analysis Report</title>
<style>{css}</style>
</head>
<body>
<div class="wrap">
  <h1>V2R Analysis Report</h1>
  <div class="note">Source: {os.path.basename(source_file)} | Generated at: {datetime.now().isoformat()} | Analyzer {VERSION} | Args: {vars(args)}</div>

  <h2>Key KPIs</h2>
  <div class="grid">{kpi_html}</div>

  <h2>Statistics</h2>
  {lat_tbl}
  {kpi_tbl}
  {cerr_tbl}

  <h2>Charts</h2>
  {''.join(img_tags)}

  <h2>Data Previews</h2>
  <div class="note">First 30 rows of each CSV for quick verification.</div>
  {previews_html}

  <footer>V2R analyzer • {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</footer>
</div>
</body>
</html>
"""
    path = os.path.join(out_dir, 'report.html')
    with open(path, 'w', encoding='utf-8') as f:
        f.write(html)
    print(f"Saved HTML report: {path}")
    return path


# -------------------- Main --------------------

def main():
    parser = argparse.ArgumentParser(description="Analyze transceiver V2R latency CSV (paper-ready visual report)")
    parser.add_argument('csv_file', help='Path to transceiver_latency_*.csv')
    parser.add_argument('--out', default=None, help='Output directory')
    parser.add_argument('--show', action='store_true', help='Show plots at the end')
    parser.add_argument('--time-window', type=float, default=2.0,
                        help='Time window size (s) for KPI time-series (default: 2.0)')
    parser.add_argument('--bucket', type=float, default=1.0,
                        help='Fixed bucket width (s) for sent/recv/loss accounting (default: 1.0)')
    parser.add_argument('--smooth-pts', type=int, default=25,
                        help='Smoothing window (points) for KPI curves (default: 25)')
    parser.add_argument('--warmup-sec', type=float, default=0.0,
                        help='Discard first W seconds (steady-state stats)')
    parser.add_argument('--serial-oneway-factor', type=float, default=0.5,
                        help='Convert serial RTT to one-way via this factor (default: 0.5)')
    args = parser.parse_args()

    print(f'Analyzer version: {VERSION}')

    if not os.path.exists(args.csv_file):
        print(f"File not found: {args.csv_file}")
        sys.exit(1)

    out_dir = args.out or os.path.join(os.path.dirname(os.path.abspath(args.csv_file)),
                                       f"analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
    os.makedirs(out_dir, exist_ok=True)
    print(f"Output directory: {out_dir}")

    df_raw = load_csv(args.csv_file)
    if len(df_raw) == 0:
        print("Empty CSV."); sys.exit(1)

    dfw = build_wide_table(df_raw, serial_oneway_factor=args.serial_oneway_factor, warmup_sec=args.warmup_sec)
    if len(dfw) == 0:
        print("No CMD_RECEIVED rows after warmup. Ensure CSV contains received responses."); sys.exit(1)

    stats, meta, process_stats = compute_statistics(df_raw, dfw)
    kdf, kstats = compute_windowed_kpis(df_raw, dfw, time_window_s=args.time_window)
    buckets = compute_bucket_accounting(df_raw, bucket_s=args.bucket)

    # Closure error
    dfce, cerr_stats = compute_closure_error(dfw)

    # Exports: JSON/TXT
    # anomalies
    anom_path, n_anom = export_anomalies(dfw, out_dir) or (None, None)

    # JSON report
    save_statistics_json(args, stats, meta, process_stats, kstats, cerr_stats, out_dir, args.csv_file, dfw)
    # TXT
    render_text_report(args, stats, meta, process_stats, out_dir,
                       kpi_window_stats=kstats, bucket_stats=buckets, cerr_stats=cerr_stats, n_anom=n_anom, dfw=dfw)

    # CSVs
    path_wide = export_wide_csv(dfw, out_dir)
    path_bucket = export_bucket_csv(buckets, out_dir, args.bucket)
    path_kpi_csv = export_kpi_timeseries(kdf, out_dir)

    # Plots (PNG)
    p_dist = plot_distributions(dfw, out_dir)
    p_v2r = plot_timeseries_v2r(dfw, out_dir, mark_anomalies=True)
    p_jit = plot_jitter(dfw, out_dir)
    p_corr = plot_correlations(dfw, out_dir)
    p_kpi = plot_kpi_timeseries(kdf, out_dir, smooth_window_pts=args.smooth_pts) if kdf is not None else None
    p_bucket = plot_bucket_loss(buckets, out_dir, bucket_s=args.bucket)
    p_c_ts, p_c = plot_closure_error(dfce, out_dir)

    # HTML report (embed images + CSV previews)
    preview_list = []
    for pth in [path_wide, path_bucket, path_kpi_csv, anom_path]:
        if pth and os.path.exists(pth):
            try:
                preview_list.append((os.path.basename(pth), pd.read_csv(pth)))
            except Exception:
                preview_list.append((os.path.basename(pth), None))

    render_html_report(
        out_dir=out_dir,
        source_file=args.csv_file,
        args=args,
        meta=meta,
        process_stats=process_stats,
        stats=stats,
        kstats=kstats,
        paths={
            'distributions': p_dist,
            'timeseries_v2r': p_v2r,
            'jitter_timeseries': p_jit,
            'correlations': p_corr,
            'time_series_metrics': p_kpi,
            'bucket_loss_overview': p_bucket,
            'closure_error': p_c,
            'closure_error_ts': p_c_ts
        },
        bucket_s=args.bucket,
        cerr_stats=cerr_stats,
        preview_csvs=preview_list,
        dfw=dfw
    )

    if args.show:
        try:
            plt.show()
        except Exception:
            pass

    print("Analysis complete.")
    return 0


if __name__ == '__main__':
    sys.exit(main())