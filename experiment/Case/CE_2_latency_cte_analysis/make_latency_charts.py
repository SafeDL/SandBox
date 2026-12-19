#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

# 路径（按需调整）
OUT_ROOT = "./results/diag_20250820_193054_unified_epoch/moving_only"
IN_CSV = os.path.join(OUT_ROOT, "aligned_components.csv")
CHART_DIR = os.path.join(OUT_ROOT, "charts")
os.makedirs(CHART_DIR, exist_ok=True)

# 图像风格
sns.set_theme(style="whitegrid", font_scale=1.0)
plt.rcParams['figure.dpi'] = 100
COLORS = {'R2V':'#1f77b4', 'PLN':'#ff7f0e', 'V2R':'#2ca02c', 'TOTAL':'#9467bd'}

# 直方/核密度参数
HIST_BINS = 40
KDE_BW = 3.0  # ms，Seaborn会自动调节，这里仅作 hint

# 滑动统计参数
ROLL_W_S = 3.0
ROLL_S_S = 0.3
MIN_N = 10

def load_components(csv_path):
    df = pd.read_csv(csv_path)
    # 仅移动段（文件中非移动段已是 NaN）
    df = df[['ros_time_epoch_s','r2v_ms','pln_ms','v2r_ms','total_ms']].copy()
    return df

def pclip(x, p=99.0):
    x = np.asarray(x, float)
    if np.isfinite(x).sum() == 0: return x
    hi = np.nanpercentile(x, p)
    return np.clip(x, None, hi)

def basic_stats(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return dict(N=0)
    return dict(
        N=int(x.size),
        mean=float(np.mean(x)),
        std=float(np.std(x)),
        p50=float(np.percentile(x, 50)),
        p90=float(np.percentile(x, 90)),
        p95=float(np.percentile(x, 95)),
        p99=float(np.percentile(x, 99)),
        max=float(np.max(x))
    )

def rolling_quantiles(t, y, W=3.0, S=0.3, min_n=10):
    t = np.asarray(t, float); y = np.asarray(y, float)
    m = np.isfinite(y)
    if m.sum() < min_n: return np.array([]), np.array([]), np.array([]), np.array([])
    tmin, tmax = t[m].min(), t[m].max()
    centers = np.arange(tmin + W/2, tmax - W/2 + 1e-9, S)
    p10 = np.full_like(centers, np.nan, dtype=float)
    p50 = np.full_like(centers, np.nan, dtype=float)
    p90 = np.full_like(centers, np.nan, dtype=float)
    for i,c in enumerate(centers):
        sel = (t >= c - W/2) & (t < c + W/2) & np.isfinite(y)
        if sel.sum() >= min_n:
            yy = y[sel]
            p10[i] = np.percentile(yy, 10)
            p50[i] = np.percentile(yy, 50)
            p90[i] = np.percentile(yy, 90)
    m2 = np.isfinite(p50)
    return centers[m2], p10[m2], p50[m2], p90[m2]

def find_motion_segments(t, total_m, gap_thresh=1.0):
    t = np.asarray(t, float); y = np.asarray(total_m, float)
    valid = np.isfinite(y)
    idx = np.where(valid)[0]
    segs = []
    if idx.size == 0: return segs
    start = idx[0]
    for k in range(1, idx.size):
        if (t[idx[k]] - t[idx[k-1]]) > gap_thresh:
            segs.append((start, idx[k-1]))
            start = idx[k]
    segs.append((start, idx[-1]))
    return segs

def main():
    df = load_components(IN_CSV)
    t = df['ros_time_epoch_s'].values
    t0 = np.nanmin(t)
    r2v = df['r2v_ms'].values
    pln = df['pln_ms'].values
    v2r = df['v2r_ms'].values
    total = df['total_ms'].values

    # 1) 柱状图：均值/中位数/分位数
    stats = {
        'R2V': basic_stats(r2v),
        'PLN': basic_stats(pln),
        'V2R': basic_stats(v2r),
        'TOTAL': basic_stats(total),
    }
    with open(os.path.join(CHART_DIR, 'summary_stats.json'), 'w') as f:
        json.dump(stats, f, indent=2)

    # 均值+误差（std）柱状图
    labels = ['R2V','PLN','V2R','TOTAL']
    means = [stats[k].get('mean', np.nan) for k in labels]
    stds  = [stats[k].get('std', np.nan) for k in labels]
    plt.figure(figsize=(7,4))
    sns.barplot(x=labels, y=means, palette=[COLORS[k] for k in labels], edgecolor='black')
    plt.errorbar(x=np.arange(len(labels)), y=means, yerr=stds, fmt='none', ecolor='black', elinewidth=1, capsize=3)
    plt.ylabel('latency mean (ms)')
    plt.title('Mean latency with std (moving only)')
    plt.tight_layout()
    plt.savefig(os.path.join(CHART_DIR, 'bar_mean_std.png'), dpi=300)
    plt.close()

    # 中位数+分位区间柱状图（p10-p90）
    p50s = [stats[k].get('p50', np.nan) for k in labels]
    p10s = [stats[k].get('p10', np.nan) if 'p10' in stats[k] else np.nan for k in labels]
    p90s = [stats[k].get('p90', np.nan) for k in labels]
    err_low  = np.array(p50s) - np.array(p10s)
    err_high = np.array(p90s) - np.array(p50s)
    plt.figure(figsize=(7,4))
    sns.barplot(x=labels, y=p50s, palette=[COLORS[k] for k in labels], edgecolor='black')
    plt.errorbar(np.arange(len(labels)), p50s, yerr=[err_low, err_high], fmt='none', ecolor='black', capsize=3)
    plt.ylabel('latency median (ms) with IQR-like band')
    plt.title('Median with quantile error bars (moving only)')
    plt.tight_layout()
    plt.savefig(os.path.join(CHART_DIR, 'bar_median_quantiles.png'), dpi=300)
    plt.close()

    # 2) 箱线图（含须）
    df_long = pd.melt(df, id_vars=['ros_time_epoch_s'], value_vars=['r2v_ms','pln_ms','v2r_ms','total_ms'],
                      var_name='component', value_name='latency_ms')
    df_long = df_long[np.isfinite(df_long['latency_ms'])]
    comp_map = {'r2v_ms':'R2V','pln_ms':'PLN','v2r_ms':'V2R','total_ms':'TOTAL'}
    df_long['component'] = df_long['component'].map(comp_map)

    plt.figure(figsize=(8,4))
    sns.boxplot(data=df_long, x='component', y='latency_ms', palette=[COLORS[c] for c in labels], showfliers=False)
    sns.stripplot(data=df_long.sample(min(2000, len(df_long)), random_state=1),
                  x='component', y='latency_ms', color='k', alpha=0.15, size=2, jitter=0.25)
    plt.ylabel('latency (ms)')
    plt.title('Boxplot (moving only, outliers hidden)')
    plt.tight_layout()
    plt.savefig(os.path.join(CHART_DIR, 'boxplot.png'), dpi=300)
    plt.close()

    # 3) 直方图 + KDE（裁剪P99 和 全量各一张）
    for clip in [True, False]:
        df_plot = df_long.copy()
        if clip:
            df_plot['latency_ms'] = df_plot.groupby('component')['latency_ms'].transform(lambda x: pclip(x, 99))
        g = sns.displot(data=df_plot, x='latency_ms', hue='component', kind='kde', fill=True,
                        common_norm=False, height=4, aspect=1.4, palette=COLORS)
        g.set_axis_labels("latency (ms)", "density")
        g.fig.suptitle(f'KDE of latency (moving only) {"(P99 clipped)" if clip else "(full)"}', y=1.02)
        g.savefig(os.path.join(CHART_DIR, f'kde_{"p99" if clip else "full"}.png'), dpi=300)
        plt.close('all')

        g2 = sns.displot(data=df_plot, x='latency_ms', hue='component', kind='hist', bins=HIST_BINS,
                         element='step', stat='density', common_norm=False, height=4, aspect=1.4, palette=COLORS)
        g2.set_axis_labels("latency (ms)", "density")
        g2.fig.suptitle(f'Histogram of latency (moving only) {"(P99 clipped)" if clip else "(full)"}', y=1.02)
        g2.savefig(os.path.join(CHART_DIR, f'hist_{"p99" if clip else "full"}.png'), dpi=300)
        plt.close('all')

    # 4) CDF（累计分布）
    plt.figure(figsize=(7,4))
    for name, arr in [('R2V', r2v), ('PLN', pln), ('V2R', v2r), ('TOTAL', total)]:
        x = np.sort(arr[np.isfinite(arr)])
        if x.size == 0: continue
        y = np.linspace(0,1,len(x))
        plt.plot(x, y, label=name, color=COLORS[name])
    plt.xlabel('latency (ms)')
    plt.ylabel('CDF')
    plt.title('CDF of latency (moving only)')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(CHART_DIR, 'cdf.png'), dpi=300)
    plt.close()

    # 5) 贡献比例：堆叠条形图与环图（按平均贡献）
    # 仅对 total 的构成为参考：按每时刻比例分解，再求平均
    m = np.isfinite(total) & (total > 1e-9)
    frac_r2v = np.nanmean(np.clip(r2v[m]/total[m], 0, 1))
    frac_pln = np.nanmean(np.clip(pln[m]/total[m], 0, 1))
    frac_v2r = np.nanmean(np.clip(v2r[m]/total[m], 0, 1))
    fracs = np.array([frac_r2v, frac_pln, frac_v2r])
    fracs = fracs / fracs.sum() if np.isfinite(fracs).any() else fracs
    # 堆叠条
    plt.figure(figsize=(6,2.5))
    bottom = 0
    for (name, frac) in zip(['R2V','PLN','V2R'], fracs):
        plt.bar(['TOTAL'], [frac], bottom=bottom, color=COLORS[name], edgecolor='black', label=name)
        bottom += frac
    plt.ylabel('fraction of total')
    plt.ylim(0,1)
    plt.title('Average contribution fractions (moving only)')
    plt.legend(ncol=3)
    plt.tight_layout()
    plt.savefig(os.path.join(CHART_DIR, 'stacked_fraction_bar.png'), dpi=300)
    plt.close()

    # 环图
    plt.figure(figsize=(4.2,4.2))
    plt.pie(fracs, labels=['R2V','PLN','V2R'], colors=[COLORS['R2V'],COLORS['PLN'],COLORS['V2R']],
            autopct='%1.1f%%', startangle=90, wedgeprops=dict(edgecolor='white'))
    circle = plt.Circle((0,0), 0.6, color='white')
    plt.gca().add_artist(circle)
    plt.title('Average contribution to total (moving only)')
    plt.tight_layout()
    plt.savefig(os.path.join(CHART_DIR, 'contribution_donut.png'), dpi=300)
    plt.close()

    # 6) 分段统计（每个运动段一个柱组）
    segs = find_motion_segments(t, total, gap_thresh=1.0)
    data_rows = []
    for si, (a,b) in enumerate(segs):
        seg = dict(
            segment=si+1,
            R2V_mean=float(np.nanmean(r2v[a:b+1])),
            PLN_mean=float(np.nanmean(pln[a:b+1])),
            V2R_mean=float(np.nanmean(v2r[a:b+1])),
            TOTAL_mean=float(np.nanmean(total[a:b+1])),
            R2V_p90=float(np.nanpercentile(r2v[a:b+1][np.isfinite(r2v[a:b+1])], 90)) if np.isfinite(r2v[a:b+1]).any() else np.nan,
            PLN_p90=float(np.nanpercentile(pln[a:b+1][np.isfinite(pln[a:b+1])], 90)) if np.isfinite(pln[a:b+1]).any() else np.nan,
            V2R_p90=float(np.nanpercentile(v2r[a:b+1][np.isfinite(v2r[a:b+1])], 90)) if np.isfinite(v2r[a:b+1]).any() else np.nan,
            TOTAL_p90=float(np.nanpercentile(total[a:b+1][np.isfinite(total[a:b+1])], 90)) if np.isfinite(total[a:b+1]).any() else np.nan,
        )
        data_rows.append(seg)
    df_seg = pd.DataFrame(data_rows)
    df_seg.to_csv(os.path.join(CHART_DIR, 'segment_stats.csv'), index=False)

    if not df_seg.empty:
        dfm = df_seg.melt(id_vars='segment', value_vars=['R2V_mean','PLN_mean','V2R_mean','TOTAL_mean'],
                          var_name='comp', value_name='mean_ms')
        comp_map2 = {'R2V_mean':'R2V','PLN_mean':'PLN','V2R_mean':'V2R','TOTAL_mean':'TOTAL'}
        dfm['comp'] = dfm['comp'].map(comp_map2)
        plt.figure(figsize=(max(6, 1.2*len(segs)), 4))
        sns.barplot(data=dfm, x='segment', y='mean_ms', hue='comp',
                    palette=[COLORS['R2V'],COLORS['PLN'],COLORS['V2R'],COLORS['TOTAL']])
        plt.xlabel('motion segment #')
        plt.ylabel('mean latency (ms)')
        plt.title('Per-segment mean latency (moving only)')
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(CHART_DIR, 'per_segment_bar_mean.png'), dpi=300)
        plt.close()

        # p90 分段柱状
        dfm2 = df_seg.melt(id_vars='segment', value_vars=['R2V_p90','PLN_p90','V2R_p90','TOTAL_p90'],
                           var_name='comp', value_name='p90_ms')
        comp_map3 = {'R2V_p90':'R2V','PLN_p90':'PLN','V2R_p90':'V2R','TOTAL_p90':'TOTAL'}
        dfm2['comp'] = dfm2['comp'].map(comp_map3)
        plt.figure(figsize=(max(6, 1.2*len(segs)), 4))
        sns.barplot(data=dfm2, x='segment', y='p90_ms', hue='comp',
                    palette=[COLORS['R2V'],COLORS['PLN'],COLORS['V2R'],COLORS['TOTAL']])
        plt.xlabel('motion segment #')
        plt.ylabel('p90 latency (ms)')
        plt.title('Per-segment p90 latency (moving only)')
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(CHART_DIR, 'per_segment_bar_p90.png'), dpi=300)
        plt.close()

    # 7) 相关性热力图
    df_corr = pd.DataFrame({
        'R2V': r2v, 'PLN': pln, 'V2R': v2r, 'TOTAL': total
    }).dropna()
    if len(df_corr) >= 5:
        corr = df_corr.corr()
        plt.figure(figsize=(4.8,4))
        sns.heatmap(corr, annot=True, fmt=".2f", cmap='vlag', vmin=-1, vmax=1, square=True,
                    cbar_kws={'shrink':0.8})
        plt.title('Correlation (moving only)')
        plt.tight_layout()
        plt.savefig(os.path.join(CHART_DIR, 'correlation_heatmap.png'), dpi=300)
        plt.close()

    # 8) 滚动统计（p50+p90带）时序对比（论文友好）
    plt.figure(figsize=(12,4))
    for name, arr in [('R2V', r2v), ('PLN', pln), ('V2R', v2r), ('TOTAL', total)]:
        tt, q10, q50, q90 = rolling_quantiles(t, arr, W=ROLL_W_S, S=ROLL_S_S, min_n=MIN_N)
        if tt.size == 0: continue
        plt.fill_between(tt - t0, q10, q90, color=COLORS[name], alpha=0.10, linewidth=0)
        plt.plot(tt - t0, q50, color=COLORS[name], lw=1.8, label=f'{name} p50')
    plt.xlabel('time since start (s)')
    plt.ylabel('latency (ms)')
    plt.title(f'Rolling median with 10–90% bands (W={ROLL_W_S}s, S={ROLL_S_S}s, moving only)')
    plt.grid(True, alpha=0.3)
    plt.legend(ncol=4)
    plt.tight_layout()
    plt.savefig(os.path.join(CHART_DIR, 'rolling_quantile_timeseries.png'), dpi=300)
    plt.close()

    print(f"[OK] charts saved to: {CHART_DIR}")

if __name__ == "__main__":
    main()