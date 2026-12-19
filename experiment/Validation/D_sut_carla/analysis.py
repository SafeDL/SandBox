#!/usr/bin/env python3
#python3 analysis.py --input ./validation_log.csv --outdir ./figs
#!/usr/bin/env python3
import argparse, os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def to_numeric(df, cols):
    for c in cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors='coerce')
    return df

def integrity_by_runs(sensor_df, min_run_len=20):
    # 只用有效 seq
    v = pd.to_numeric(sensor_df['seq'], errors='coerce').dropna().astype(np.int64)
    if len(v) == 0:
        print('[WARN] No valid seq values.'); return
    # 按接收时间排序（若无接收时间列，按索引顺序）
    ordered = sensor_df.loc[v.index].copy()
    ordered = ordered.sort_values('wall_time_ns') if 'wall_time_ns' in ordered.columns else ordered
    seqs = pd.to_numeric(ordered['seq'], errors='coerce').astype(np.int64).values

    # 找断点：相邻差>1 或 <=0 视为新段
    diffs = np.diff(seqs, prepend=seqs[0])
    breaks = np.where((diffs <= 0) | (diffs > 1))[0]
    # 聚合段
    starts = [0] + list(breaks)
    runs = []
    for i in range(len(starts)):
        s = starts[i]
        e = starts[i+1] if i+1 < len(starts) else len(seqs)
        if e - s <= 0: continue
        run_seqs = seqs[s:e]
        run_len_recv = len(run_seqs)
        run_sent = int(run_seqs.max() - run_seqs.min() + 1)
        runs.append((s, e, int(run_seqs.min()), int(run_seqs.max()), run_len_recv, run_sent))

    total_recv = sum(r[4] for r in runs)
    total_sent = sum(r[5] for r in runs)
    total_loss = max(0, total_sent - total_recv)
    loss_rate = (total_loss / total_sent * 100.0) if total_sent > 0 else 0.0

    print('=== Data Interface Integrity (by contiguous seq runs) ===')
    for idx, (s,e,lo,hi,recv, sent) in enumerate(runs, 1):
        loss = max(0, sent - recv)
        lr = (loss/sent*100.0) if sent>0 else 0.0
        if recv >= min_run_len:
            print(f'Run#{idx}: seq[{lo}..{hi}] recv={recv}, sent={sent}, loss={loss} ({lr:.4f}%)')
    print(f'TOTAL : recv={total_recv}, sent={total_sent}, loss={total_loss} ({loss_rate:.4f}%)')

def robust_latency_ms(sensor_df, max_ms=500.0):
    # middleware_latency_ns 应该是 recv_wall_ns - send_wall_ns
    lat_ns = pd.to_numeric(sensor_df.get('middleware_latency_ns'), errors='coerce')
    lat_ms = (lat_ns.dropna().astype(np.float64) * 1e-6)
    # 只保留合理范围内的值
    lat_ms = lat_ms[(lat_ms >= 0) & (lat_ms <= max_ms)]
    return lat_ms.values

def plot_latency_hist(lat_ms, outpath):
    if len(lat_ms) == 0:
        print('[WARN] No valid latency samples after filtering.')
        return
    mean = np.mean(lat_ms); p95 = np.percentile(lat_ms, 95); p99 = np.percentile(lat_ms, 99)
    bins = max(20, int(np.sqrt(len(lat_ms))))
    plt.figure(figsize=(7,4))
    plt.hist(lat_ms, bins=bins, color='#4C78A8', alpha=0.9)
    plt.xlabel('End-to-end latency (ms)')
    plt.ylabel('Count')
    plt.title(f'ROS 2 transport latency (mean={mean:.3f} ms, p95={p95:.3f} ms, p99={p99:.3f} ms)')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(outpath, dpi=200)
    plt.close()
    print(f'[OK] {outpath} (n={len(lat_ms)}, mean={mean:.3f} ms, p95={p95:.3f}, p99={p99:.3f})')

def plot_sync_step(clk_df, outpath):
    # 仅保留有效数值
    clk = clk_df.dropna(subset=['wall_time_ns','sim_time_ns']).copy()
    if len(clk) < 2:
        print('[WARN] Not enough CLOCK_TICK samples.')
        return
    # 排序
    clk = clk.sort_values('wall_time_ns')
    # 相对时间
    w0 = clk['wall_time_ns'].iloc[0]
    s0 = clk['sim_time_ns'].iloc[0]
    wall_s = (clk['wall_time_ns'].values.astype(np.float64) - w0) * 1e-9
    sim_s  = (clk['sim_time_ns'].values.astype(np.float64) - s0) * 1e-9
    # 可选：剔除明显异常的 wall 间隔（> 1s 的大跳）对应点
    dw = np.diff(wall_s, prepend=wall_s[0])
    mask = np.ones_like(wall_s, dtype=bool)
    mask[1:] = (dw[1:] <= 1.0)  # 相邻点 wall 跳超过 1s 认为跨段，剔除
    wall_s = wall_s[mask]; sim_s = sim_s[mask]

    plt.figure(figsize=(8,4))
    plt.step(wall_s, sim_s, where='post')
    plt.xlabel('Elapsed Wall-clock (s)')
    plt.ylabel('Elapsed Simulation time (s)')
    plt.title('Synchronous mode: simulation vs wall-clock (relative)')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(outpath, dpi=200)
    plt.close()
    print(f'[OK] {outpath} (points={len(wall_s)})')

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--input', required=True)
    ap.add_argument('--outdir', default='.')
    ap.add_argument('--max-lat-ms', type=float, default=500.0, help='discard latency > this value (ms)')
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    df = pd.read_csv(args.input)
    to_numeric(df, ['wall_time_ns','sim_time_ns','seq','middleware_latency_ns'])

    # 分割事件
    clk = df[df['event']=='CLOCK_TICK'].copy()
    sensor = df[df['event']=='SENSOR_RECV'].copy()

    integrity_by_runs(sensor)

    # 延迟直方图（严格过滤）
    lat_ms = robust_latency_ms(sensor, max_ms=args.max_lat_ms)
    plot_latency_hist(lat_ms, os.path.join(args.outdir, 'middleware_latency_hist.png'))

    # 同步阶梯图（相对时间）
    plot_sync_step(clk, os.path.join(args.outdir, 'sync_mode_plot.png'))

if __name__ == '__main__':
    main()