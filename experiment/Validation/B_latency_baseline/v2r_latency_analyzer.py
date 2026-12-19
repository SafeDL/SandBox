#!/usr/bin/env python3
# Validation/B_latency_baseline/v2r_latency_analyzer.py
import pandas as pd
import numpy as np
import argparse, os, json
from datetime import datetime

def stats_dict(x: np.ndarray) -> dict:
  x = np.asarray(x, dtype=float)
  return dict(
    count=int(x.size),
    mean=float(np.mean(x)),
    median=float(np.median(x)),
    std=float(np.std(x)),
    min=float(np.min(x)),
    max=float(np.max(x)),
    p95=float(np.percentile(x, 95)),
    p99=float(np.percentile(x, 99)),
  )

def main():
  ap = argparse.ArgumentParser(description="V2R 延迟分析（基于日志 delay_ms/2）")
  ap.add_argument("timing_log", help="IntegratedControlPublisher 生成的 logs/timing_log_*.csv")
  ap.add_argument("--outdir", default="data", help="输出目录（默认 data/）")
  ap.add_argument("--rtt-min-ms", type=float, default=1.0, help="有效RTT下限（默认1ms）")
  ap.add_argument("--rtt-max-ms", type=float, default=500.0, help="有效RTT上限（默认500ms）")
  args = ap.parse_args()

  if not os.path.exists(args.timing_log):
    print(f"错误：找不到日志文件 {args.timing_log}")
    return 1

  df = pd.read_csv(args.timing_log)
  need_cols = {"event_type", "pc_time", "arduino_time", "delay_ms"}
  if not need_cols.issubset(df.columns):
    print(f"错误：日志缺少列 {need_cols - set(df.columns)}")
    return 1

  # 仅使用 CMD_SENT_BY_NRF（Arduino确认射频发送完成）
  ack_sent = df[df.event_type == "CMD_SENT_BY_NRF"].copy()
  ack_sent = ack_sent[np.isfinite(ack_sent.delay_ms)]
  # 合理范围过滤
  ack_sent = ack_sent[(ack_sent.delay_ms >= args.rtt_min_ms) & (ack_sent.delay_ms <= args.rtt_max_ms)]

  if ack_sent.empty:
    print("错误：未找到有效 CMD_SENT_BY_NRF 记录或 delay_ms 不在有效范围。")
    return 1

  # 单向 V2R 近似 = RTT/2
  ack_sent["v2r_latency_ms"] = ack_sent["delay_ms"] / 2.0

  # 输出逐条结果
  os.makedirs(args.outdir, exist_ok=True)
  ts = datetime.now().strftime("%Y%m%d_%H%M%S")
  out_csv = os.path.join(args.outdir, f"v2r_latency_{ts}.csv")
  ack_sent[["pc_time", "arduino_time", "delay_ms", "v2r_latency_ms"]].to_csv(out_csv, index=False)

  # 统计
  v2r_stats = stats_dict(ack_sent["v2r_latency_ms"].values)
  rtt_stats = stats_dict(ack_sent["delay_ms"].values)
  summary = {
    "metadata": {
      "timing_log": os.path.basename(args.timing_log),
      "generated_at": ts,
      "filters": {"rtt_min_ms": args.rtt_min_ms, "rtt_max_ms": args.rtt_max_ms},
      "count": v2r_stats["count"],
    },
    "statistics": {
      "v2r_one_way_ms": v2r_stats,
      "rtt_ms": rtt_stats,
    },
    "outputs": {"csv": os.path.basename(out_csv)},
  }
  out_json = os.path.join(args.outdir, f"v2r_latency_{ts}.json")
  with open(out_json, "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2, ensure_ascii=False)

  print("\nV2R(one-way) 统计（由 CMD_SENT_BY_NRF.delay_ms/2 计算）")
  for k, v in v2r_stats.items():
    print(f"  {k:>6}: {v:.2f} ms" if k != "count" else f"  {k:>6}: {v}")
  print(f"\n输出：\n  {out_csv}\n  {out_json}")
  return 0

if __name__ == "__main__":
  raise SystemExit(main())