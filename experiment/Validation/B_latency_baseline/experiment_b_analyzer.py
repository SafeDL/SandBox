#!/usr/bin/env python3
# Validation/B_latency_baseline/experiment_b_analyzer.py
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import argparse, os, json
from datetime import datetime

# Colorblind-friendly palette (Okabe–Ito)
CBLUE  = "#0173B2"  # R2V
CGREEN = "#029E73"  # Planner
CORANGE= "#D55E00"  # V2R
CRED   = "#CC3311"  # Theoretical band/lines
CGREY  = "#666666"

def stats(series: pd.Series) -> dict:
  x = series.dropna().astype(float).values
  return dict(
    count=int(x.size),
    mean=float(np.mean(x)) if x.size else 0.0,
    median=float(np.median(x)) if x.size else 0.0,
    std=float(np.std(x)) if x.size else 0.0,
    min=float(np.min(x)) if x.size else 0.0,
    max=float(np.max(x)) if x.size else 0.0,
    p5=float(np.percentile(x, 5)) if x.size else 0.0,
    p95=float(np.percentile(x, 95)) if x.size else 0.0,
    p99=float(np.percentile(x, 99)) if x.size else 0.0,
  )

def clamp_nonneg(x): return max(0.0, float(x))

def set_paper_style():
  plt.style.use("default")
  plt.rcParams.update({
    "figure.figsize": (12, 4.5),
    "figure.dpi": 100,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.05,
    "font.size": 11,               # 论文友好字号
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "legend.fontsize": 10,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "axes.spines.right": False,
    "axes.spines.top": False,
  })

class ExperimentBAnalyzer:
  def __init__(self, r2v_csv, tracking_csv, v2r_csv=None, planner_csv=None,
               outdir="results", title_suffix="", fig_format="pdf", dpi=600,
               compare_results=None):
    self.ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    base = os.path.dirname(os.path.abspath(__file__))
    self.results_dir = os.path.join(base, outdir, f"experiment_b_{self.ts}")
    os.makedirs(self.results_dir, exist_ok=True)

    self.r2v_csv = r2v_csv
    self.v2r_csv = v2r_csv
    self.tracking_csv = tracking_csv
    self.planner_csv = planner_csv

    self.title_suffix = f" — {title_suffix}" if title_suffix else ""
    self.fig_format = fig_format.lower()
    self.dpi = int(dpi)
    self.compare_results_path = compare_results
    self.baseline = None

    set_paper_style()
    self._load_data()
    if self.compare_results_path and os.path.exists(self.compare_results_path):
      try:
        with open(self.compare_results_path, "r", encoding="utf-8") as f:
          self.baseline = json.load(f)
      except Exception as e:
        print(f"Warning: failed to load compare-results: {e}")
        self.baseline = None

  def _load_data(self):
    # A1: R2V
    self.r2v = pd.read_csv(self.r2v_csv)
    if "r2v_total_latency_ms" not in self.r2v.columns:
      raise ValueError("A1 R2V CSV lacks column r2v_total_latency_ms")

    # V2R
    if self.v2r_csv:
      self.v2r = pd.read_csv(self.v2r_csv)
      if "v2r_latency_ms" not in self.v2r.columns:
        raise ValueError("V2R CSV lacks column v2r_latency_ms (from v2r_latency_analyzer)")
    else:
      self.v2r = pd.DataFrame(columns=["v2r_latency_ms"])

    # Planner (optional)
    if self.planner_csv and os.path.exists(self.planner_csv):
      self.planner = pd.read_csv(self.planner_csv)
      if "planner_delay_ms" not in self.planner.columns:
        raise ValueError("Planner CSV lacks column planner_delay_ms")
      if "valid" in self.planner.columns:
        self.planner = self.planner[self.planner["valid"] == True]
    else:
      self.planner = None

    # Tracking error
    self.trk = pd.read_csv(self.tracking_csv)
    if "longitudinal_error_m" not in self.trk.columns or "elapsed_time_s" not in self.trk.columns:
      raise ValueError("Tracking CSV lacks longitudinal_error_m or elapsed_time_s")
    if "test_active" in self.trk.columns:
      self.trk = self.trk[self.trk["test_active"] == True].copy()

  def analyze_latencies(self):
    r2v_stats = stats(self.r2v["r2v_total_latency_ms"])
    v2r_stats = stats(self.v2r["v2r_latency_ms"]) if self.v2r.shape[0] > 0 else \
      dict(count=0, mean=0.0, median=0.0, std=0.0, min=0.0, max=0.0, p5=0.0, p95=0.0, p99=0.0)

    if self.planner is not None and len(self.planner) > 0:
      pl_stats = stats(self.planner["planner_delay_ms"])
    else:
      # estimated planner delay (for illustration when missing data)
      mu, sd = 20.0, 5.0
      pl_stats = dict(count=0, mean=mu, median=mu, std=sd, min=mu-3*sd, max=mu+3*sd,
                      p5=mu-1.64*sd, p95=mu+1.64*sd, p99=mu+2.33*sd)

    for k in ["p5", "min"]:
      r2v_stats[k] = clamp_nonneg(r2v_stats[k])
      v2r_stats[k] = clamp_nonneg(v2r_stats[k])
      pl_stats[k]  = clamp_nonneg(pl_stats[k])

    total_mean = r2v_stats["mean"] + pl_stats["mean"] + v2r_stats["mean"]
    total_p5   = clamp_nonneg(r2v_stats["p5"]  + pl_stats["p5"]  + v2r_stats["p5"])
    total_p95  = clamp_nonneg(r2v_stats["p95"] + pl_stats["p95"] + v2r_stats["p95"])

    self.lat = dict(r2v=r2v_stats, v2r=v2r_stats, planner=pl_stats,
                    total=dict(mean=total_mean, p5=total_p5, p95=total_p95))

    print("\nLatency stats (ms)")
    for name, st in [("R2V(A1)", r2v_stats), ("V2R", v2r_stats), ("Planner", pl_stats)]:
      print(f"  {name:<10} mean={st['mean']:.2f}  p95={st['p95']:.2f}  count={st['count']}")
    print(f"  {'Total':<10} mean={total_mean:.2f}  p5={total_p5:.2f}  p95={total_p95:.2f}")

  def analyze_baseline(self):
    if self.trk.empty:
      print("Warning: tracking error is empty, skip B4.")
      self.err = None
      return

    if "target_velocity_ms" in self.trk.columns and self.trk["target_velocity_ms"].notna().any():
      v = float(self.trk["target_velocity_ms"].iloc[0])
    elif "velocity_ms" in self.trk.columns and self.trk["velocity_ms"].notna().any():
      v = float(self.trk["velocity_ms"].mean())
    else:
      v = 0.5

    total_ms  = self.lat["total"]["mean"]
    total_p5  = self.lat["total"]["p5"]
    total_p95 = self.lat["total"]["p95"]

    theory_m   = v * (total_ms/1000.0)
    theory_low = v * (total_p5/1000.0)
    theory_high= v * (total_p95/1000.0)

    actual = self.trk["longitudinal_error_m"].astype(float)
    err_mean = float(actual.mean())
    err_std  = float(actual.std())
    ratio    = err_mean / theory_m if theory_m > 1e-9 else 0.0

    self.err = dict(
      v=v, total_ms=total_ms, total_p5=total_p5, total_p95=total_p95,
      theory_m=theory_m, theory_band=[theory_low, theory_high],
      actual_mean=err_mean, actual_std=err_std, agreement_ratio=ratio,
      samples=int(actual.size)
    )

    print("\nB4 longitudinal error baseline:")
    print(f"  v={v:.3f} m/s, ΔT_total(mean)={total_ms:.2f} ms → theory={theory_m:.6f} m")
    print(f"  measured mean={err_mean:.6f} m, std={err_std:.6f} m, agreement ratio={ratio:.3f}")

  def _savefig(self, fig, basename):
    path = os.path.join(self.results_dir, f"{basename}.{self.fig_format}")
    fig.savefig(path, dpi=self.dpi, bbox_inches="tight")
    return path

  def plots_and_report(self, show=False):
    # Fig 1: End-to-end latency composition (means)
    fig1, ax1 = plt.subplots(figsize=(10, 3.8))
    a, b, c = self.lat["r2v"]["mean"], self.lat["planner"]["mean"], self.lat["v2r"]["mean"]
    ax1.barh(["ΔT_total"], [a], color=CBLUE,  label="R2V")
    ax1.barh(["ΔT_total"], [b], left=[a], color=CGREEN, label="Planner")
    ax1.barh(["ΔT_total"], [c], left=[a+b], color=CORANGE, label="V2R")
    ax1.set_xlabel("Latency (ms)")
    ax1.set_title("End-to-end Latency Composition" + self.title_suffix)
    ax1.legend(loc="upper left", frameon=False)
    ax1.grid(alpha=0.25)

    # annotate values
    def annotate(ax, left, width, y, text, color="white"):
      if width <= 0: return
      x = left + width/2.0
      if width >= 16:
        ax.text(x, y, text, ha="center", va="center", color="white", fontsize=10, fontweight="bold")
      else:
        ax.text(left+width+1.0, y, text, ha="left", va="center", color=CGREY, fontsize=9)

    annotate(ax1, 0, a, 0, f"{a:.1f}")
    annotate(ax1, a, b, 0, f"{b:.1f}")
    annotate(ax1, a+b, c, 0, f"{c:.1f}")

    fn1 = self._savefig(fig1, "stacked_latency")
    plt.close(fig1)

    # Fig 2: Longitudinal error time series vs theoretical band
    if self.err is not None and not self.trk.empty:
      fig2, ax2 = plt.subplots(figsize=(12, 3.8))
      t = self.trk["elapsed_time_s"].astype(float).values
      y = self.trk["longitudinal_error_m"].astype(float).values

      # optional smoothing for display
      if y.size >= 50:
        win = max(5, y.size // 100)
        y_smooth = pd.Series(y).rolling(window=win, center=True).mean().to_numpy()
      else:
        y_smooth = y

      band_lo, band_hi = self.err["theory_band"]
      ax2.fill_between([t.min(), t.max()], band_lo, band_hi, color=CRED, alpha=0.12,
                       label="Theoretical band (p5–p95)")
      ax2.plot(t, y, color=CBLUE, lw=1.0, alpha=0.6, label="Measured error")
      if np.isfinite(y_smooth).any():
        ax2.plot(t, y_smooth, color=CBLUE, lw=1.5, alpha=0.9, label="Measured (smoothed)")

      ax2.axhline(self.err["theory_m"], color=CRED, ls="-.", lw=1.2, label=f"Theoretical mean = {self.err['theory_m']:.4f} m")
      ax2.axhline(self.err["actual_mean"], color=CGREEN, ls=":", lw=1.2, label=f"Measured mean = {self.err['actual_mean']:.4f} m")

      ax2.set_xlabel("Time (s)")
      ax2.set_ylabel("Longitudinal error (m)")
      ax2.set_title("Longitudinal Error vs Theoretical Band" + self.title_suffix)
      ax2.legend(loc="best", frameon=False)
      ax2.grid(alpha=0.25)
      fn2 = self._savefig(fig2, "error_timeseries")
      plt.close(fig2)
    else:
      fn2 = None

    # Optional Fig 3: baseline vs ours (stacked)
    fn3 = None
    if self.baseline and "latencies" in self.baseline:
      try:
        b_lat = self.baseline["latencies"]
        ba, bb, bc = b_lat["r2v"]["mean"], b_lat["planner"]["mean"], b_lat["v2r"]["mean"]
        oa, ob, oc = a, b, c

        fig3, ax3 = plt.subplots(figsize=(8.5, 4.0))
        y = np.array([0, 1])
        ax3.barh(y[0], ba, color=CBLUE); ax3.barh(y[0], bb, left=ba, color=CGREEN); ax3.barh(y[0], bc, left=ba+bb, color=CORANGE)
        ax3.barh(y[1], oa, color=CBLUE); ax3.barh(y[1], ob, left=oa, color=CGREEN); ax3.barh(y[1], oc, left=oa+ob, color=CORANGE)
        ax3.set_yticks(y, ["Baseline", "Ours"])
        ax3.set_xlabel("Latency (ms)")
        ax3.set_title("E2E Latency: Baseline vs Ours" + self.title_suffix)
        ax3.legend(["R2V","Planner","V2R"], loc="upper left", frameon=False)
        ax3.grid(alpha=0.25)
        # annotate totals
        ax3.text(ba+bb+bc+1, y[0], f"{ba+bb+bc:.1f}", va="center", color=CGREY)
        ax3.text(oa+ob+oc+1, y[1], f"{oa+ob+oc:.1f}", va="center", color=CGREY)
        fn3 = self._savefig(fig3, "baseline_vs_ours")
        plt.close(fig3)
      except Exception as e:
        print(f"Warn: compare plot failed: {e}")

    # JSON + report.md（保持原中文）
    meta = dict(
      r2v_file=os.path.basename(self.r2v_csv),
      v2r_file=os.path.basename(self.v2r_csv) if self.v2r_csv else None,
      planner_file=os.path.basename(self.planner_csv) if self.planner_csv else None,
      tracking_file=os.path.basename(self.tracking_csv),
      generated_at=self.ts
    )
    out = dict(metadata=meta, latencies=self.lat, baseline=self.err)
    json_path = os.path.join(self.results_dir, "results.json")
    with open(json_path, "w", encoding="utf-8") as f:
      json.dump(out, f, indent=2, ensure_ascii=False)

    md = os.path.join(self.results_dir, "report.md")
    with open(md, "w", encoding="utf-8") as f:
      f.write(f"# Experiment B 报告（{self.ts}）\n\n")
      f.write("## 延迟统计（ms）\n\n")
      for name, st in [("R2V(A1)", self.lat["r2v"]), ("V2R", self.lat["v2r"]), ("Planner", self.lat["planner"])]:
        f.write(f"- {name}: mean={st['mean']:.2f}, p95={st['p95']:.2f}, count={st['count']}\n")
      f.write(f"- Total: mean={self.lat['total']['mean']:.2f}, p5={self.lat['total']['p5']:.2f}, p95={self.lat['total']['p95']:.2f}\n\n")
      if self.err is not None:
        f.write("## 纵向误差基线\n\n")
        f.write(f"- v={self.err['v']:.3f} m/s, 理论={self.err['theory_m']:.6f} m, 实测均值={self.err['actual_mean']:.6f} m, 一致性比={self.err['agreement_ratio']:.3f}\n")
      f.write("\n## 图表\n")
      f.write(f"- Stacked latency: stacked_latency.{self.fig_format}\n")
      if fn2: f.write(f"- Error time series: error_timeseries.{self.fig_format}\n")
      if fn3: f.write(f"- Baseline vs Ours: baseline_vs_ours.{self.fig_format}\n")
    print(f"\nOutput dir: {self.results_dir}")
    if show: plt.show()

def main():
  ap = argparse.ArgumentParser(description="Experiment B analyzer (A1 R2V + current V2R + Planner)")
  ap.add_argument("a1_r2v_csv", help="A1-exported R2V CSV (must contain r2v_total_latency_ms)")
  ap.add_argument("tracking_error_csv", help="Tracking error CSV (from intelligent_tracking_error_measurer)")
  ap.add_argument("--v2r-csv", help="V2R CSV (from v2r_latency_analyzer)", default=None)
  ap.add_argument("--planner-csv", help="Planner CSV (optional)", default=None)
  ap.add_argument("--title-suffix", help="Extra title info (scenario, speed, etc.)", default="")
  ap.add_argument("--figure-format", choices=["pdf","svg","png"], default="pdf")
  ap.add_argument("--dpi", type=int, default=600)
  ap.add_argument("--compare-results", help="Path to a baseline results.json to compare with", default=None)
  ap.add_argument("--show-plots", action="store_true")
  args = ap.parse_args()

  ana = ExperimentBAnalyzer(
    args.a1_r2v_csv, args.tracking_error_csv,
    args.v2r_csv, args.planner_csv,
    title_suffix=args.title_suffix,
    fig_format=args.figure_format, dpi=args.dpi,
    compare_results=args.compare_results
  )
  ana.analyze_latencies()
  ana.analyze_baseline()
  ana.plots_and_report(show=args.show_plots)
  return 0

if __name__ == "__main__":
  raise SystemExit(main())