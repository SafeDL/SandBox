#!/usr/bin/env python3
# Validation/tools/ab_analyze.py
import argparse, json, os, glob, math
from pathlib import Path
import pandas as pd
import numpy as np

def summarize_planner(csv_path):
    df = pd.read_csv(csv_path)
    ms = df['planner_delay_ms'].astype(float)
    return {
        "planner_n": int(len(ms)),
        "planner_ms_mean": float(ms.mean()),
        "planner_ms_p50": float(ms.quantile(0.5)),
        "planner_ms_p90": float(ms.quantile(0.9)),
        "planner_ms_p95": float(ms.quantile(0.95)),
        "planner_ms_p99": float(ms.quantile(0.99)),
        "planner_ms_max": float(ms.max())
    }

def summarize_tracking(csv_path):
    df = pd.read_csv(csv_path)
    # 仅统计 active 段（直线 + 速度满足）
    if 'test_active' in df.columns:
        df = df[df['test_active'].astype(str).isin(['True','true',True,1])]
    if 'longitudinal_error_m' not in df.columns or df.empty:
        return {"track_n":0}
    e = df['longitudinal_error_m'].astype(float).abs()
    return {
        "track_n": int(len(e)),
        "track_m_mean": float(e.mean()),
        "track_m_p50": float(e.quantile(0.5)),
        "track_m_p90": float(e.quantile(0.9)),
        "track_m_p95": float(e.quantile(0.95)),
        "track_m_max": float(e.max())
    }

def bootstrap_ci(arr, quant=0.5, iters=2000, seed=0):
    if len(arr)==0: return (None,None)
    rng = np.random.default_rng(seed)
    qs=[]
    for _ in range(iters):
        s = rng.choice(arr, size=len(arr), replace=True)
        qs.append(np.quantile(s, quant))
    return (float(np.quantile(qs, 0.025)), float(np.quantile(qs, 0.975)))

def mann_whitney(a, b):
    try:
        from scipy.stats import mannwhitneyu
        u, p = mannwhitneyu(a, b, alternative='two-sided')
        return float(u), float(p)
    except Exception:
        return None, None

def main():
    ap = argparse.ArgumentParser(description="A/B analysis over Validation/sessions/")
    ap.add_argument("--sessions-root", default="Validation/sessions", help="会话根目录")
    ap.add_argument("--outdir", default="Validation/ab_summary", help="输出目录")
    args = ap.parse_args()

    root = Path(args.sessions_root)
    outd = Path(args.outdir); outd.mkdir(parents=True, exist_ok=True)

    records=[]
    for sess in sorted(root.glob("*")):
        if not sess.is_dir(): continue
        meta = {}
        try:
            meta = json.load(open(sess/"metadata.json","r"))
        except Exception:
            meta = {"label":"U"}
        rec = {
            "session": sess.name,
            "label": meta.get("label","U"),
            "notes": meta.get("notes",""),
            "map": meta.get("map",""),
            "seed": meta.get("seed","")
        }
        # B: planner
        p_csv = sess/"b_planner.csv"
        if p_csv.exists():
            rec.update(summarize_planner(p_csv))
        # B: tracking
        t_csv = sess/"b_tracking.csv"
        if t_csv.exists():
            rec.update(summarize_tracking(t_csv))
        # A2 metrics（如果之前跑过 a2_loc_error_offline.py）
        a2m = sess/"a2_metrics.json"
        if a2m.exists():
            try:
                rec.update({f"a2_{k}":v for k,v in json.load(open(a2m)).items()})
            except Exception:
                pass

        records.append(rec)

    if not records:
        print("未找到会话数据。请先执行 pack_session.py 和 a2_loc_error_offline.py。")
        return 1

    df = pd.DataFrame(records)
    df.to_csv(outd/"per_session.csv", index=False)
    print(f"[OK] per-session -> {outd/'per_session.csv'}")

    # 分组统计
    def agg_block(df, label):
        out = {"label": label, "n_session": int(df.shape[0])}
        def s(col): return df[col].dropna().astype(float) if col in df.columns else pd.Series(dtype=float)
        # 规划延迟
        pm = s("planner_ms_mean"); pp95 = s("planner_ms_p95")
        # 跟踪误差
        tm = s("track_m_mean"); tp95 = s("track_m_p95")
        # A2 定位
        a2rmse = s("a2_xy_rmse_m")
        out.update({
            "planner_ms_mean_mean": float(pm.mean()) if not pm.empty else None,
            "planner_ms_p95_mean": float(pp95.mean()) if not pp95.empty else None,
            "track_m_mean_mean": float(tm.mean()) if not tm.empty else None,
            "track_m_p95_mean": float(tp95.mean()) if not tp95.empty else None,
            "a2_xy_rmse_m_mean": float(a2rmse.mean()) if not a2rmse.empty else None
        })
        return out

    gA = df[df['label']=="A"]; gB = df[df['label']=="B"]
    gs = [agg_block(gA,"A"), agg_block(gB,"B")]
    pd.DataFrame(gs).to_csv(outd/"group_stats.csv", index=False)
    print(f"[OK] group-stats -> {outd/'group_stats.csv'}")

    # 统计检验（示例：planner p95、track p95、a2 rmse）
    lines=[]
    def test_and_report(name, seriesA, seriesB):
        a = seriesA.dropna().astype(float).to_numpy()
        b = seriesB.dropna().astype(float).to_numpy()
        if len(a)==0 or len(b)==0: 
            lines.append(f"{name}: 数据不足"); return
        u,p = mann_whitney(a,b)
        ciA = bootstrap_ci(a, 0.95); ciB = bootstrap_ci(b, 0.95)
        lines.append(f"{name}: Mann-Whitney U={u}, p={p}")
        lines.append(f"  A p95 bootstrap 95% CI: {ciA}")
        lines.append(f"  B p95 bootstrap 95% CI: {ciB}")

    if "planner_ms_p95" in df.columns:
        test_and_report("Planner delay p95 (ms)", gA["planner_ms_p95"], gB["planner_ms_p95"])
    if "track_m_p95" in df.columns:
        test_and_report("Tracking error p95 (m)", gA["track_m_p95"], gB["track_m_p95"])
    if "a2_xy_rmse_m" in df.columns:
        # 这里用均值的差做参考
        a = gA["a2_xy_rmse_m"]; b = gB["a2_xy_rmse_m"]
        lines.append(f"A2 XY RMSE mean: A={a.mean()}, B={b.mean()} (样本分别 {a.count()}, {b.count()})")

    with open(outd/"significance.txt","w") as f:
        f.write("\n".join(lines))
    print(f"[OK] significance -> {outd/'significance.txt'}")
    return 0

if __name__=="__main__":
    raise SystemExit(main())