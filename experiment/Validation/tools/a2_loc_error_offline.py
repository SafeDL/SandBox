#!/usr/bin/env python3
# Validation/tools/a2_loc_error_offline.py
import argparse, os, json, math, glob
import pandas as pd
from pathlib import Path

def nearest_join(a, b, key='t', max_dt=0.05):
    # 最近邻配对（秒），a: GT, b: EST
    a = a.sort_values(key); b = b.sort_values(key)
    ai, bi = 0, 0; rows=[]
    while ai < len(a) and bi < len(b):
        ta = a.iloc[ai][key]; tb = b.iloc[bi][key]
        if abs(tb-ta) <= max_dt:
            rows.append({**a.iloc[ai].to_dict(), **{f"est_{k}":v for k,v in b.iloc[bi].to_dict().items()}})
            ai += 1; bi += 1
        elif tb < ta: bi += 1
        else: ai += 1
    return pd.DataFrame(rows)

def load_pose_csv(p):
    # 期望列: t(秒), x,y,z,yaw(弧度)[可选]
    df = pd.read_csv(p)
    # 尝试自动识别时间列
    for k in ['t','time','timestamp','timestamp_sec','timestamp_s','stamp_sec','timestamp_monotonic_ns']:
        if k in df.columns:
            if k.endswith('_ns'):
                df['t'] = df[k] * 1e-9
            else:
                df['t'] = df[k].astype(float)
            break
    if 't' not in df.columns: raise RuntimeError(f"{p} 未找到时间列")
    # 重命名位置
    rename={}
    if 'pose_x' in df.columns: rename['pose_x']='x'
    if 'pose_y' in df.columns: rename['pose_y']='y'
    if 'pose_z' in df.columns: rename['pose_z']='z'
    df = df.rename(columns=rename)
    for c in ['x','y']:
        if c not in df.columns: raise RuntimeError(f"{p} 未找到 {c} 列")
    if 'yaw' not in df.columns:
        df['yaw'] = 0.0
    return df[['t','x','y','yaw']].copy()

def main():
    ap = argparse.ArgumentParser(description="Offline A2 localization error from CSV")
    ap.add_argument("--session", required=True, help="Validation/sessions/<name> 会话目录")
    ap.add_argument("--dt-threshold", type=float, default=0.05, help="时间匹配阈值(秒)")
    ap.add_argument("--out", type=str, default="", help="输出 JSON 路径（默认写入会话目录）")
    args = ap.parse_args()

    sess = Path(args.session).resolve()
    gt_csv  = sess / "a2_gt.csv"
    est_csv = sess / "a2_est.csv"
    if not gt_csv.exists() or not est_csv.exists():
        print("未找到 a2_gt.csv / a2_est.csv。")
        print("提示：a) 在在线阶段导出 CSV；或 b) 后续从 bag 中解析 /ground_truth 与 /localization 话题重建 CSV。")
        return 1

    gt  = load_pose_csv(gt_csv)
    est = load_pose_csv(est_csv)
    df = nearest_join(gt, est, key='t', max_dt=args.dt_threshold)

    if df.empty:
        print("无匹配样本，请检查时间阈值或 CSV 时间戳单位。")
        return 2

    dx = df['est_x'] - df['x']
    dy = df['est_y'] - df['y']
    err = (dx*dx + dy*dy).pow(0.5)
    def ang_diff(a,b):
        d = (a-b + math.pi) % (2*math.pi) - math.pi
        return d
    yaw_err = (df['est_yaw'] - df['yaw']).apply(lambda d: ang_diff(d,0.0))

    metrics = {
        "samples": int(len(df)),
        "xy_rmse_m": float((err.pow(2).mean())**0.5),
        "xy_mae_m": float(err.abs().mean()),
        "xy_p50_m": float(err.quantile(0.5)),
        "xy_p90_m": float(err.quantile(0.90)),
        "xy_p95_m": float(err.quantile(0.95)),
        "xy_max_m": float(err.max()),
        "yaw_mae_deg": float(yaw_err.abs().mean()*180/math.pi),
        "yaw_p95_deg": float(yaw_err.abs().quantile(0.95)*180/math.pi)
    }

    out = Path(args.out) if args.out else (sess / "a2_metrics.json")
    with open(out,"w") as f: json.dump(metrics,f,indent=2)
    print(f"[OK] A2 metrics -> {out}")
    for k,v in metrics.items():
        print(f"{k}: {v}")
    return 0

if __name__=="__main__":
    raise SystemExit(main())