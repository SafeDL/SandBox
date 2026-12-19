#!/usr/bin/env python3
# Validation/tools/pack_session.py
import argparse, os, shutil, json, time, glob, pathlib, sys

def newest(path_glob):
    files = sorted(glob.glob(path_glob), key=os.path.getmtime)
    return files[-1] if files else ""

def smart_link_or_copy(src, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    try:
        if os.path.exists(dst): os.remove(dst)
        # 优先硬链接，其次软链接，最后复制
        os.link(src, dst)
    except Exception:
        try:
            os.symlink(os.path.abspath(src), dst)
        except Exception:
            shutil.copy2(src, dst)

def main():
    ap = argparse.ArgumentParser(description="Pack one session into Validation/sessions/<name>")
    ap.add_argument("--label", choices=["A","B"], required=True, help="实验标签 A/B")
    ap.add_argument("--name", type=str, default="", help="会话名（默认用当前时间戳）")
    ap.add_argument("--notes", type=str, default="", help="备注")
    ap.add_argument("--bag-dir", type=str, default="", help="A2 录包目录（可选，未填则自动找最近）")
    ap.add_argument("--planner-csv", type=str, default="", help="planner_timing CSV 路径（可选）")
    ap.add_argument("--tracking-csv", type=str, default="", help="tracking_error CSV 路径（可选）")
    ap.add_argument("--a2-gt-csv", type=str, default="", help="A2 地面真值 CSV（可选）")
    ap.add_argument("--a2-est-csv", type=str, default="", help="A2 在线定位 CSV（可选）")
    args = ap.parse_args()

    root = pathlib.Path(__file__).resolve().parents[1]  # Validation/
    a2_dir = root / "A_2_visual_location_error"
    b_dir  = root / "B_latency_baseline"
    sess_root = root / "sessions"
    sess_root.mkdir(parents=True, exist_ok=True)

    ts = time.strftime("%Y%m%d_%H%M%S")
    name = args.name or f"session_{ts}_{args.label}"
    out = sess_root / name
    out.mkdir(exist_ok=True)

    # 1) bag
    bag_dir = args.bag_dir
    if not bag_dir:
        # 找最近的 A2 bag 目录
        bags_glob = str(a2_dir / "bags" / "*")
        cand = newest(bags_glob)
        if cand and os.path.isdir(cand): bag_dir = cand
    if not bag_dir or not os.path.isdir(bag_dir):
        print("WARN: 未找到 A2 bag 目录，请用 --bag-dir 指定。")
    else:
        # 做一个 bag/ 目录的软链接或复制
        dst_bag = out / "bag"
        if dst_bag.exists(): shutil.rmtree(dst_bag)
        try:
            os.symlink(os.path.abspath(bag_dir), dst_bag)
        except Exception:
            shutil.copytree(bag_dir, dst_bag)
        print(f"[OK] bag -> {dst_bag}")

    # 2) B CSV
    planner_csv = args.planner_csv or newest(str(b_dir / "data" / "planner_timing_*.csv"))
    tracking_csv = args.tracking_csv or newest(str(b_dir / "data" / "tracking_error_*.csv"))
    if planner_csv and os.path.isfile(planner_csv):
        smart_link_or_copy(planner_csv, out / "b_planner.csv")
        print(f"[OK] planner CSV -> {out/'b_planner.csv'}")
    else:
        print("WARN: 未找到 planner_timing CSV")
    if tracking_csv and os.path.isfile(tracking_csv):
        smart_link_or_copy(tracking_csv, out / "b_tracking.csv")
        print(f"[OK] tracking CSV -> {out/'b_tracking.csv'}")
    else:
        print("WARN: 未找到 tracking_error CSV")

    # 3) A2 CSV（可选，若你在线已生成）
    if args.a2_gt_csv and os.path.isfile(args.a2_gt_csv):
        smart_link_or_copy(args.a2_gt_csv, out / "a2_gt.csv")
    if args.a2_est_csv and os.path.isfile(args.a2_est_csv):
        smart_link_or_copy(args.a2_est_csv, out / "a2_est.csv")

    # 4) metadata
    meta = {
        "label": args.label,
        "name": name,
        "timestamp": ts,
        "notes": args.notes,
        "map": os.environ.get("AW_MAP","unknown"),
        "seed": os.environ.get("SEED", ""),
        "host": os.environ.get("HOST",""),
        "tm_port": os.environ.get("TM_PORT",""),
    }
    with open(out/"metadata.json","w",encoding="utf-8") as f:
        json.dump(meta,f,indent=2,ensure_ascii=False)
    print(f"[OK] metadata -> {out/'metadata.json'}")

    print(f"\nSession packed at: {out}\n"
          f"请用 --label A/B 区分不同策略，后续汇总会按 label 聚合。")

if __name__ == "__main__":
    sys.exit(main())