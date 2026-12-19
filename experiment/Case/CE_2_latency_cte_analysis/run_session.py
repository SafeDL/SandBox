#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import os
import sys
import json
import shutil
import subprocess
import re
from pathlib import Path
from datetime import datetime
import time

SCRIPT_DIR = Path(__file__).parent.resolve()
A1_SCRIPT = str((SCRIPT_DIR / "analyze_timing_data.py").resolve())
PLANNER_SCRIPT = str((SCRIPT_DIR / "planner_latency_analyzer.py").resolve())
V2R_SCRIPT = str((SCRIPT_DIR / "v2r_latency_analyzer.py").resolve())
FUSION_SCRIPT = str((SCRIPT_DIR / "fusion_cte_latency.py").resolve())

RESULTS_DIR = SCRIPT_DIR / "results"

# 仅按“类型”匹配，不绑定具体 ts；在 data/<ts_dir>/ 内按修改时间取最新一份
PATTERNS = dict(
    path_log        = r"^path_.*\.log$",
    traj_log        = r"^trajectory_.*\.log$",
    pose_log        = r"^(?:transformed_pose|pose)_.*\.log$",
    planner_csv     = r"^planner_timing_.*\.csv$",
    r2v_csv         = r"^r2v_latency_.*\.csv$",             # 若你的融合需要 r2v，请保留；否则可改为可选
    t2t3t4_csv      = r"^timing_t2_t3_t4_.*\.csv$",         # 仅在你希望触发 A1 流程时才会用到
    v2r_csv_modern  = r"^transceiver_latency_.*\.csv$",     # V2R 首选
    v2r_csv_legacy  = r"^v2r_latency_.*\.csv$",             # V2R 旧制
    seg_map_csv     = r"^seg_map_.*\.csv$",
    tracking_csv    = r"^tracking_error_.*\.csv$"
)

def ensure_exists(path, name):
    if not Path(path).exists():
        raise FileNotFoundError(f"{name} 不存在: {path}")

def run_subprocess(cmd, env=None, timeout_s=3600):
    print(f"[RUN] {' '.join(cmd)}")
    print(f"[DEBUG] Working directory: {os.getcwd()}")
    print(f"[DEBUG] Environment variables (delta): {env}")
    merged_env = os.environ.copy()
    if env:
        merged_env.update(env)
    merged_env["PYTHONHASHSEED"] = "0"
    merged_env["PYTHONUNBUFFERED"] = "1"
    merged_env["PYTHONIOENCODING"] = "utf-8"

    print(f"[DEBUG] Final command: {cmd}")
    print(f"[DEBUG] Merged env keys: {list(merged_env.keys())[:8]} ... (+{len(merged_env)-8} more)" if len(merged_env) > 8 else f"[DEBUG] Merged env keys: {list(merged_env.keys())}")

    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, env=merged_env, bufsize=1
    )

    last_output_time = datetime.now()
    heartbeat_interval = 30  # 心跳间隔30秒
    last_heartbeat = datetime.now()
    
    try:
        while True:
            line = proc.stdout.readline()
            current_time = datetime.now()
            if line:
                print(line.rstrip())
                last_output_time = current_time
            elif proc.poll() is not None:
                break
            else:
                if (current_time - last_heartbeat).total_seconds() >= heartbeat_interval:
                    elapsed = (current_time - last_output_time).total_seconds()
                    print(f"[heartbeat] 等待输出中... (已等待 {elapsed:.0f}s)")
                    last_heartbeat = current_time
                if (current_time - last_output_time).total_seconds() > timeout_s:
                    print(f"[timeout] 进程超时，强制终止")
                    proc.kill()
                    raise TimeoutError(f"子进程超时（{timeout_s}s）：{' '.join(cmd)}")
                time.sleep(0.1)
    except KeyboardInterrupt:
        print(f"[interrupt] 用户中断，正在终止进程...")
        proc.kill()
        raise
    finally:
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()

    if proc.returncode != 0:
        raise RuntimeError(f"命令执行失败({proc.returncode}): {' '.join(cmd)}")

def copy_in(src, dst_dir):
    dst_dir = Path(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)
    src_p = Path(src)
    dst_p = dst_dir / src_p.name
    if src_p.resolve() != dst_p.resolve():
        shutil.copy2(src_p, dst_p)
    return str(dst_p)

def find_by_pattern(roots, regex):
    regex_c = re.compile(regex)
    matched = []
    for root in roots:
        root_p = Path(root)
        if not root_p.exists():
            continue
        for p in root_p.iterdir():
            if p.is_file() and regex_c.search(p.name):
                matched.append(p)
    # 按修改时间逆序（最新优先）
    matched.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return [str(p) for p in matched]

def auto_discover(ts: str):
    if not ts:
        raise RuntimeError("必须指定 --timestamp（例如 20250812_181747）")

    session_root = SCRIPT_DIR / "data" / ts
    if not session_root.exists():
        raise RuntimeError(f"会话目录不存在: {session_root}")

    found = {}
    roots = [session_root]

    # 基本输入（在该目录内按类型取最新）
    for k in ["path_log","traj_log","pose_log","planner_csv","r2v_csv","t2t3t4_csv","seg_map_csv","tracking_csv"]:
        hits = find_by_pattern(roots, PATTERNS[k])
        if hits:
            if len(hits) > 1:
                print(f"[AUTO][{k}] 命中多份，按修改时间取最新：")
                for i, h in enumerate(hits[:5], 1):
                    try:
                        mtime = datetime.fromtimestamp(Path(h).stat().st_mtime).isoformat(timespec="seconds")
                    except Exception:
                        mtime = "unknown"
                    print(f"  {i}. {h} (mtime={mtime})")
                if len(hits) > 5:
                    print(f"  ... 共 {len(hits)} 个候选")
            found[k] = hits[0]

    # V2R 源：优先 transceiver_latency_*.csv；否则尝试 v2r_latency_*.csv（旧制）
    hits_modern = find_by_pattern(roots, PATTERNS["v2r_csv_modern"])
    if hits_modern:
        found["v2r_csv"] = hits_modern[0]
    else:
        hits_legacy = find_by_pattern(roots, PATTERNS["v2r_csv_legacy"])
        if hits_legacy:
            found["v2r_csv"] = hits_legacy[0]

    return found, ts, session_root

def find_latest_r2v_product(a1_dir: Path, raw_dir: Path) -> Path | None:
    candidates = sorted(a1_dir.glob("r2v_latency_*.csv"))
    if candidates:
        return candidates[-1]
    candidates = sorted(raw_dir.glob("r2v_latency_*.csv"))
    if candidates:
        return candidates[-1]
    analysis_dirs = sorted([p for p in RESULTS_DIR.iterdir() if p.is_dir() and p.name.startswith("analysis_")])
    for p in reversed(analysis_dirs):
        hits = sorted(p.glob("r2v_latency_*.csv"))
        if hits:
            return hits[-1]
    hits = sorted(RESULTS_DIR.glob("r2v_latency_*.csv"))
    if hits:
        return hits[-1]
    return None

def main():
    ap = argparse.ArgumentParser(description="One-click CTE×Latency fusion (per-session folder under data/)")
    ap.add_argument("--timestamp", required=True, help="会话时间戳（同 data/<timestamp>/ 目录名）")
    ap.add_argument("--window-ms", type=float, default=50.0, help="延迟对齐最近邻窗口（毫秒）")
    ap.add_argument("--strict-spatial", action="store_true", help="融合时启用严格空间约束")
    args = ap.parse_args()

    for path, name in [
        (A1_SCRIPT, "R2V 分析器 analyze_timing_data.py"),
        (PLANNER_SCRIPT, "Planner 分析器"),
        (V2R_SCRIPT, "V2R 分析器"),
        (FUSION_SCRIPT, "Fusion 融合脚本")
    ]:
        ensure_exists(path, name)

    discovered, key, session_root = auto_discover(args.timestamp)
    print("[AUTO] 发现的文件（仅在该目录内，按类型取最新）：")
    print(json.dumps(discovered, indent=2, ensure_ascii=False))

    # 必要输入检查（根据你的融合脚本最小需求）
    required = ["path_log","traj_log","pose_log","planner_csv","v2r_csv"]
    for k in required:
        if k not in discovered:
            raise RuntimeError(f"缺失必要输入 {k}，请将对应文件放入 {session_root}，文件名形如 {k.split('_')[0]}_*")

    # 输出目录
    session_dir = RESULTS_DIR / f"session_{key}"
    raw_dir = session_dir / "raw"
    a1_dir = session_dir / "a1_r2v"
    fusion_dir = session_dir / "fusion"
    raw_dir.mkdir(parents=True, exist_ok=True)
    a1_dir.mkdir(parents=True, exist_ok=True)
    fusion_dir.mkdir(parents=True, exist_ok=True)

    # 把发现的输入拷贝到 raw 快照
    inputs = {}
    for k, src in discovered.items():
        inputs[k] = copy_in(src, raw_dir)

    # 如果你需要基于 t2t3t4 生成 r2v，可在此触发 A1（可选逻辑）
    r2v_csv_for_fusion = None
    if "r2v_csv" in inputs:
        # 注意：这里的 r2v_csv 指“r2v_latency_*.csv”，用于融合的 R2V 度量；若你的融合脚本不需要它，可忽略
        r2v_csv_for_fusion = inputs["r2v_csv"]
        print(f"[INFO] 使用 R2V CSV: {r2v_csv_for_fusion}")
    elif "t2t3t4_csv" in inputs:
        print("[INFO] 发现 timing_t2_t3_t4_*，尝试生成 r2v_latency_*.csv")
        try:
            run_subprocess([sys.executable, A1_SCRIPT, inputs["t2t3t4_csv"], "--outdir", str(a1_dir)])
        except RuntimeError:
            run_subprocess([sys.executable, A1_SCRIPT, inputs["t2t3t4_csv"], "--outdir", str(a1_dir)])
        product = find_latest_r2v_product(a1_dir, raw_dir)
        if product is None:
            raise RuntimeError("A1 完成但未找到 r2v_latency_*.csv 产物")
        r2v_csv_for_fusion = copy_in(product, a1_dir)
        print(f"[A1] 使用 R2V CSV: {r2v_csv_for_fusion}")

    # V2R 来源（现代或旧制）
    if "v2r_csv" in inputs:
        v2r_csv = inputs["v2r_csv"]  # 可能是 transceiver_latency_* 或 v2r_latency_*
        print(f"[INFO] 使用 V2R CSV: {v2r_csv}")
    else:
        raise RuntimeError("缺少 V2R 来源（需要 transceiver_latency_*.csv 或 v2r_latency_*.csv）")

    # 组装 Fusion 命令（以 ros_time 为主轴对齐）
    fusion_cmd = [
        sys.executable, FUSION_SCRIPT,
        "--path-log", inputs["path_log"],
        "--traj-log", inputs["traj_log"],
        "--pose-log", inputs["pose_log"],
        "--planner-csv", inputs["planner_csv"],
        "--v2r-csv", v2r_csv,
        "--outdir", str(fusion_dir),
        "--window-ms", str(args.window_ms)
    ]

    if r2v_csv_for_fusion:
        fusion_cmd += ["--r2v-csv", r2v_csv_for_fusion]
    if "tracking_csv" in inputs:
        fusion_cmd += ["--tracking-csv", inputs["tracking_csv"]]
    if "seg_map_csv" in inputs:
        fusion_cmd += ["--seg-map-csv", inputs["seg_map_csv"]]
    if args.strict_spatial:
        fusion_cmd += ["--strict-spatial"]

    run_subprocess(fusion_cmd, env={"MPLBACKEND": "Agg"}, timeout_s=3600)

    manifest = {
        "session_id": key,
        "created_at": datetime.now().isoformat(),
        "paths": {
            "session_dir": str(session_dir),
            "raw_dir": str(raw_dir),
            "a1_dir": str(a1_dir),
            "fusion_dir": str(fusion_dir)
        },
        "inputs": inputs,
        "notes": {
            "autodiscovery_root": str(session_root),
            "selection_policy": "同类型按修改时间最新一份",
            "v2r_method": "优先使用 transceiver_latency_*.csv；若缺失则回退到 v2r_latency_*.csv（旧制）"
        }
    }
    (session_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[OK] 本次会话所有产物位于: {session_dir}\n")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())