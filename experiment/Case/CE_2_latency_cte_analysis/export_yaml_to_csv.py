#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# export_yaml_to_csv.py
# 将 path/trajectory/transformed_pose 的 YAML 导出为 CSV，并输出统一时间列 ros_time_epoch_s

import os
import numpy as np
import pandas as pd
import yaml

BASE_DIR = "./data/20250820_193054"
PATH_YAML = os.path.join(BASE_DIR, "path_20250820_192918.log")
TRAJ_YAML = os.path.join(BASE_DIR, "trajectory_20250820_192918.log")
POSE_YAML = os.path.join(BASE_DIR, "transformed_pose_20250820_192918.log")

def yaml_docs(path):
    with open(path, 'r') as f:
        for doc in yaml.load_all(f, Loader=yaml.CLoader):
            if doc is not None:
                yield doc

def get_epoch_from_header(header):
    try:
        sec = header.get('stamp', {}).get('sec', None)
        nsec = header.get('stamp', {}).get('nanosec', None)
        if sec is None or nsec is None:
            return np.nan
        return float(sec) + float(nsec) * 1e-9
    except Exception:
        return np.nan

def export_path_yaml(path_file, out_csv):
    rows = []
    for doc in yaml_docs(path_file):
        if not isinstance(doc, dict): continue
        header = doc.get('header', {}) or {}
        t_epoch = get_epoch_from_header(header)
        frame_id = header.get('frame_id', None)
        for idx, p in enumerate(doc.get('points', []) or []):
            pose = p.get('pose', {}) or {}
            pos = pose.get('position', {}) or {}
            ori = pose.get('orientation', {}) or {}
            rows.append({
                'ros_time_epoch_s': t_epoch,
                'frame_id': frame_id,
                'point_index': idx,
                'x': pos.get('x', np.nan),
                'y': pos.get('y', np.nan),
                'z': pos.get('z', np.nan),
                'qx': ori.get('x', np.nan),
                'qy': ori.get('y', np.nan),
                'qz': ori.get('z', np.nan),
                'qw': ori.get('w', np.nan),
                'longitudinal_velocity_mps': p.get('longitudinal_velocity_mps', np.nan),
                'lateral_velocity_mps': p.get('lateral_velocity_mps', np.nan),
                'heading_rate_rps': p.get('heading_rate_rps', np.nan),
            })
    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    print(f"[OK] Exported path CSV: {out_csv} rows={len(df)}")

def export_trajectory_yaml(traj_file, out_csv):
    rows = []
    for doc in yaml_docs(traj_file):
        if not isinstance(doc, dict): continue
        header = doc.get('header', {}) or {}
        t_epoch = get_epoch_from_header(header)
        frame_id = header.get('frame_id', None)
        for idx, p in enumerate(doc.get('points', []) or []):
            pose = p.get('pose', {}) or {}
            pos = pose.get('position', {}) or {}
            ori = pose.get('orientation', {}) or {}
            tfs = p.get('time_from_start', {}) or {}
            tfs_sec = float(tfs.get('sec', 0.0)) if 'sec' in tfs else 0.0
            tfs_nsec = float(tfs.get('nanosec', 0.0)) if 'nanosec' in tfs else 0.0
            rows.append({
                'ros_time_epoch_s': t_epoch,
                'frame_id': frame_id,
                'point_index': idx,
                'time_from_start_s': tfs_sec + tfs_nsec * 1e-9,
                'x': pos.get('x', np.nan),
                'y': pos.get('y', np.nan),
                'z': pos.get('z', np.nan),
                'qx': ori.get('x', np.nan),
                'qy': ori.get('y', np.nan),
                'qz': ori.get('z', np.nan),
                'qw': ori.get('w', np.nan),
                'longitudinal_velocity_mps': p.get('longitudinal_velocity_mps', np.nan),
                'lateral_velocity_mps': p.get('lateral_velocity_mps', np.nan),
                'acceleration_mps2': p.get('acceleration_mps2', np.nan),
                'heading_rate_rps': p.get('heading_rate_rps', np.nan),
            })
    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    print(f"[OK] Exported trajectory CSV: {out_csv} rows={len(df)}")

def export_transformed_pose_yaml(pose_file, out_csv):
    rows = []
    for doc in yaml_docs(pose_file):
        if not isinstance(doc, dict): continue
        header = doc.get('header', {}) or {}
        t_epoch = get_epoch_from_header(header)
        frame_id = header.get('frame_id', None)
        pose = doc.get('pose', {}).get('pose', {}) or {}
        pos = pose.get('position', {}) or {}
        ori = pose.get('orientation', {}) or {}
        rows.append({
            'ros_time_epoch_s': t_epoch,
            'frame_id': frame_id,
            'x': pos.get('x', np.nan),
            'y': pos.get('y', np.nan),
            'z': pos.get('z', np.nan),
            'qx': ori.get('x', np.nan),
            'qy': ori.get('y', np.nan),
            'qz': ori.get('z', np.nan),
            'qw': ori.get('w', np.nan),
        })
    df = pd.DataFrame(rows).sort_values('ros_time_epoch_s').reset_index(drop=True)
    df.to_csv(out_csv, index=False)
    print(f"[OK] Exported transformed_pose CSV: {out_csv} rows={len(df)}")

def main():
    if os.path.exists(PATH_YAML):
        export_path_yaml(PATH_YAML, PATH_YAML.replace(".log", ".csv"))
    else:
        print(f"[WARN] Missing: {PATH_YAML}")
    if os.path.exists(TRAJ_YAML):
        export_trajectory_yaml(TRAJ_YAML, TRAJ_YAML.replace(".log", ".csv"))
    else:
        print(f"[WARN] Missing: {TRAJ_YAML}")
    if os.path.exists(POSE_YAML):
        export_transformed_pose_yaml(POSE_YAML, POSE_YAML.replace(".log", ".csv"))
    else:
        print(f"[WARN] Missing: {POSE_YAML}")

if __name__ == "__main__":
    main()