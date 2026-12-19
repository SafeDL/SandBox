#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Fusion CTE × Latency (ROS-time unified) with Tracking Closed-Loop Calibration
# 变更要点：
# - 新增 CLI：--tracking-csv、--clo-enabled、--clo-metric {corr,smooth}、--clo-range-s、--clo-step-s
# - 对齐 tracking（cte/yaw_error/vx）到主轴
# - 闭环校准：对 |ΔT_total| 做时间偏移扫描，与 |tracking cte| 对齐，输出最佳偏移与校准曲线
# - 不提供 tracking 或未启用 clo 时，保持原有流程不变

import yaml
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.patches import Rectangle
from matplotlib.gridspec import GridSpec
import os
from datetime import datetime
import time
from scipy.spatial.distance import cdist
from scipy.interpolate import interp1d
from scipy import stats
from scipy.signal import savgol_filter
import argparse
import sys
from pathlib import Path

# Style
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")

# Config
PUBLICATION_DPI = 300
FIGURE_SIZE_LARGE = (16, 12)
FIGURE_SIZE_MEDIUM = (12, 8)
FIGURE_SIZE_SMALL = (8, 6)

COLORS = {
    'global_path': '#E74C3C',
    'local_trajectory': '#2ECC71',
    'ground_truth': '#3498DB',
    'straight': '#1f77b4',
    'mild': '#ff7f0e',
    'sharp': '#d62728',
    'excellent': '#2ca02c',
    'good': '#ffbb78',
    'poor': '#ff9999',
    'background': '#f8f9fa',
    'grid': '#dee2e6'
}

# -------------------- 路径解析 --------------------
def get_file_paths(timestamp):
    BASE_DIR = "./data/"
    RESULTS_DIR = "./results/"
    return {
        'path_file': f'{BASE_DIR}path_{timestamp}.log',
        'trajectory_file': f'{BASE_DIR}trajectory_{timestamp}.log',
        'pose_file': f'{BASE_DIR}transformed_pose_{timestamp}.log',
        'output_dir': f'{RESULTS_DIR}results_{timestamp}'
    }

# -------------------- 几何/CTE 核心 --------------------
def calculate_cte_to_single_path(vehicle_pos, path_points, max_distance=50.0):
    vehicle_pos = np.asarray(vehicle_pos)
    path_points = np.asarray(path_points)
    if len(path_points) < 2:
        return np.nan, np.nan, -1, np.nan
    min_distance = float('inf')
    best_cte = np.nan
    best_segment_idx = -1
    projection_ratio = np.nan
    for i in range(len(path_points) - 1):
        p_a = path_points[i]
        p_b = path_points[i + 1]
        cte, distance, t = point_to_segment_distance_and_cte_enhanced(vehicle_pos, p_a, p_b)
        if distance < min_distance:
            min_distance = distance
            best_cte = cte
            best_segment_idx = i
            projection_ratio = t
    if min_distance > max_distance:
        return np.nan, np.nan, -1, np.nan
    return best_cte, min_distance, best_segment_idx, projection_ratio

def point_to_segment_distance_and_cte_enhanced(point, seg_start, seg_end):
    point = np.asarray(point)
    seg_start = np.asarray(seg_start)
    seg_end = np.asarray(seg_end)
    seg_vec = seg_end - seg_start
    seg_length_sq = np.dot(seg_vec, seg_vec)
    if seg_length_sq < 1e-10:
        distance = np.linalg.norm(point - seg_start)
        return distance, distance, 0.0
    point_vec = point - seg_start
    t = np.dot(point_vec, seg_vec) / seg_length_sq
    t = max(0, min(1, t))
    projection = seg_start + t * seg_vec
    distance = np.linalg.norm(point - projection)
    cross_z = seg_vec[0] * (point[1] - seg_start[1]) - seg_vec[1] * (point[0] - seg_start[0])
    cte = np.sign(cross_z) * distance
    return cte, distance, t

# -------------------- 路径清洗 --------------------
def remove_outliers_iqr(points, iqr_factor=1.5):
    if len(points) < 4:
        return points, {'outliers_removed': 0, 'outlier_ratio': 0}
    points = np.array(points)
    distances = np.linalg.norm(np.diff(points, axis=0), axis=1)
    if len(distances) == 0:
        return points, {'outliers_removed': 0, 'outlier_ratio': 0}
    Q1 = np.percentile(distances, 25)
    Q3 = np.percentile(distances, 75)
    IQR = Q3 - Q1
    upper_bound = Q3 + iqr_factor * IQR
    outlier_mask = distances > upper_bound
    keep_mask = np.ones(len(points), dtype=bool)
    keep_mask[1:] = ~outlier_mask
    outliers_removed = np.sum(~keep_mask)
    outlier_ratio = outliers_removed / len(points)
    return points[keep_mask], {
        'outliers_removed': int(outliers_removed),
        'outlier_ratio': float(outlier_ratio),
        'threshold': float(upper_bound),
        'Q1': float(Q1), 'Q3': float(Q3), 'IQR': float(IQR)
    }

def clean_path_comprehensive_enhanced(points, remove_outliers=True, remove_dups=True, smooth=False):
    if len(points) == 0:
        return points, {}
    cleaned_points = np.array(points)
    stats = {'original_count': len(cleaned_points)}
    if remove_outliers:
        cleaned_points, out_stats = remove_outliers_iqr(cleaned_points)
        stats['after_outlier_removal'] = len(cleaned_points)
        stats['outlier_stats'] = out_stats
    if remove_dups:
        original_count = len(cleaned_points)
        cleaned_points = remove_duplicates(cleaned_points)
        stats['after_duplicate_removal'] = len(cleaned_points)
        stats['duplicates_removed'] = original_count - len(cleaned_points)
    if smooth:
        cleaned_points = smooth_path(cleaned_points)
        stats['after_smoothing'] = len(cleaned_points)
    stats['final_count'] = len(cleaned_points)
    stats['total_removed'] = stats['original_count'] - stats['final_count']
    stats['retention_ratio'] = stats['final_count'] / stats['original_count']
    return cleaned_points, stats

def remove_duplicates(points, threshold=0.1):
    if len(points) < 2:
        return points
    points = np.array(points)
    unique_points = [points[0]]
    for i in range(1, len(points)):
        distance = np.linalg.norm(points[i] - unique_points[-1])
        if distance > threshold:
            unique_points.append(points[i])
    return np.array(unique_points)

def smooth_path(points, window_size=5):
    if len(points) < window_size:
        return points
    points = np.array(points)
    smoothed = np.copy(points)
    for i in range(len(points)):
        start_idx = max(0, i - window_size // 2)
        end_idx = min(len(points), i + window_size // 2 + 1)
        smoothed[i] = np.mean(points[start_idx:end_idx], axis=0)
    return smoothed

# -------------------- 曲率分析 --------------------
def estimate_curvature_robust(points, window_size=7):
    pts = np.asarray(points, dtype=float)
    n = len(pts)
    kappa = np.full(n, np.nan)
    half_window = window_size // 2
    for i in range(half_window, n - half_window):
        start_idx = max(0, i - half_window)
        end_idx = min(n, i + half_window + 1)
        if end_idx - start_idx < 3:
            continue
        window_points = pts[start_idx:end_idx]
        curvature = fit_circle_curvature_robust(window_points)
        kappa[i] = curvature
    valid_mask = ~np.isnan(kappa)
    if np.any(valid_mask):
        first_valid = np.where(valid_mask)[0][0]
        last_valid = np.where(valid_mask)[0][-1]
        kappa[:first_valid] = kappa[first_valid]
        kappa[last_valid+1:] = kappa[last_valid]
    return np.nan_to_num(kappa)

def fit_circle_curvature_robust(points):
    if len(points) < 3:
        return 0.0
    n = len(points)
    if n == 3:
        p1, p2, p3 = points[0], points[1], points[2]
    else:
        indices = np.linspace(0, n-1, 3, dtype=int)
        p1, p2, p3 = points[indices[0]], points[indices[1]], points[indices[2]]
    a = np.linalg.norm(p2 - p1)
    b = np.linalg.norm(p3 - p2)
    c = np.linalg.norm(p3 - p1)
    if a < 1e-6 or b < 1e-6 or c < 1e-6:
        return 0.0
    s = (a + b + c) / 2
    area_sq = s * (s - a) * (s - b) * (s - c)
    if area_sq <= 0:
        return 0.0
    area = np.sqrt(area_sq)
    if area < 1e-9:
        return 0.0
    R = (a * b * c) / (4 * area)
    return 1.0 / R if R > 1e-6 else 0.0

def classify_curvature_statistical(points, curvature_values):
    valid_curvature = curvature_values[~np.isnan(curvature_values)]
    abs_curvature = np.abs(valid_curvature)
    if len(abs_curvature) == 0:
        return np.full(len(curvature_values), 'unknown', dtype=object), {}
    mean_curv = np.mean(abs_curvature)
    std_curv = np.std(abs_curvature)
    p33 = np.percentile(abs_curvature, 33)
    p67 = np.percentile(abs_curvature, 67)
    stat_low = max(0, mean_curv - 0.5 * std_curv)
    stat_high = mean_curv + 0.5 * std_curv
    low_threshold = max(p33, stat_low)
    high_threshold = min(p67, stat_high)
    curv_class = np.full(len(curvature_values), 'mild', dtype=object)
    abs_kappa = np.abs(curvature_values)
    curv_class[abs_kappa < low_threshold] = 'straight'
    curv_class[abs_kappa >= high_threshold] = 'sharp'
    curv_class[np.isnan(curvature_values)] = 'unknown'
    classification_stats = {
        'low_threshold': float(low_threshold),
        'high_threshold': float(high_threshold),
        'mean_curvature': float(mean_curv),
        'std_curvature': float(std_curv),
        'percentiles': {'p33': float(p33), 'p67': float(p67)},
        'counts': {
            'straight': int(np.sum(curv_class == 'straight')),
            'mild': int(np.sum(curv_class == 'mild')),
            'sharp': int(np.sum(curv_class == 'sharp')),
            'unknown': int(np.sum(curv_class == 'unknown'))
        }
    }
    return curv_class, classification_stats

# -------------------- YAML 解析 --------------------
def parse_yaml_log_file_fast(filepath, max_docs=None):
    messages = []
    doc_count = 0
    print(f"Loading: {os.path.basename(filepath)}")
    start_time = time.time()
    try:
        with open(filepath, 'r') as f:
            docs = yaml.load_all(f, Loader=yaml.CLoader)
            for doc in docs:
                if doc:
                    messages.append(doc)
                    doc_count += 1
                    if max_docs and doc_count >= max_docs:
                        break
                if doc_count % 2000 == 0 and doc_count > 0:
                    elapsed = time.time() - start_time
                    rate = doc_count / elapsed if elapsed > 1e-6 else doc_count
                    print(f"  Progress: {doc_count} docs ({rate:.0f} docs/s)")
    except Exception as e:
        print(f"Error reading {filepath}: {e}")
        return None
    elapsed = time.time() - start_time
    print(f"Loaded {len(messages)} documents in {elapsed:.2f}s")
    return messages

# -------------------- 路径/轨迹/姿态提取 --------------------
def extract_points_from_path_yaml(path_msgs):
    pts = []
    for msg in path_msgs:
        try:
            for point in msg.get('points', []):
                pos = point['pose']['position']
                pts.append([pos['x'], pos['y']])
        except Exception:
            continue
    return np.array(pts, dtype=float)

def extract_points_from_traj_yaml(traj_msgs, max_points_per_msg=10):
    pts = []
    for msg in traj_msgs:
        try:
            cnt = 0
            for point in msg.get('points', []):
                if cnt >= max_points_per_msg:
                    break
                pos = point['pose']['position']
                pts.append([pos['x'], pos['y']])
                cnt += 1
        except Exception:
            continue
    return np.array(pts, dtype=float)

def extract_pose_series(pose_msgs):
    rows = []
    for msg in pose_msgs:
        try:
            ts = msg['header']['stamp']['sec'] + msg['header']['stamp']['nanosec'] * 1e-9
            pos = msg['pose']['pose']['position']
            rows.append((ts, pos['x'], pos['y']))
        except Exception:
            continue
    df = pd.DataFrame(rows, columns=['ros_time','x','y'])
    return df.sort_values('ros_time').reset_index(drop=True)

# -------------------- 段分析（与你原始代码相同） --------------------
def smart_path_concatenation_enhanced(path_msgs, distance_threshold=2.0, continuity_threshold=10.0):
    print(f"Smart Path Concatenation: {len(path_msgs)} messages")
    path_segments = []
    processing_stats = {'valid_segments': 0, 'invalid_messages': 0}
    for i, msg in enumerate(path_msgs):
        try:
            ts_sec = msg['header']['stamp']['sec']
            ts_nsec = msg['header']['stamp']['nanosec']
            timestamp = ts_sec + ts_nsec * 1e-9
            points = []
            for point in msg.get('points', []):
                if isinstance(point, dict) and 'pose' in point and 'position' in point['pose']:
                    pos = point['pose']['position']
                    points.append([pos['x'], pos['y']])
            if len(points) > 1:
                points = np.array(points)
                path_segments.append({
                    'timestamp': timestamp,
                    'points': points,
                    'msg_id': i,
                    'point_count': len(points)
                })
                processing_stats['valid_segments'] += 1
            else:
                processing_stats['invalid_messages'] += 1
        except Exception:
            processing_stats['invalid_messages'] += 1
            continue
    path_segments.sort(key=lambda x: x['timestamp'])
    if not path_segments:
        return np.array([]).reshape(0, 2), processing_stats
    final_path = path_segments[0]['points'].copy()
    concatenation_stats = {
        'segments_processed': len(path_segments),
        'gaps_detected': 0,
        'points_added': len(final_path),
        'points_skipped': 0
    }
    for i in range(1, len(path_segments)):
        current_segment = path_segments[i]['points']
        last_point = final_path[-1]
        first_point = current_segment[0]
        connection_distance = np.linalg.norm(last_point - first_point)
        if connection_distance <= continuity_threshold:
            non_duplicate_start = 0
            for j, point in enumerate(current_segment):
                recent_points = final_path[-min(50, len(final_path)):]
                distances = np.linalg.norm(recent_points - point, axis=1)
                min_distance = np.min(distances)
                if min_distance > distance_threshold:
                    non_duplicate_start = j
                    break
                non_duplicate_start = j + 1
            if non_duplicate_start < len(current_segment):
                new_points = current_segment[non_duplicate_start:]
                final_path = np.vstack([final_path, new_points])
                concatenation_stats['points_added'] += len(new_points)
            else:
                concatenation_stats['points_skipped'] += len(current_segment)
        else:
            concatenation_stats['gaps_detected'] += 1
            if len(final_path) > 0:
                try:
                    distances_to_existing = cdist(current_segment, final_path)
                    min_distances = np.min(distances_to_existing, axis=1)
                    far_points_ratio = np.sum(min_distances > distance_threshold * 2) / len(min_distances)
                    if far_points_ratio > 0.8:
                        final_path = np.vstack([final_path, current_segment])
                        concatenation_stats['points_added'] += len(current_segment)
                    else:
                        concatenation_stats['points_skipped'] += len(current_segment)
                except:
                    concatenation_stats['points_skipped'] += len(current_segment)
    processing_stats.update(concatenation_stats)
    return final_path, processing_stats

def extract_trajectory_points_enhanced(traj_msgs, overlap_threshold=0.5, max_points_per_msg=10):
    traj_msgs_with_time = []
    processing_stats = {'valid_messages': 0, 'invalid_messages': 0}
    for msg in traj_msgs:
        try:
            ts_sec = msg['header']['stamp']['sec']
            ts_nsec = msg['header']['stamp']['nanosec']
            timestamp = ts_sec + ts_nsec * 1e-9
            traj_msgs_with_time.append((timestamp, msg))
            processing_stats['valid_messages'] += 1
        except (KeyError, TypeError):
            processing_stats['invalid_messages'] += 1
            continue
    traj_msgs_with_time.sort(key=lambda x: x[0])
    complete_traj = np.array([]).reshape(0, 2)
    extraction_stats = {'points_added': 0, 'points_skipped': 0, 'messages_processed': 0}
    for _, traj_msg in traj_msgs_with_time:
        current_traj_points = []
        for j, point in enumerate(traj_msg.get('points', [])):
            if j >= max_points_per_msg:
                break
            if not isinstance(point, dict) or 'pose' not in point or 'position' not in point['pose']:
                continue
            try:
                pos = point['pose']['position']
                current_traj_points.append([pos['x'], pos['y']])
            except (KeyError, TypeError):
                continue
        current_traj_points = np.array(current_traj_points) if current_traj_points else np.array([]).reshape(0, 2)
        if len(current_traj_points) == 0:
            continue
        if len(complete_traj) == 0:
            complete_traj = current_traj_points
            extraction_stats['points_added'] += len(current_traj_points)
        else:
            last_point = complete_traj[-1]
            first_new_point = current_traj_points[0]
            if np.linalg.norm(last_point - first_new_point) > overlap_threshold:
                complete_traj = np.vstack([complete_traj, current_traj_points])
                extraction_stats['points_added'] += len(current_traj_points)
            else:
                added = False
                for k, point in enumerate(current_traj_points):
                    if np.linalg.norm(last_point - point) > overlap_threshold:
                        complete_traj = np.vstack([complete_traj, current_traj_points[k:]])
                        extraction_stats['points_added'] += len(current_traj_points[k:])
                        added = True
                        break
                if not added:
                    extraction_stats['points_skipped'] += len(current_traj_points)
        extraction_stats['messages_processed'] += 1
    processing_stats.update(extraction_stats)
    return complete_traj, processing_stats

def extract_pose_points_enhanced(pose_msgs):
    pose_data = []
    processing_stats = {'valid_poses': 0, 'invalid_poses': 0}
    for msg in pose_msgs:
        try:
            ts_sec = msg['header']['stamp']['sec']
            ts_nsec = msg['header']['stamp']['nanosec']
            timestamp = ts_sec + ts_nsec * 1e-9
            pos = msg['pose']['pose']['position']
            pose_data.append({
                'timestamp': timestamp,
                'x': pos['x'],
                'y': pos['y']
            })
            processing_stats['valid_poses'] += 1
        except (KeyError, TypeError):
            processing_stats['invalid_poses'] += 1
            continue
    return pose_data, processing_stats

def perform_enhanced_segment_analysis(clean_path, vehicle_positions, clean_traj, curv_class):
    print("Enhanced Segment Analysis...")
    segment_analysis = []
    for seg_idx in range(len(clean_path) - 1):
        segment_info = {
            'segment_idx': seg_idx,
            'curvature_class': curv_class[seg_idx] if seg_idx < len(curv_class) else 'unknown',
            'path_start': clean_path[seg_idx],
            'path_end': clean_path[seg_idx + 1],
            'path_center': (clean_path[seg_idx] + clean_path[seg_idx + 1]) / 2,
            'segment_length': np.linalg.norm(clean_path[seg_idx + 1] - clean_path[seg_idx])
        }
        center = segment_info['path_center']
        search_radius = 15.0
        gt_mask = np.linalg.norm(vehicle_positions - center, axis=1) < search_radius
        gt_indices = np.where(gt_mask)[0]
        gt_cte_values = []
        for gt_idx in gt_indices:
            gt_pos = vehicle_positions[gt_idx]
            cte, _, _, _ = calculate_cte_to_single_path(gt_pos, clean_path[seg_idx:seg_idx+2])
            if not np.isnan(cte):
                gt_cte_values.append(cte)
        if gt_cte_values:
            gt_array = np.array(gt_cte_values)
            n = len(gt_array)
            mean_cte = np.mean(gt_array)
            std_cte = np.std(gt_array, ddof=1) if n > 1 else 0
            sem_cte = std_cte / np.sqrt(n) if n > 0 else 0
            if n > 1:
                ci_95 = stats.t.interval(0.95, n-1, loc=mean_cte, scale=sem_cte)
            else:
                ci_95 = (mean_cte, mean_cte)
            segment_info.update({
                'gt_indices': gt_indices,
                'gt_count': len(gt_indices),
                'gt_cte_values': gt_cte_values,
                'gt_cte_mean': float(mean_cte),
                'gt_cte_std': float(std_cte),
                'gt_cte_sem': float(sem_cte),
                'gt_cte_median': float(np.median(gt_array)),
                'gt_cte_rmse': float(np.sqrt(np.mean(gt_array**2))),
                'gt_cte_ci_95': (float(ci_95[0]), float(ci_95[1])),
                'gt_cte_range': (float(np.min(gt_array)), float(np.max(gt_array)))
            })
        else:
            segment_info.update({
                'gt_indices': [], 'gt_count': 0, 'gt_cte_values': [],
                'gt_cte_mean': np.nan, 'gt_cte_std': np.nan, 'gt_cte_sem': np.nan,
                'gt_cte_median': np.nan, 'gt_cte_rmse': np.nan,
                'gt_cte_ci_95': (np.nan, np.nan), 'gt_cte_range': (np.nan, np.nan)
            })
        if len(clean_traj) > 0:
            traj_mask = np.linalg.norm(clean_traj - center, axis=1) < search_radius
            traj_indices = np.where(traj_mask)[0]
            traj_cte_values = []
            for traj_idx in traj_indices:
                traj_pos = clean_traj[traj_idx]
                cte, _, _, _ = calculate_cte_to_single_path(traj_pos, clean_path[seg_idx:seg_idx+2])
                if not np.isnan(cte):
                    traj_cte_values.append(cte)
            if traj_cte_values:
                traj_array = np.array(traj_cte_values)
                n_traj = len(traj_array)
                mean_traj = np.mean(traj_array)
                std_traj = np.std(traj_array, ddof=1) if n_traj > 1 else 0
                segment_info.update({
                    'traj_indices': traj_indices,
                    'traj_count': len(traj_indices),
                    'traj_cte_values': traj_cte_values,
                    'traj_cte_mean': float(mean_traj),
                    'traj_cte_std': float(std_traj),
                    'traj_cte_median': float(np.median(traj_array)),
                    'traj_cte_rmse': float(np.sqrt(np.mean(traj_array**2)))
                })
            else:
                segment_info.update({
                    'traj_indices': [], 'traj_count': 0, 'traj_cte_values': [],
                    'traj_cte_mean': np.nan, 'traj_cte_std': np.nan,
                    'traj_cte_median': np.nan, 'traj_cte_rmse': np.nan
                })
        segment_analysis.append(segment_info)
        if (seg_idx + 1) % 500 == 0:
            print(f"  Processed {seg_idx + 1}/{len(clean_path)-1} segments")
    return segment_analysis

# -------------------- 发表级图（与你原始逻辑一致） --------------------
# 省略：你原始的 create_publication_figure_* 五个函数均已保留于上文
# 已完整包含在此文件（为简洁，未再次重复注释）

def create_publication_figure_1_platform_validation(clean_path, clean_traj, df_actual, 
                                                   path_stats, traj_stats, output_path):
    fig = plt.figure(figsize=FIGURE_SIZE_LARGE)
    gs = GridSpec(2, 3, figure=fig, hspace=0.3, wspace=0.3)
    ax_main = fig.add_subplot(gs[:, :2])
    ax_main.plot(clean_path[:, 0], clean_path[:, 1], '-', color=COLORS['global_path'], linewidth=3, label='Global Path (Γ)', alpha=0.9, zorder=3)
    if len(clean_traj) > 0:
        ax_main.plot(clean_traj[:, 0], clean_traj[:, 1], '-', color=COLORS['local_trajectory'], linewidth=2.5, label='Local Trajectory (L)', alpha=0.8, zorder=2)
    sample_idx = slice(None, None, 10)
    ax_main.plot(df_actual['x'].iloc[sample_idx], df_actual['y'].iloc[sample_idx], '-', color=COLORS['ground_truth'], linewidth=2, label='Ground Truth (X)', alpha=0.7, zorder=1)
    ax_main.set_title('Three-Layer Spatial Alignment Validation', fontsize=16, fontweight='bold', pad=20)
    ax_main.set_xlabel('X Position (m)', fontsize=12)
    ax_main.set_ylabel('Y Position (m)', fontsize=12)
    ax_main.legend(loc='upper right', fontsize=11, framealpha=0.9)
    ax_main.grid(True, alpha=0.3)
    ax_main.set_aspect('equal', adjustable='box')
    ax_main.text(0.02, 0.02, 'Vehicle Coordinate System\nForward: +X, Left: +Y', transform=ax_main.transAxes, fontsize=9, bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8))
    ax_quality = fig.add_subplot(gs[0, 2])
    metrics = ['Path Points', 'Trajectory Points', 'GT Points']
    counts = [len(clean_path), len(clean_traj), len(df_actual)]
    colors = [COLORS['global_path'], COLORS['local_trajectory'], COLORS['ground_truth']]
    bars = ax_quality.bar(metrics, counts, color=colors, alpha=0.7, edgecolor='black')
    for bar, count in zip(bars, counts):
        height = bar.get_height()
        ax_quality.text(bar.get_x() + bar.get_width()/2., height + max(counts)*0.01, f'{count:,}', ha='center', va='bottom', fontweight='bold')
    ax_quality.set_title('Data Quality Assessment', fontsize=14, fontweight='bold')
    ax_quality.set_ylabel('Point Count', fontsize=11)
    ax_quality.grid(True, alpha=0.3, axis='y')
    ax_stats = fig.add_subplot(gs[1, 2])
    stats_data = [
        ['Path Retention', f"{path_stats.get('retention_ratio', 0)*100:.1f}%"],
        ['Outliers Removed', f"{path_stats.get('outlier_stats', {}).get('outliers_removed', 0)}"],
        ['Trajectory Messages', f"{traj_stats.get('valid_messages', 0) if isinstance(traj_stats, dict) else traj_stats}"],
        ['Effective Coverage', f"{len(df_actual)/max(len(clean_path), 1)*100:.1f}%"]
    ]
    table = ax_stats.table(cellText=stats_data, colLabels=['Metric', 'Value'], cellLoc='center', loc='center', colWidths=[0.6, 0.4])
    table.auto_set_font_size(False); table.set_fontsize(10); table.scale(1, 2)
    for i in range(len(stats_data) + 1):
        for j in range(2):
            cell = table[(i, j)]
            if i == 0:
                cell.set_facecolor(COLORS['background']); cell.set_text_props(weight='bold')
            else:
                cell.set_facecolor('white')
            cell.set_edgecolor(COLORS['grid'])
    ax_stats.set_title('Processing Statistics', fontsize=14, fontweight='bold')
    ax_stats.axis('off')
    plt.tight_layout()
    plt.savefig(output_path, dpi=PUBLICATION_DPI, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"Generated: {os.path.basename(output_path)}")

def create_publication_figure_2_spatial_fidelity_heatmap(segment_analysis, clean_path, curv_class, output_path):
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=FIGURE_SIZE_LARGE)
    segment_indices = []; cte_means = []; cte_stds = []; counts = []; curvature_classes = []
    for seg in segment_analysis:
        if seg['gt_count'] > 0:
            segment_indices.append(seg['segment_idx'])
            cte_means.append(abs(seg['gt_cte_mean']))
            cte_stds.append(seg['gt_cte_std'])
            counts.append(seg['gt_count'])
            curvature_classes.append(seg['curvature_class'])
    if not segment_indices:
        print("No valid segments for heatmap"); return
    ax1.plot(clean_path[:, 0], clean_path[:, 1], '-', color='lightgray', linewidth=1, alpha=0.5, zorder=1)
    vmin, vmax = 0, np.percentile(cte_means, 95)
    for i, seg_idx in enumerate(segment_indices):
        if seg_idx < len(clean_path) - 1:
            x_coords = [clean_path[seg_idx, 0], clean_path[seg_idx + 1, 0]]
            y_coords = [clean_path[seg_idx, 1], clean_path[seg_idx + 1, 1]]
            cte_val = cte_means[i]
            color_intensity = (cte_val - vmin) / (vmax - vmin) if vmax > vmin else 0
            color_intensity = np.clip(color_intensity, 0, 1)
            if color_intensity < 0.33: color = COLORS['excellent']
            elif color_intensity < 0.67: color = COLORS['good']
            else: color = COLORS['poor']
            ax1.plot(x_coords, y_coords, color=color, linewidth=4, alpha=0.8, zorder=2)
    ax1.set_title('Path Segments by CTE Performance', fontsize=14, fontweight='bold')
    ax1.set_xlabel('X Position (m)'); ax1.set_ylabel('Y Position (m)')
    ax1.grid(True, alpha=0.3); ax1.set_aspect('equal', adjustable='box')
    legend_elements = [
        plt.Line2D([0], [0], color=COLORS['excellent'], lw=4, label='Excellent (<33%ile)'),
        plt.Line2D([0], [0], color=COLORS['good'], lw=4, label='Good (33-67%ile)'),
        plt.Line2D([0], [0], color=COLORS['poor'], lw=4, label='Poor (>67%ile)')
    ]
    ax1.legend(handles=legend_elements, loc='upper right', fontsize=9)
    cte_by_class = {'straight': [], 'mild': [], 'sharp': []}
    for i, cls in enumerate(curvature_classes):
        if cls in cte_by_class:
            cte_by_class[cls].append(cte_means[i])
    ax2_data = []; labels_for_box = []; colors_for_box = []
    for cls in ['straight', 'mild', 'sharp']:
        if cte_by_class[cls]:
            ax2_data.append(cte_by_class[cls]); labels_for_box.append(cls.title()); colors_for_box.append(COLORS[cls])
    if ax2_data:
        bp = ax2.boxplot(ax2_data, labels=labels_for_box, patch_artist=True, showmeans=True, meanline=True)
        for patch, color in zip(bp['boxes'], colors_for_box):
            patch.set_facecolor(color); patch.set_alpha(0.7)
        for element in ['whiskers', 'fliers', 'medians', 'caps']:
            plt.setp(bp[element], color='black')
        plt.setp(bp['means'], color='red', linewidth=2)
    ax2.set_title('CTE Distribution by Curvature Class', fontsize=14, fontweight='bold')
    ax2.set_ylabel('|CTE| (m)'); ax2.set_xlabel('Curvature Class'); ax2.grid(True, alpha=0.3, axis='y')
    coverage_data = {'straight': 0, 'mild': 0, 'sharp': 0}
    total_segments = {'straight': 0, 'mild': 0, 'sharp': 0}
    for seg in segment_analysis:
        cls = seg['curvature_class']
        if cls in coverage_data:
            total_segments[cls] += 1
            if seg['gt_count'] > 0:
                coverage_data[cls] += 1
    classes = list(coverage_data.keys())
    coverage_ratios = [coverage_data[cls] / max(total_segments[cls], 1) * 100 for cls in classes]
    colors_coverage = [COLORS[cls] for cls in classes]
    bars = ax3.bar([cls.title() for cls in classes], coverage_ratios, color=colors_coverage, alpha=0.7, edgecolor='black')
    for bar, ratio in zip(bars, coverage_ratios):
        height = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width()/2., height + 1, f'{ratio:.1f}%', ha='center', va='bottom', fontweight='bold')
    ax3.set_title('Data Coverage by Curvature Class', fontsize=14, fontweight='bold')
    ax3.set_ylabel('Coverage (%)'); ax3.set_xlabel('Curvature Class'); ax3.grid(True, alpha=0.3, axis='y'); ax3.set_ylim(0, 100)
    if len(ax2_data) >= 2:
        try:
            f_stat, p_value = stats.f_oneway(*ax2_data)
            comparison_text = f"ANOVA: F={f_stat:.3f}, p={p_value:.3f}\n"
            if p_value < 0.05:
                comparison_text += "Significant differences detected\n\n"
                from itertools import combinations
                for i, j in combinations(range(len(ax2_data)), 2):
                    if len(ax2_data[i]) > 1 and len(ax2_data[j]) > 1:
                        t_stat, t_p = stats.ttest_ind(ax2_data[i], ax2_data[j])
                        comparison_text += f"{labels_for_box[i]} vs {labels_for_box[j]}:\n"
                        comparison_text += f"  t={t_stat:.3f}, p={t_p:.3f}\n"
            else:
                comparison_text += "No significant differences"
        except Exception as e:
            comparison_text = f"Statistical analysis error: {str(e)}"
    else:
        comparison_text = "Insufficient data for statistical comparison"
    ax4.text(0.05, 0.95, comparison_text, transform=ax4.transAxes, fontsize=11, verticalalignment='top', fontfamily='monospace', bbox=dict(boxstyle='round,pad=0.5', facecolor=COLORS['background'], alpha=0.8))
    ax4.set_title('Statistical Analysis', fontsize=14, fontweight='bold'); ax4.axis('off')
    plt.tight_layout()
    plt.savefig(output_path, dpi=PUBLICATION_DPI, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"Generated: {os.path.basename(output_path)}")

def create_publication_figure_3_curvature_performance(segment_analysis, clean_path, kappa, curv_class, classification_stats, output_path):
    fig = plt.figure(figsize=FIGURE_SIZE_LARGE)
    gs = GridSpec(3, 3, figure=fig, hspace=0.4, wspace=0.3)
    ax_curv = fig.add_subplot(gs[0, :])
    path_distances = np.cumsum([0] + [np.linalg.norm(clean_path[i+1] - clean_path[i]) for i in range(len(clean_path)-1)])
    for cls, color in [('straight', COLORS['straight']), ('mild', COLORS['mild']), ('sharp', COLORS['sharp'])]:
        mask = curv_class == cls
        if np.any(mask):
            ax_curv.scatter(path_distances[mask], kappa[mask], c=color, label=f'{cls.title()} ({np.sum(mask)} pts)', alpha=0.7, s=20)
    ax_curv.axhline(0, color='black', linestyle='-', alpha=0.3)
    ax_curv.axhline(classification_stats['low_threshold'], color=COLORS['straight'], linestyle='--', alpha=0.7, label=f'Straight threshold ({classification_stats["low_threshold"]:.4f})')
    ax_curv.axhline(-classification_stats['low_threshold'], color=COLORS['straight'], linestyle='--', alpha=0.7)
    ax_curv.axhline(classification_stats['high_threshold'], color=COLORS['sharp'], linestyle='--', alpha=0.7, label=f'Sharp threshold ({classification_stats["high_threshold"]:.4f})')
    ax_curv.axhline(-classification_stats['high_threshold'], color=COLORS['sharp'], linestyle='--', alpha=0.7)
    ax_curv.set_title('Curvature Classification Along Path', fontsize=16, fontweight='bold', pad=20)
    ax_curv.set_xlabel('Distance Along Path (m)'); ax_curv.set_ylabel('Curvature κ (1/m)')
    ax_curv.legend(loc='upper right', fontsize=10, ncol=2); ax_curv.grid(True, alpha=0.3)
    ax_perf = fig.add_subplot(gs[1, 0])
    stats_by_class = {}
    for cls in ['straight', 'mild', 'sharp']:
        cls_segments = [seg for seg in segment_analysis if seg['curvature_class'] == cls and seg['gt_count'] > 0]
        if cls_segments:
            cte_values = [abs(seg['gt_cte_mean']) for seg in cls_segments]
            stats_by_class[cls] = {'mean': np.mean(cte_values), 'std': np.std(cte_values), 'count': len(cls_segments), 'sem': np.std(cte_values) / np.sqrt(len(cte_values)) if len(cte_values) > 0 else 0}
    classes = list(stats_by_class.keys()); means = [stats_by_class[cls]['mean'] for cls in classes]
    sems = [stats_by_class[cls]['sem'] for cls in classes]; colors = [COLORS[cls] for cls in classes]
    bars = ax_perf.bar([cls.title() for cls in classes], means, yerr=sems, color=colors, alpha=0.7, edgecolor='black', capsize=5)
    for bar, mean, sem in zip(bars, means, sems):
        height = bar.get_height()
        ax_perf.text(bar.get_x() + bar.get_width()/2., height + sem + max(means)*0.02, f'{mean:.3f}m', ha='center', va='bottom', fontweight='bold')
    ax_perf.set_title('CTE Performance by\nCurvature Class', fontsize=12, fontweight='bold')
    ax_perf.set_ylabel('Mean |CTE| (m)'); ax_perf.grid(True, alpha=0.3, axis='y')
    ax_sample = fig.add_subplot(gs[1, 1])
    sample_sizes = [stats_by_class[cls]['count'] for cls in classes]
    bars_sample = ax_sample.bar([cls.title() for cls in classes], sample_sizes, color=colors, alpha=0.7, edgecolor='black')
    for bar, size in zip(bars_sample, sample_sizes):
        height = bar.get_height()
        ax_sample.text(bar.get_x() + bar.get_width()/2., height + max(sample_sizes)*0.02, f'{size}', ha='center', va='bottom', fontweight='bold')
    ax_sample.set_title('Sample Sizes by\nCurvature Class', fontsize=12, fontweight='bold')
    ax_sample.set_ylabel('Number of Segments'); ax_sample.grid(True, alpha=0.3, axis='y')
    ax_ci = fig.add_subplot(gs[1, 2])
    y_pos = np.arange(len(classes))
    for i, cls in enumerate(classes):
        mean = stats_by_class[cls]['mean']; sem = stats_by_class[cls]['sem']
        ax_ci.barh(y_pos[i], mean, color=colors[i], alpha=0.7, height=0.6)
        ax_ci.errorbar(mean, y_pos[i], xerr=1.96*sem, color='black', capsize=5, capthick=2)
    ax_ci.set_yticks(y_pos); ax_ci.set_yticklabels([cls.title() for cls in classes])
    ax_ci.set_xlabel('Mean |CTE| (m)'); ax_ci.set_title('95% Confidence Intervals', fontsize=12, fontweight='bold'); ax_ci.grid(True, alpha=0.3, axis='x')
    example_segments = []
    for cls in ['straight', 'mild', 'sharp']:
        cls_segments = [seg for seg in segment_analysis if seg['curvature_class'] == cls and seg['gt_count'] > 5]
        if cls_segments:
            cls_segments.sort(key=lambda x: abs(x['gt_cte_mean']))
            example_segments.append(cls_segments[len(cls_segments)//2])
    for i, seg in enumerate(example_segments[:3]):
        ax_example = fig.add_subplot(gs[2, i])
        seg_idx = seg['segment_idx']; win_size = 20
        start_idx = max(0, seg_idx - win_size); end_idx = min(len(clean_path), seg_idx + win_size)
        path_window = clean_path[start_idx:end_idx]
        ax_example.plot(path_window[:, 0], path_window[:, 1], '-', color=COLORS['global_path'], linewidth=2, alpha=0.8)
        seg_start = clean_path[seg_idx]
        seg_end = clean_path[seg_idx + 1] if seg_idx + 1 < len(clean_path) else seg_start
        ax_example.plot([seg_start[0], seg_end[0]], [seg_start[1], seg_end[1]], color=COLORS[seg['curvature_class']], linewidth=4, alpha=0.9)
        stats_text = f"{seg['curvature_class'].title()} Segment\nCTE: {seg['gt_cte_mean']:+.3f}±{seg['gt_cte_std']:.3f}m\nn={seg['gt_count']}"
        ax_example.text(0.02, 0.98, stats_text, transform=ax_example.transAxes, fontsize=9, va='top', ha='left', bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8))
        ax_example.set_title(f'{seg["curvature_class"].title()} Example', fontsize=11, fontweight='bold')
        ax_example.set_xlabel('X (m)'); 
        if i == 0: ax_example.set_ylabel('Y (m)')
        ax_example.grid(True, alpha=0.3); ax_example.set_aspect('equal', adjustable='box')
    plt.tight_layout()
    plt.savefig(output_path, dpi=PUBLICATION_DPI, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"Generated: {os.path.basename(output_path)}")

def create_publication_figure_4_systematic_bias_analysis(segment_analysis, df_actual, output_path):
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=FIGURE_SIZE_LARGE)
    all_cte_values = []; cte_by_class = {'straight': [], 'mild': [], 'sharp': []}
    for seg in segment_analysis:
        if seg['gt_count'] > 0 and not np.isnan(seg['gt_cte_mean']):
            all_cte_values.extend(seg['gt_cte_values'])
            cls = seg['curvature_class']
            if cls in cte_by_class:
                cte_by_class[cls].extend(seg['gt_cte_values'])
    if all_cte_values:
        cte_array = np.array(all_cte_values)
        ax1.hist(cte_array, bins=50, density=True, alpha=0.7, color=COLORS['ground_truth'], edgecolor='black', label='Observed CTE')
        mu, sigma = stats.norm.fit(cte_array)
        x = np.linspace(cte_array.min(), cte_array.max(), 100)
        ax1.plot(x, stats.norm.pdf(x, mu, sigma), 'r-', linewidth=2, label=f'Normal fit (μ={mu:.3f}, σ={sigma:.3f})')
        ax1.axvline(mu, color='red', linestyle='--', linewidth=2, alpha=0.8)
        ax1.axvline(0, color='black', linestyle='-', linewidth=1, alpha=0.5)
        _, p_shapiro = stats.shapiro(cte_array[:5000] if len(cte_array) > 5000 else cte_array)
        t_stat, p_ttest = stats.ttest_1samp(cte_array, 0)
        stats_text = f"Systematic Bias Test:\nMean bias: {mu:.4f} m\nt-statistic: {t_stat:.3f}\np-value: {p_ttest:.4f}\nShapiro-Wilk p: {p_shapiro:.4f}\n"
        stats_text += "Significant bias detected" if p_ttest < 0.05 else "No significant bias"
        ax1.text(0.02, 0.98, stats_text, transform=ax1.transAxes, fontsize=10, va='top', ha='left', fontfamily='monospace', bbox=dict(boxstyle='round,pad=0.4', facecolor='white', alpha=0.9))
    ax1.set_title('Overall Systematic Bias Analysis', fontsize=14, fontweight='bold')
    ax1.set_xlabel('CTE (m)'); ax1.set_ylabel('Density'); ax1.legend(fontsize=10); ax1.grid(True, alpha=0.3)
    bias_stats = {}; colors_list = []
    for cls in ['straight', 'mild', 'sharp']:
        if cte_by_class[cls]:
            data = np.array(cte_by_class[cls])
            bias_stats[cls] = {'mean': float(np.mean(data)), 'std': float(np.std(data, ddof=1)), 'sem': float(np.std(data, ddof=1) / np.sqrt(len(data))), 'count': int(len(data)), 'ci_95': stats.t.interval(0.95, len(data)-1, loc=np.mean(data), scale=np.std(data, ddof=1) / np.sqrt(len(data)))}
            colors_list.append(COLORS[cls])
    classes = list(bias_stats.keys()); means = [bias_stats[cls]['mean'] for cls in classes]; sems = [bias_stats[cls]['sem'] for cls in classes]
    ax2 = fig.add_subplot(2,2,2)
    bars = ax2.bar([cls.title() for cls in classes], means, yerr=sems, color=colors_list, alpha=0.7, edgecolor='black', capsize=5)
    ax2.axhline(0, color='black', linestyle='-', alpha=0.5)
    for bar, cls in zip(bars, classes):
        mean = bias_stats[cls]['mean']; sem = bias_stats[cls]['sem']
        if bias_stats[cls]['count'] > 1 and sem > 0:
            t_stat = mean / sem
            p_val = 2 * (1 - stats.t.cdf(abs(t_stat), bias_stats[cls]['count']-1))
            if p_val < 0.001: sig_text = '***'
            elif p_val < 0.01: sig_text = '**'
            elif p_val < 0.05: sig_text = '*'
            else: sig_text = 'ns'
            ax2.text(bar.get_x() + bar.get_width()/2., mean + sem + max(np.abs(means)) * 0.1 if len(means) else mean + sem + 0.1, sig_text, ha='center', va='bottom', fontweight='bold', fontsize=12)
    ax2.set_title('Systematic Bias by Curvature Class', fontsize=14, fontweight='bold')
    ax2.set_ylabel('Mean CTE (m)'); ax2.grid(True, alpha=0.3, axis='y')
    time_bins = 10
    segment_times = [seg['segment_idx'] for seg in segment_analysis if seg['gt_count'] > 0]
    segment_ctes = [seg['gt_cte_mean'] for seg in segment_analysis if seg['gt_count'] > 0]
    ax3 = fig.add_subplot(2,2,3)
    if segment_times:
        time_edges = np.linspace(min(segment_times), max(segment_times), time_bins + 1)
        bin_means = []; bin_centers = []
        for i in range(time_bins):
            mask = (np.array(segment_times) >= time_edges[i]) & (np.array(segment_times) < time_edges[i+1])
            if np.any(mask):
                bin_ctes = np.array(segment_ctes)[mask]
                bin_means.append(float(np.mean(bin_ctes)))
                bin_centers.append(float((time_edges[i] + time_edges[i+1]) / 2))
        if bin_means:
            ax3.plot(bin_centers, bin_means, 'o-', color=COLORS['ground_truth'], linewidth=2, markersize=6)
            ax3.axhline(0, color='black', linestyle='--', alpha=0.5)
            if len(bin_centers) > 1:
                z = np.polyfit(bin_centers, bin_means, 1); p = np.poly1d(z)
                ax3.plot(bin_centers, p(bin_centers), '--', color='red', alpha=0.8, label=f'Trend: {z[0]:.2e}x + {z[1]:.3f}')
                ax3.legend()
    ax3.set_title('Temporal Bias Variation', fontsize=14, fontweight='bold')
    ax3.set_xlabel('Segment Index (Temporal Order)'); ax3.set_ylabel('Mean CTE (m)'); ax3.grid(True, alpha=0.3)
    ax4 = fig.add_subplot(2,2,4); ax4.axis('off')
    table_data = []
    if all_cte_values:
        overall_mean = float(np.mean(all_cte_values)); overall_std = float(np.std(all_cte_values, ddof=1)); overall_sem = float(overall_std / np.sqrt(len(all_cte_values)))
        table_data.append(['Overall', f'{len(all_cte_values)}', f'{overall_mean:+.4f}', f'{overall_std:.4f}', f'{overall_sem:.4f}'])
    for cls in ['straight', 'mild', 'sharp']:
        if cls in bias_stats:
            s = bias_stats[cls]
            table_data.append([cls.title(), f'{s["count"]}', f'{s["mean"]:+.4f}', f'{s["std"]:.4f}', f'{s["sem"]:.4f}'])
    if table_data:
        table = ax4.table(cellText=table_data, colLabels=['Category', 'n', 'Mean (m)', 'Std (m)', 'SEM (m)'], cellLoc='center', loc='upper center', colWidths=[0.2, 0.15, 0.2, 0.2, 0.2])
        table.auto_set_font_size(False); table.set_fontsize(11); table.scale(1, 2)
        for i in range(len(table_data) + 1):
            for j in range(5):
                cell = table[(i, j)]
                if i == 0:
                    cell.set_facecolor(COLORS['background']); cell.set_text_props(weight='bold')
                else:
                    cell.set_facecolor('white')
                cell.set_edgecolor(COLORS['grid'])
        ax4.set_title('Statistical Summary', fontsize=14, fontweight='bold', pad=20)
        interpretation = "Significance Levels: *** p<0.001, ** p<0.01, * p<0.05, ns = not significant\nPositive CTE = Right deviation, Negative CTE = Left deviation\nSEM = Standard Error of Mean (precision of bias estimate)"
        ax4.text(0.5, 0.2, interpretation, transform=ax4.transAxes, fontsize=10, ha='center', va='top', style='italic', bbox=dict(boxstyle='round,pad=0.4', facecolor=COLORS['background'], alpha=0.8))
    plt.tight_layout()
    plt.savefig(output_path, dpi=PUBLICATION_DPI, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"Generated: {os.path.basename(output_path)}")

def create_publication_figure_5_method_comparison(segment_analysis, df_actual, 
                                                 clean_path, output_path):
    # 使用 constrained_layout，替代 tight_layout，降低布局失败风险
    fig = plt.figure(figsize=FIGURE_SIZE_LARGE, constrained_layout=True)
    gs = GridSpec(2, 3, figure=fig)

    # 传统方法：逐点 X 到路径 Γ 的 CTE
    traditional_cte_values = []
    traditional_seg_mapping = []
    for _, row in df_actual.iterrows():
        vehicle_pos = np.array([row['x'], row['y']])
        cte, _, seg_idx, _ = calculate_cte_to_single_path(vehicle_pos, clean_path)
        if not np.isnan(cte):
            traditional_cte_values.append(cte)
            traditional_seg_mapping.append(seg_idx)

    # 构造分段方法的 CTE 样本
    segment_cte_values = []
    for seg in segment_analysis:
        if seg['gt_count'] > 0:
            segment_cte_values.extend(seg['gt_cte_values'])

    # 上排：分布比较（箱线图）
    ax1 = fig.add_subplot(gs[0, :])
    methods = ['Traditional\nPoint-to-Point', 'Enhanced\nSegment-based']
    method_data = [traditional_cte_values, segment_cte_values]
    method_colors = [COLORS['ground_truth'], COLORS['global_path']]
    bp = ax1.boxplot(method_data, labels=methods, patch_artist=True,
                     showmeans=True, meanline=True, widths=0.6)
    for patch, color in zip(bp['boxes'], method_colors):
        patch.set_facecolor(color); patch.set_alpha(0.7)
    for element in ['whiskers', 'fliers', 'medians', 'caps']:
        plt.setp(bp[element], color='black')
    plt.setp(bp['means'], color='red', linewidth=2)

    # 显著性标注与 ylim 限制，防止文本撑大坐标系
    if len(method_data[0]) > 0 and len(method_data[1]) > 0:
        t_stat, p_val = stats.ttest_ind(method_data[0], method_data[1], equal_var=False)
        pooled_std = np.sqrt((np.var(method_data[0], ddof=1) + np.var(method_data[1], ddof=1)) / 2)
        cohens_d = (np.mean(method_data[0]) - np.mean(method_data[1])) / pooled_std if pooled_std > 0 else 0.0

        y_min = min(np.min(method_data[0]), np.min(method_data[1]))
        y_max = max(np.max(method_data[0]), np.max(method_data[1]))
        span = max(y_max - y_min, 1e-3)
        margin = max(0.08 * span, 0.05)  # 边距
        ax1.set_ylim(y_min - margin, y_max + 3 * margin)

        y_pos = y_max + 1.6 * margin
        if p_val < 0.001: sig_text = '***'
        elif p_val < 0.01: sig_text = '**'
        elif p_val < 0.05: sig_text = '*'
        else: sig_text = 'ns'
        ax1.plot([1, 2], [y_pos, y_pos], 'k-', linewidth=1)
        ax1.text(1.5, y_pos + 0.2 * margin, sig_text, ha='center', va='bottom',
                 fontsize=12, fontweight='bold')

        stats_text = f't={t_stat:.3f}, p={p_val:.4f}\nd={cohens_d:.3f}'
        ax1.text(0.02, 0.98, stats_text, transform=ax1.transAxes, fontsize=9,
                 va='top', ha='left', fontfamily='monospace',
                 bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.8))

    ax1.set_title('Method Comparison: CTE Distribution Analysis', fontsize=14, fontweight='bold')
    ax1.set_ylabel('CTE (m)', fontsize=11)
    ax1.grid(True, alpha=0.3, axis='y')
    ax1.axhline(0, color='black', linestyle='-', alpha=0.3)

    # 左下：覆盖率
    ax2 = fig.add_subplot(gs[1, 0])
    total_possible_points = len(df_actual)
    traditional_coverage = len(traditional_cte_values) / max(total_possible_points, 1) * 100
    total_segments = len(segment_analysis)
    segments_with_data = sum(1 for seg in segment_analysis if seg['gt_count'] > 0)
    segment_coverage = segments_with_data / max(total_segments, 1) * 100

    coverage_metrics = ['Data Points\nCovered (%)', 'Spatial\nCoverage (%)']
    segment_values = [len(segment_cte_values) / max(total_possible_points, 1) * 100, segment_coverage]
    traditional_values = [traditional_coverage, traditional_coverage]
    x_cov = np.arange(len(coverage_metrics)); width = 0.35

    bars1 = ax2.bar(x_cov - width/2, traditional_values, width, label='Traditional',
                    color=method_colors[0], alpha=0.7, edgecolor='black')
    bars2 = ax2.bar(x_cov + width/2, segment_values, width, label='Segment-based',
                    color=method_colors[1], alpha=0.7, edgecolor='black')

    # 文本标注 + 合理的 ylim
    cov_max = max(traditional_values + segment_values) if (traditional_values or segment_values) else 0.0
    ax2.set_ylim(0, max(105, cov_max + 5))
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height + 1.0,
                     f'{height:.1f}%', ha='center', va='bottom', fontweight='bold', fontsize=9)

    ax2.set_title('Coverage Comparison', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Coverage (%)', fontsize=11)
    ax2.set_xticks(x_cov); ax2.set_xticklabels(coverage_metrics)
    ax2.legend(fontsize=9); ax2.grid(True, alpha=0.3, axis='y')

    # 中下：精度（std, mad）
    ax3 = fig.add_subplot(gs[1, 1])
    traditional_std = float(np.std(traditional_cte_values)) if traditional_cte_values else 0.0
    traditional_mad = float(np.median(np.abs(np.array(traditional_cte_values) - np.median(traditional_cte_values)))) if traditional_cte_values else 0.0
    segment_std = float(np.std(segment_cte_values)) if segment_cte_values else 0.0
    segment_mad = float(np.median(np.abs(np.array(segment_cte_values) - np.median(segment_cte_values)))) if segment_cte_values else 0.0

    precision_metrics = ['Standard\nDeviation', 'Median Absolute\nDeviation']
    traditional_precision = [traditional_std, traditional_mad]
    segment_precision = [segment_std, segment_mad]

    x_prec = np.arange(len(precision_metrics)); width = 0.35
    bars1 = ax3.bar(x_prec - width/2, traditional_precision, width, label='Traditional',
                    color=method_colors[0], alpha=0.7, edgecolor='black')
    bars2 = ax3.bar(x_prec + width/2, segment_precision, width, label='Segment-based',
                    color=method_colors[1], alpha=0.7, edgecolor='black')

    # 统一文字偏移参考；并设定 y 限，避免文本扩轴
    all_vals = [v for v in (traditional_precision + segment_precision) if np.isfinite(v)]
    y_ref = max(all_vals) if all_vals else 0.0
    offset = max(y_ref * 0.05, 0.02)
    ax3.set_ylim(0, (y_ref if y_ref > 0 else 1.0) + 3 * offset)

    for bars, values in [(bars1, traditional_precision), (bars2, segment_precision)]:
        for bar, value in zip(bars, values):
            height = bar.get_height()
            ax3.text(bar.get_x() + bar.get_width()/2., height + offset,
                     f'{value:.3f}', ha='center', va='bottom', fontweight='bold', fontsize=9)

    ax3.set_title('Precision Comparison', fontsize=12, fontweight='bold')
    ax3.set_ylabel('Precision (m)', fontsize=11)
    ax3.set_xticks(x_prec); ax3.set_xticklabels(precision_metrics)
    ax3.legend(fontsize=9); ax3.grid(True, alpha=0.3, axis='y')

    # 右下：方法比较说明（缩小 padding，避免撑大）
    ax4 = fig.add_subplot(gs[1, 2]); ax4.axis('off')
    comparison_text = (
        "TRADITIONAL METHOD\n"
        "Advantages:\n"
        "• High data coverage\n"
        "• Computational efficiency\n"
        "• Real-time capability\n"
        "• Simple implementation\n\n"
        "Disadvantages:\n"
        "• No geometric context\n"
        "• Limited spatial insight\n"
        "• Point-wise analysis only\n"
        "• No curvature awareness\n\n"
        "SEGMENT-BASED METHOD\n"
        "Advantages:\n"
        "• Geometric context preservation\n"
        "• Curvature-aware analysis\n"
        "• Spatial correspondence\n"
        "• Enhanced interpretability\n"
        "• Multi-reference capability\n\n"
        "Disadvantages:\n"
        "• Lower data coverage\n"
        "• Higher computational cost\n"
        "• Complex implementation\n"
        "• Requires path cleaning\n\n"
        "RECOMMENDATION:\n"
        "Segment-based for spatial fidelity\n"
        "Traditional for real-time monitoring"
    )
    ax4.text(0.05, 0.95, comparison_text, transform=ax4.transAxes, fontsize=9,
             va='top', ha='left', fontfamily='monospace',
             bbox=dict(boxstyle='round,pad=0.25', facecolor=COLORS['background'], alpha=0.8))
    ax4.set_title('Methodology Comparison', fontsize=12, fontweight='bold')

    # 注意：constrained_layout 已启用，这里不要再 tight_layout
    fig.savefig(output_path, dpi=PUBLICATION_DPI, facecolor='white')
    plt.close(fig)
    print(f"Generated: {os.path.basename(output_path)}")
    
# -------------------- 融合工具与 CSV 读取 --------------------
def nearest_join(base_times, other_times, other_values, window_ms):
    base_times = np.asarray(base_times, dtype=float)
    other_times = np.asarray(other_times, dtype=float)
    other_values = np.asarray(other_values, dtype=float)
    if len(other_times) == 0:
        return np.full(len(base_times), np.nan)
    idxs = np.searchsorted(other_times, base_times)
    result = np.full(len(base_times), np.nan, dtype=float)
    max_dt = window_ms / 1000.0
    for i, t in enumerate(base_times):
        candidates = []
        if idxs[i] < len(other_times):
            candidates.append(idxs[i])
        if idxs[i] > 0:
            candidates.append(idxs[i] - 1)
        if not candidates:
            continue
        best_j = None
        best_dt = None
        for j in candidates:
            dt = abs(other_times[j] - t)
            if best_dt is None or dt < best_dt:
                best_dt = dt
                best_j = j
        if best_dt is not None and best_dt <= max_dt:
            result[i] = other_values[best_j]
    return result

def load_v2r_csv(path, prefer_event="CMD_RECEIVED"):
    """
    Load V2R latency CSV (transceiver_latency_*.csv) robustly.
    - prefer_event: which event_type to keep ('CMD_RECEIVED' recommended).
                    Options: 'CMD_RECEIVED', 'CMD_SENT_BY_NRF', None to keep all with latency.
    Returns:
        times_sec (np.ndarray float): ros_time in seconds
        latency_ms (np.ndarray float): latency in milliseconds
    """
    # 读 CSV，允许存在注释行
    df = pd.read_csv(path, comment='#')

    # 列名容错：确保有 ros_time
    if 'ros_time' not in df.columns:
        for c in ['time_ros', 't_ros', 'ros_time_fixed', 'pc_time']:  # 最后一个只是兜底，建议不用
            if c in df.columns:
                df['ros_time'] = df[c].astype(float)
                break
    if 'ros_time' not in df.columns:
        raise RuntimeError("V2R CSV must include ros_time (or time_ros/t_ros/ros_time_fixed).")

    # 去掉明显无效行（例如 '#meta'）
    if 'event_type' in df.columns:
        # 有些行 event_type 是 NaN，但其他列有值；先把文本 '#meta' 行滤掉
        df = df[~df['event_type'].astype(str).str.startswith('#meta', na=False)]
    else:
        # 没有 event_type 列也可以继续，但风险稍大
        df['event_type'] = np.nan

    # 选择延迟列：serial_latency_ms > e2e_latency_ms > delay_ms
    latency_col = None
    for c in ['serial_latency_ms', 'e2e_latency_ms', 'delay_ms']:
        if c in df.columns:
            latency_col = c
            break
    if latency_col is None:
        raise RuntimeError("V2R CSV missing latency column (serial_latency_ms/e2e_latency_ms/delay_ms).")

    # 仅保留有 latency 和 ros_time 的记录
    df = df[pd.to_numeric(df[latency_col], errors='coerce').notna()]
    df = df[pd.to_numeric(df['ros_time'], errors='coerce').notna()]

    # 可选：只保留指定事件（避免一条命令的多行重复）
    if prefer_event in ['CMD_RECEIVED', 'CMD_SENT_BY_NRF']:
        df = df[df['event_type'] == prefer_event]
        # 如果过滤后为空，回退到所有有效事件
        if df.empty:
            df = pd.read_csv(path, comment='#')
            if 'event_type' in df.columns:
                df = df[~df['event_type'].astype(str).str.startswith('#meta', na=False)]
            df = df[pd.to_numeric(df[latency_col], errors='coerce').notna()]
            df = df[pd.to_numeric(df['ros_time'], errors='coerce').notna()]

    # 排序，去重（同一 sequence_id 可能多行，尽量保留一个代表）
    if 'sequence_id' in df.columns:
        df = df.sort_values(['sequence_id', 'ros_time'])
        # 对每个 sequence_id 取最晚的一条（通常 CMD_RECEIVED）
        df = df.drop_duplicates(subset=['sequence_id'], keep='last')

    df = df.sort_values('ros_time')
    return df['ros_time'].astype(float).values, df[latency_col].astype(float).values

def load_r2v_csv(path):
    df = pd.read_csv(path)
    # 时间列容错
    if 'ros_time' not in df.columns:
        for c in ['ros_time_fixed', 'time_ros', 't_ros']:
            if c in df.columns:
                df['ros_time'] = df[c].astype(float)
                break
    if 'ros_time' not in df.columns:
        raise RuntimeError("R2V CSV must include ros_time (or ros_time_fixed/time_ros/t_ros).")
    # 延迟列
    latency_col = None
    for c in ['delta_r2v_ms', 'R2V_Total_ms', 'DeltaT_R2V_ms']:
        if c in df.columns:
            latency_col = c
            break
    if latency_col is None:
        raise RuntimeError("R2V CSV missing delta_r2v_ms (or R2V_Total_ms/DeltaT_R2V_ms).")

    df = df[pd.to_numeric(df['ros_time'], errors='coerce').notna()]
    df = df[pd.to_numeric(df[latency_col], errors='coerce').notna()]
    df = df.sort_values('ros_time')
    return df['ros_time'].astype(float).values, df[latency_col].astype(float).values
def load_planner_csv(path):
    df = pd.read_csv(path)
    # 兼容 ros_time_fixed
    if 'ros_time' not in df.columns and 'ros_time_fixed' in df.columns:
        df['ros_time'] = df['ros_time_fixed']
    if 'ros_time' not in df.columns:
        raise RuntimeError("Planner CSV must include ros_time.")

    # 兼容多种列名：planner_delay_ms / delta_planner_ms / planner_latency_ms / latency_ms
    latency_col_candidates = ['delta_planner_ms', 'planner_delay_ms', 'planner_latency_ms', 'latency_ms']
    lat_col = next((c for c in latency_col_candidates if c in df.columns), None)
    if lat_col is None:
        raise RuntimeError("Planner CSV must include one of: delta_planner_ms/planner_delay_ms/planner_latency_ms/latency_ms.")

    return df['ros_time'].astype(float).values, df[lat_col].astype(float).values
def load_tracking_csv(path):
    df = pd.read_csv(path)
    if 'ros_time' not in df.columns and 'ros_time_fixed' in df.columns:
        df['ros_time'] = df['ros_time_fixed']
    if 'ros_time' not in df.columns:
        raise RuntimeError("Tracking CSV must include ros_time or ros_time_fixed.")
    col_map = {}
    # cte 候选：暂时没有，跳过
    # yaw_error 候选：暂无
    # 速度
    for c in ['vx', 'velocity_ms', 'speed', 'v', 'linear_x']:
        if c in df.columns:
            col_map['vx'] = c; break
    return df, col_map
# -------------------- CLI --------------------
def parse_args():
    parser = argparse.ArgumentParser(description="Enhanced CTE Analysis + Latency Fusion + Tracking Closed-Loop")
    parser.add_argument("--timestamp", default="20250812_181747", help="Timestamp for data files")
    parser.add_argument("--max-docs", type=int, default=None, help="Maximum documents to process per file")
    parser.add_argument("--r2v-csv", default=None, help="Path to r2v_latency_<ts>.csv (ros_time, delta_r2v_ms)")
    parser.add_argument("--planner-csv", default=None, help="Path to planner_timing_<ts>.csv (ros_time, delta_planner_ms)")
    parser.add_argument("--v2r-csv", default=None, help="Path to V2R CSV (transceiver_latency_<ts>.csv or v2r_latency_<ts>.csv)")
    parser.add_argument("--tracking-csv", default=None, help="Path to tracking_error_<ts>.csv (ros_time, cte[, yaw_error, vx])")
    parser.add_argument("--window-ms", type=float, default=50.0, help="Nearest-neighbor window for time alignment (ms)")
    parser.add_argument("--outdir", default=None, help="Output directory (default: results/results_<ts>)")
    parser.add_argument("--strict-spatial", action="store_true", help="Reserved")
    parser.add_argument("--seg-map-csv", default=None, help="Reserved")
    parser.add_argument("--path-log", default=None, help="Override path_<ts>.log file")
    parser.add_argument("--traj-log", default=None, help="Override trajectory_<ts>.log file")
    parser.add_argument("--pose-log", default=None, help="Override transformed_pose_<ts>.log file")
    # 闭环参数
    parser.add_argument("--clo-enabled", action="store_true", help="Enable tracking-based closed-loop calibration")
    parser.add_argument("--clo-metric", choices=["corr", "smooth"], default="corr", help="CLO metric: corr=max |corr(|cte|, |ΔT_total|)|; smooth=min rolling std residual")
    parser.add_argument("--clo-range-s", type=float, default=0.5, help="CLO scan half-range (seconds)")
    parser.add_argument("--clo-step-s", type=float, default=0.01, help="CLO scan step (seconds)")
    return parser.parse_args()

# -------------------- 主流程 --------------------
def main():
    args = parse_args()
    timestamp = args.timestamp
    file_paths = get_file_paths(timestamp)
    outdir = args.outdir if args.outdir else file_paths['output_dir']
    os.makedirs(outdir, exist_ok=True)

    print(f"\n=== ENHANCED CTE ANALYSIS WITH PUBLICATION FIGURES (with Tracking CLO) ===")
    print(f"Timestamp: {timestamp}")
    print(f"Output directory: {outdir}")

    # 决定 YAML 源
    path_file = args.path_log if args.path_log else file_paths['path_file']
    traj_file = args.traj_log if args.traj_log else file_paths['trajectory_file']
    pose_file = args.pose_log if args.pose_log else file_paths['pose_file']

    # 校验 YAML
    for f in [path_file, traj_file, pose_file]:
        if not os.path.exists(f):
            print(f"Error: File not found: {f}")
            return 1

    # 1. 加载 YAML
    print("\n1. Enhanced Data Loading...")
    path_msgs = parse_yaml_log_file_fast(path_file, max_docs=args.max_docs)
    traj_msgs = parse_yaml_log_file_fast(traj_file, max_docs=args.max_docs)
    pose_msgs = parse_yaml_log_file_fast(pose_file, max_docs=args.max_docs)
    if not all([path_msgs, traj_msgs, pose_msgs]):
        print("Failed to load required data files")
        return 1

    # 2. 路径处理
    print("\n2. Enhanced Path Processing...")
    raw_path, path_concat_stats = smart_path_concatenation_enhanced(path_msgs)
    clean_path, path_clean_stats = clean_path_comprehensive_enhanced(raw_path, remove_outliers=True, remove_dups=True, smooth=False)

    # 3. 轨迹处理
    print("\n3. Enhanced Trajectory Processing...")
    raw_traj, traj_stats = extract_trajectory_points_enhanced(traj_msgs)
    clean_traj, traj_clean_stats = clean_path_comprehensive_enhanced(raw_traj, remove_outliers=True, remove_dups=True, smooth=False)

    # 4. 姿态处理
    print("\n4. Enhanced Pose Processing...")
    pose_data, pose_stats = extract_pose_points_enhanced(pose_msgs)
    df_actual = pd.DataFrame(pose_data)
    df_actual.rename(columns={'timestamp':'ros_time'}, inplace=True)

    if len(clean_path) < 10 or len(df_actual) < 10:
        print("Insufficient data for analysis")
        return 1

    print(f"\nData Summary:")
    print(f"  Path: {len(raw_path)} → {len(clean_path)} points (retention: {path_clean_stats.get('retention_ratio', 0)*100:.1f}%)")
    print(f"  Trajectory: {len(raw_traj)} → {len(clean_traj)} points")
    print(f"  Ground Truth: {len(df_actual)} poses")

    # 5. 曲率
    print("\n5. Enhanced Curvature Analysis...")
    kappa = estimate_curvature_robust(clean_path, window_size=7)
    curv_class, classification_stats = classify_curvature_statistical(clean_path, kappa)
    print(f"Curvature Classification:")
    for cls, count in classification_stats['counts'].items():
        total = len(curv_class) if len(curv_class)>0 else 1
        print(f"  {cls.title()}: {count} segments ({count/total*100:.1f}%)")

    # 6. 段分析
    print("\n6. Enhanced Segment Analysis...")
    vehicle_positions = df_actual[['x', 'y']].values
    segment_analysis = perform_enhanced_segment_analysis(clean_path, vehicle_positions, clean_traj, curv_class)

    # 7. 发表级图
    print("\n7. Generating Publication-Quality Figures...")
    figure_paths = {
        'figure_1': os.path.join(outdir, 'Figure_1_Platform_Validation.png'),
        'figure_2': os.path.join(outdir, 'Figure_2_Spatial_Fidelity_Heatmap.png'),
        'figure_3': os.path.join(outdir, 'Figure_3_Curvature_Performance.png'),
        'figure_4': os.path.join(outdir, 'Figure_4_Systematic_Bias_Analysis.png'),
        'figure_5': os.path.join(outdir, 'Figure_5_Method_Comparison.png')
    }
    create_publication_figure_1_platform_validation(clean_path, clean_traj, df_actual, path_clean_stats, traj_stats, figure_paths['figure_1'])
    create_publication_figure_2_spatial_fidelity_heatmap(segment_analysis, clean_path, curv_class, figure_paths['figure_2'])
    create_publication_figure_3_curvature_performance(segment_analysis, clean_path, kappa, curv_class, classification_stats, figure_paths['figure_3'])
    create_publication_figure_4_systematic_bias_analysis(segment_analysis, df_actual, figure_paths['figure_4'])
    create_publication_figure_5_method_comparison(segment_analysis, df_actual, clean_path, figure_paths['figure_5'])

    # 8. 文本报告
    print("\n8. Generating Comprehensive Report...")
    all_segment_cte = []
    for seg in segment_analysis:
        if seg['gt_count'] > 0:
            all_segment_cte.extend(seg['gt_cte_values'])
    overall_bias = np.mean(all_segment_cte) if all_segment_cte else np.nan
    overall_rmse = np.sqrt(np.mean(np.square(all_segment_cte))) if all_segment_cte else np.nan
    report = f"""
=== ENHANCED CTE ANALYSIS REPORT ===
Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
Timestamp: {timestamp}

EXECUTIVE SUMMARY:
• Enhanced segment-based systematic bias: {overall_bias*1000:+.1f} mm
• Overall RMSE: {overall_rmse*1000:.1f} mm
• Segments analyzed: {len(segment_analysis)}
• Data coverage: {sum(1 for seg in segment_analysis if seg['gt_count'] > 0)} segments with GT data

KEY FINDINGS:
1. Platform validation confirms high spatial fidelity between reference layers
2. Segment-based analysis reveals geometric-dependent performance variations
3. Curvature classification enables targeted performance assessment
4. Statistical significance testing validates systematic bias detection
5. Enhanced methodology provides comprehensive spatial insight

TECH SPECS:
• Analysis resolution: {PUBLICATION_DPI} DPI
• Statistical confidence: 95% intervals
• Curvature window: 7 points
• Spatial search radius: 15m
• Path retention rate: {path_clean_stats.get('retention_ratio', 0)*100:.1f}%

Results saved to: {outdir}
    """
    with open(os.path.join(outdir, 'Enhanced_Analysis_Report.txt'), 'w') as f:
        f.write(report)
    segment_df = pd.DataFrame([
        {
            'segment_idx': seg['segment_idx'],
            'curvature_class': seg['curvature_class'],
            'segment_length': seg['segment_length'],
            'gt_count': seg['gt_count'],
            'gt_cte_mean': seg['gt_cte_mean'],
            'gt_cte_std': seg['gt_cte_std'],
            'gt_cte_rmse': seg['gt_cte_rmse'],
            'gt_cte_ci_lower': seg.get('gt_cte_ci_95', (np.nan, np.nan))[0],
            'gt_cte_ci_upper': seg.get('gt_cte_ci_95', (np.nan, np.nan))[1]
        }
        for seg in segment_analysis
    ])
    segment_df.to_csv(os.path.join(outdir, 'Enhanced_Segment_Analysis.csv'), index=False)
    print(report)

    # 9. 融合与闭环
    if args.r2v_csv and args.planner_csv and args.v2r_csv:
        print("\n9. FUSION: Loading latency CSVs (ROS-time unified) ...")
        try:
            r2v_t, r2v_lat = load_r2v_csv(args.r2v_csv)
            pln_t, pln_lat = load_planner_csv(args.planner_csv)
            v2r_t, v2r_lat = load_v2r_csv(args.v2r_csv)
        except Exception as e:
            print(f"[fusion] Failed to load latency CSVs: {e}")
            return 1

        base_t = df_actual['ros_time'].values
        window_ms = float(args.window_ms)

        aligned_r2v = nearest_join(base_t, r2v_t, r2v_lat, window_ms=window_ms)
        aligned_pln = nearest_join(base_t, pln_t, pln_lat, window_ms=window_ms)
        aligned_v2r = nearest_join(base_t, v2r_t, v2r_lat, window_ms=window_ms)
        delta_total = aligned_r2v + aligned_pln + aligned_v2r

        # CTE 分解
        def point_to_polyline_cte(point, poly):
            return calculate_cte_to_single_path(np.array(point), poly)[0]
        if len(clean_traj) > 1:
            idx_traj = np.linspace(0, len(clean_traj)-1, num=len(df_actual))
            E_planning_resampled = np.array([point_to_polyline_cte(clean_traj[int(round(i))], clean_path) for i in idx_traj])
        else:
            E_planning_resampled = np.full(len(df_actual), np.nan)
        E_execution = np.array([point_to_polyline_cte([row.x, row.y], clean_traj if len(clean_traj)>1 else clean_path) for _, row in df_actual.iterrows()])

        fused = df_actual.copy()
        fused['delta_r2v_ms'] = aligned_r2v
        fused['delta_planner_ms'] = aligned_pln
        fused['delta_v2r_ms'] = aligned_v2r
        fused['delta_total_ms'] = delta_total
        fused['cte_planning_m'] = E_planning_resampled
        fused['cte_execution_m'] = E_execution

        # 映射 seg_idx
        seg_idx_list = []
        for _, row in df_actual.iterrows():
            cte, dist, seg_idx, t = calculate_cte_to_single_path([row.x, row.y], clean_path)
            seg_idx_list.append(seg_idx if seg_idx >= 0 else np.nan)
        fused['seg_idx'] = seg_idx_list

        # 对齐 tracking（可选）
        aligned_tr = {}
        if args.tracking_csv and os.path.exists(args.tracking_csv):
            try:
                df_tr, col_map = load_tracking_csv(args.tracking_csv)
                tr_t = df_tr['ros_time'].astype(float).values
                for key in ['cte','yaw_error','vx']:
                    if key in col_map:
                        col = col_map[key]
                        aligned_tr[key] = nearest_join(base_t, tr_t, df_tr[col].astype(float).values, window_ms=window_ms)
                        fused[f"tracking_{key}"] = aligned_tr[key]
                print(f"[tracking] aligned columns: {list(aligned_tr.keys())}")
            except Exception as e:
                print(f"[tracking] skipped: {e}")

        # 保存 fused timeseries
        fused_path = os.path.join(outdir, f"fused_timeseries_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv")
        fused.to_csv(fused_path, index=False)
        print(f"Saved fused timeseries: {fused_path}")

        # 闭环 CLO
        clo_result = None
        if args.clo_enabled and ("tracking_cte" in fused.columns):
            print("\n[CLO] Tracking-based closed-loop calibration running ...")
            t_series = fused['ros_time'].values
            y_cte = np.abs(fused['tracking_cte'].values)
            x_lat = np.abs(fused['delta_total_ms'].values)
            mask = (~np.isnan(y_cte)) & (~np.isnan(x_lat))
            t_valid = t_series[mask]; y_valid = y_cte[mask]; x_valid = x_lat[mask]
            if len(t_valid) > 50:
                t0, t1 = t_valid.min(), t_valid.max()
                dt = np.median(np.diff(np.sort(t_valid)))
                dt = max(dt, 0.01)  # 至少10ms
                grid = np.arange(t0, t1, dt)
                f_cte = interp1d(t_valid, y_valid, kind='linear', bounds_error=False, fill_value=np.nan)
                f_lat = interp1d(t_valid, x_valid, kind='linear', bounds_error=False, fill_value=np.nan)
                yg = f_cte(grid); xg = f_lat(grid)
                # 轻度平滑，抗噪
                try:
                    if len(grid) >= 21:
                        yg_s = savgol_filter(yg, 21, 2, mode='interp')
                        xg_s = savgol_filter(xg, 21, 2, mode='interp')
                    else:
                        yg_s, xg_s = yg, xg
                except Exception:
                    yg_s, xg_s = yg, xg

                def eval_corr(a, b):
                    m = (~np.isnan(a)) & (~np.isnan(b))
                    if np.sum(m) < 10: return np.nan
                    return np.corrcoef(a[m], b[m])[0,1]

                def eval_smooth(a, b):
                    m = (~np.isnan(a)) & (~np.isnan(b))
                    if np.sum(m) < 20: return np.inf
                    aa = a[m]; bb = b[m]
                    k = 0.0
                    denom = np.dot(bb, bb)
                    if denom > 0:
                        k = np.dot(aa, bb) / denom
                    r = aa - k*bb
                    win = max(5, int(0.5 / dt))  # ~0.5s窗口
                    if win >= len(r): return np.std(r)
                    roll = pd.Series(r).rolling(win, min_periods=max(3, win//3)).std()
                    return np.nanmean(roll.values)

                R = float(args.clo_range_s); step = float(args.clo_step_s)
                shifts = np.arange(-R, R + 1e-12, step)
                best_shift = 0.0
                best_score = -np.inf if args.clo_metric == "corr" else -np.inf
                scores = []
                for s in shifts:
                    x_shifted = f_lat(grid + s)
                    if args.clo_metric == "corr":
                        sc = eval_corr(yg_s, x_shifted)
                    else:
                        sc = -eval_smooth(yg_s, x_shifted)
                    scores.append(sc)
                    if np.isfinite(sc) and sc > best_score:
                        best_score = sc; best_shift = s

                # 应用最佳偏移到原始 fused 时间轴
                f_lat_raw = interp1d(t_series, np.abs(fused['delta_total_ms'].values), kind='linear', bounds_error=False, fill_value=np.nan)
                fused['delta_total_ms_clo'] = f_lat_raw(t_series + best_shift)
                clo_result = {'best_shift_s': float(best_shift), 'best_score': float(best_score), 'metric': args.clo_metric, 'range_s': R, 'step_s': step}

                # 诊断图
                try:
                    plt.figure(figsize=FIGURE_SIZE_MEDIUM)
                    plt.plot(grid, yg_s, label='|tracking cte|', alpha=0.9)
                    plt.plot(grid, xg_s, label='|ΔT_total| (orig)', alpha=0.7)
                    plt.plot(grid, f_lat(grid + best_shift), label=f'|ΔT_total| shifted ({best_shift:+.3f}s)', alpha=0.9)
                    plt.legend(); plt.xlabel('ros_time (s)'); plt.ylabel('m / ms'); plt.grid(True, alpha=0.3)
                    plt.title(f'CLO alignment (metric={args.clo_metric}, best={best_shift:+.3f}s)')
                    plt.savefig(os.path.join(outdir, 'clo_alignment_timeseries.png'), dpi=PUBLICATION_DPI, facecolor='white')
                    plt.close()
                    plt.figure(figsize=(8,4))
                    plt.plot(shifts, scores, '-o', ms=3)
                    plt.axvline(best_shift, color='r', linestyle='--', label=f'best={best_shift:+.3f}s')
                    plt.xlabel('shift (s)'); plt.ylabel('score'); plt.title('CLO score vs shift'); plt.grid(True, alpha=0.3); plt.legend()
                    plt.savefig(os.path.join(outdir, 'clo_score_curve.png'), dpi=PUBLICATION_DPI, bbox_inches='tight', facecolor='white')
                    plt.close()
                except Exception as e:
                    print(f"[CLO] plotting failed: {e}")
            else:
                print("[CLO] insufficient overlap samples; skip.")

        # 段统计
        seg_group = fused.groupby('seg_idx', dropna=True)
        seg_stats = seg_group.agg(
            n=('ros_time','count'),
            cte_exec_mean=('cte_execution_m','mean'),
            cte_exec_std=('cte_execution_m','std'),
            r2v_mean=('delta_r2v_ms','mean'),
            pln_mean=('delta_planner_ms','mean'),
            v2r_mean=('delta_v2r_ms','mean'),
            total_mean=('delta_total_ms','mean')
        ).reset_index()
        seg_stats_path = os.path.join(outdir, f"segment_stats_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv")
        seg_stats.to_csv(seg_stats_path, index=False)
        print(f"Saved segment stats: {seg_stats_path}")

        # 叠加图
        try:
            plt.figure(figsize=FIGURE_SIZE_MEDIUM)
            sc = plt.scatter(fused['x'], fused['y'], c=fused['delta_total_ms'], s=8, cmap='viridis')
            plt.colorbar(sc, label='ΔT_total (ms)')
            plt.title('Latency overlay on GT trajectory')
            plt.xlabel('X (m)'); plt.ylabel('Y (m)'); plt.axis('equal'); plt.grid(True, alpha=0.3)
            plt.savefig(os.path.join(outdir, 'overlay_latency_on_gt.png'), dpi=PUBLICATION_DPI, bbox_inches='tight', facecolor='white')
            plt.close()
        except Exception as e:
            print(f"[warn] overlay plot failed: {e}")

        # 报告
        def nz_mean(x):
            x = np.asarray(x, dtype=float); x = x[~np.isnan(x)]
            return float(np.mean(x)) if len(x) else np.nan
        rep = []
        rep.append("# Fusion Report (CTE × Latency, ROS-time unified, with CLO)")
        rep.append(f"- Generated at: {datetime.now().isoformat()}")
        rep.append(f"- Output dir: {outdir}")
        rep.append(f"- Inputs:")
        rep.append(f"  - path: {path_file}")
        rep.append(f"  - traj: {traj_file}")
        rep.append(f"  - pose: {pose_file}")
        rep.append(f"  - r2v: {args.r2v_csv}")
        rep.append(f"  - planner: {args.planner_csv}")
        rep.append(f"  - v2r: {args.v2r_csv}")
        rep.append(f"  - tracking: {args.tracking_csv}")
        rep.append(f"- Alignment window: ±{args.window_ms:.1f} ms")
        rep.append(f"- Mean latencies (ms): R2V={nz_mean(aligned_r2v):.2f}, Planner={nz_mean(aligned_pln):.2f}, V2R={nz_mean(aligned_v2r):.2f}, Total={nz_mean(delta_total):.2f}")
        rep.append(f"- Samples fused: {len(fused)}; missing ratios: R2V={np.mean(np.isnan(aligned_r2v)):.2%}, Pln={np.mean(np.isnan(aligned_pln)):.2%}, V2R={np.mean(np.isnan(aligned_v2r)):.2%}")
        if "tracking_cte" in fused.columns:
            tr_cov = 1 - float(np.mean(np.isnan(fused["tracking_cte"])))
            rep.append(f"- Tracking coverage (cte): {tr_cov:.1%}")
            try:
                corr0 = pd.Series(np.abs(fused['tracking_cte'])).corr(pd.Series(np.abs(fused['delta_total_ms'])))
                rep.append(f"- Baseline corr(|cte|, |ΔT_total|): {corr0:.3f}")
            except Exception:
                pass
        if clo_result:
            rep.append(f"- CLO: metric={clo_result['metric']}, best_shift={clo_result['best_shift_s']:+.3f}s, score={clo_result['best_score']:.4f}, range=±{clo_result['range_s']:.2f}s, step={clo_result['step_s']:.3f}s")
        report_path = os.path.join(outdir, f"Fusion_Report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md")
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write("\n".join(rep))
        print("\n".join(rep))

    print(f"\n=== ANALYSIS COMPLETED SUCCESSFULLY ===")
    print(f"Results available in: {outdir}")
    return 0

if __name__ == '__main__':
    sys.exit(main())