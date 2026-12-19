import yaml
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import pickle
from datetime import datetime
import time
from scipy.spatial.distance import cdist
from scipy.interpolate import interp1d
import argparse, re
import sys

# --- Configuration ---
def get_file_paths(timestamp):
    """Get file paths based on timestamp"""
    BASE_DIR = "./data/"
    RESULTS_DIR="./results/"
    return {
        'path_file': f'{BASE_DIR}path_{timestamp}.log',
        'trajectory_file': f'{BASE_DIR}trajectory_{timestamp}.log',
        'pose_file': f'{BASE_DIR}transformed_pose_{timestamp}.log',
        'output_dir': f'{RESULTS_DIR}results_{timestamp}'
    }

# --- CTE Calculation Module (Improved Version) ---

def calculate_cte_to_single_path(vehicle_pos, path_points, max_distance=50.0):
    """
    Calculate vehicle position CTE relative to a single path
    Using correct geometric method: point-to-line-segment distance
    """
    vehicle_pos = np.asarray(vehicle_pos)
    path_points = np.asarray(path_points)

    if len(path_points) < 2:
        return np.nan, np.nan, -1

    min_distance = float('inf')
    best_cte = np.nan
    best_segment_idx = -1
    
    # Iterate through all path segments
    for i in range(len(path_points) - 1):
        p_a = path_points[i]
        p_b = path_points[i + 1]
        
        # Calculate point-to-segment distance and CTE
        cte, distance = point_to_segment_distance_and_cte(vehicle_pos, p_a, p_b)
        
        if distance < min_distance:
            min_distance = distance
            best_cte = cte
            best_segment_idx = i
    
    # If distance is too far, consider not on path
    if min_distance > max_distance:
        return np.nan, np.nan, -1
        
    return best_cte, min_distance, best_segment_idx

def point_to_segment_distance_and_cte(point, seg_start, seg_end):
    """
    Calculate point-to-segment distance and CTE (signed)
    
    Returns:
    - cte: signed lateral deviation (right positive, left negative)
    - distance: shortest distance from point to segment
    """
    point = np.asarray(point)
    seg_start = np.asarray(seg_start)
    seg_end = np.asarray(seg_end)
    
    # Segment vector
    seg_vec = seg_end - seg_start
    seg_length_sq = np.dot(seg_vec, seg_vec)
    
    if seg_length_sq < 1e-10:  # Zero length segment
        distance = np.linalg.norm(point - seg_start)
        return distance, distance  # No directionality
    
    # Calculate projection parameter t
    point_vec = point - seg_start
    t = np.dot(point_vec, seg_vec) / seg_length_sq
    
    # Clamp t to [0,1] range (project onto segment)
    t = max(0, min(1, t))
    
    # Calculate projection point
    projection = seg_start + t * seg_vec
    
    # Calculate distance
    distance = np.linalg.norm(point - projection)
    
    # Calculate CTE sign (using cross product)
    # Z component of cross product indicates direction
    cross_z = seg_vec[0] * (point[1] - seg_start[1]) - seg_vec[1] * (point[0] - seg_start[0])
    cte = np.sign(cross_z) * distance
    
    return cte, distance

def find_corresponding_points_in_trajectory(path_segment_idx, path_points, trajectory_points, search_radius=10.0):
    """
    基于path路段找到trajectory中的对应点
    """
    if path_segment_idx < 0 or path_segment_idx >= len(path_points) - 1:
        return []
    
    # 获取path路段的中心点
    path_start = path_points[path_segment_idx]
    path_end = path_points[path_segment_idx + 1]
    path_center = (path_start + path_end) / 2
    
    # 在trajectory中寻找半径内的点
    distances = np.linalg.norm(trajectory_points - path_center, axis=1)
    nearby_indices = np.where(distances <= search_radius)[0]
    
    return nearby_indices

def find_corresponding_points_in_gt(path_segment_idx, path_points, gt_positions, search_radius=10.0):
    """
    基于path路段找到GT中的对应点
    """
    if path_segment_idx < 0 or path_segment_idx >= len(path_points) - 1:
        return []
    
    # 获取path路段的中心点
    path_start = path_points[path_segment_idx]
    path_end = path_points[path_segment_idx + 1]
    path_center = (path_start + path_end) / 2
    
    # 在GT中寻找半径内的点
    distances = np.linalg.norm(gt_positions - path_center, axis=1)
    nearby_indices = np.where(distances <= search_radius)[0]
    
    return nearby_indices

def calculate_segment_based_cte_analysis(clean_path, gt_positions, trajectory_points, curvature_classes):
    """
    基于clean path的路段进行CTE分析
    """
    print("Performing segment-based CTE analysis...")
    
    segment_analysis = []
    
    for seg_idx in range(len(clean_path) - 1):
        segment_info = {
            'segment_idx': seg_idx,
            'curvature_class': curvature_classes[seg_idx] if seg_idx < len(curvature_classes) else 'unknown',
            'path_start': clean_path[seg_idx],
            'path_end': clean_path[seg_idx + 1],
            'path_center': (clean_path[seg_idx] + clean_path[seg_idx + 1]) / 2,
            'segment_length': np.linalg.norm(clean_path[seg_idx + 1] - clean_path[seg_idx])
        }
        
        # 找到对应的GT点
        gt_indices = find_corresponding_points_in_gt(seg_idx, clean_path, gt_positions, search_radius=15.0)
        segment_info['gt_indices'] = gt_indices
        segment_info['gt_count'] = len(gt_indices)
        
        # 计算GT到path的CTE
        gt_cte_values = []
        for gt_idx in gt_indices:
            gt_pos = gt_positions[gt_idx]
            cte, _, _ = calculate_cte_to_single_path(gt_pos, clean_path[seg_idx:seg_idx+2])
            if not np.isnan(cte):
                gt_cte_values.append(cte)
        
        segment_info['gt_cte_values'] = gt_cte_values
        segment_info['gt_cte_mean'] = np.mean(gt_cte_values) if gt_cte_values else np.nan
        segment_info['gt_cte_std'] = np.std(gt_cte_values) if gt_cte_values else np.nan
        
        # 找到对应的trajectory点
        traj_indices = find_corresponding_points_in_trajectory(seg_idx, clean_path, trajectory_points, search_radius=15.0)
        segment_info['traj_indices'] = traj_indices
        segment_info['traj_count'] = len(traj_indices)
        
        # 计算trajectory到path的CTE
        traj_cte_values = []
        for traj_idx in traj_indices:
            traj_pos = trajectory_points[traj_idx]
            cte, _, _ = calculate_cte_to_single_path(traj_pos, clean_path[seg_idx:seg_idx+2])
            if not np.isnan(cte):
                traj_cte_values.append(cte)
        
        segment_info['traj_cte_values'] = traj_cte_values
        segment_info['traj_cte_mean'] = np.mean(traj_cte_values) if traj_cte_values else np.nan
        segment_info['traj_cte_std'] = np.std(traj_cte_values) if traj_cte_values else np.nan
        
        # 计算GT和trajectory之间的CTE（如果两者都有对应点）
        gt_to_traj_cte = []
        if len(gt_indices) > 0 and len(traj_indices) > 0:
            # 简化：计算GT点到trajectory的最近距离
            for gt_idx in gt_indices:
                gt_pos = gt_positions[gt_idx]
                if len(trajectory_points) > 0:
                    distances = np.linalg.norm(trajectory_points - gt_pos, axis=1)
                    min_dist_idx = np.argmin(distances)
                    # 使用trajectory中最近的两个点构成segment来计算CTE
                    if min_dist_idx < len(trajectory_points) - 1:
                        traj_segment = trajectory_points[min_dist_idx:min_dist_idx+2]
                    elif min_dist_idx > 0:
                        traj_segment = trajectory_points[min_dist_idx-1:min_dist_idx+1]
                    else:
                        continue
                    
                    if len(traj_segment) == 2:
                        cte, _, _ = calculate_cte_to_single_path(gt_pos, traj_segment)
                        if not np.isnan(cte):
                            gt_to_traj_cte.append(cte)
        
        segment_info['gt_to_traj_cte'] = gt_to_traj_cte
        segment_info['gt_to_traj_mean'] = np.mean(gt_to_traj_cte) if gt_to_traj_cte else np.nan
        segment_info['gt_to_traj_std'] = np.std(gt_to_traj_cte) if gt_to_traj_cte else np.nan
        
        segment_analysis.append(segment_info)
        
        if (seg_idx + 1) % 500 == 0:
            print(f"  Processed {seg_idx + 1}/{len(clean_path)-1} segments")
    
    return segment_analysis

def calculate_cte_based_on_correspondence(vehicle_positions, path_points, method='nearest_path_point'):
    """
    Calculate CTE based on correspondence relationship
    """
    print(f"Calculating CTE using {method} correspondence...")
    
    vehicle_positions = np.asarray(vehicle_positions)
    path_points = np.asarray(path_points)
    
    if method == 'nearest_path_point':
        return _cte_vehicle_to_path_correspondence(vehicle_positions, path_points)
    elif method == 'nearest_vehicle_point':
        return _cte_path_to_vehicle_correspondence(vehicle_positions, path_points)
    elif method == 'bidirectional':
        return _cte_bidirectional_correspondence(vehicle_positions, path_points)
    else:
        raise ValueError(f"Unknown method: {method}")

def _cte_vehicle_to_path_correspondence(vehicle_positions, path_points):
    """Each vehicle position finds nearest path point to calculate CTE"""
    cte_values = []
    distances = []
    path_indices = []
    
    for i, vehicle_pos in enumerate(vehicle_positions):
        # Find nearest path segment
        cte, distance, seg_idx = calculate_cte_to_single_path(vehicle_pos, path_points)
        cte_values.append(cte)
        distances.append(distance)
        path_indices.append(seg_idx)
        
        if (i + 1) % 1000 == 0:
            print(f"  Processed {i + 1}/{len(vehicle_positions)} vehicle positions")
    
    return {
        'cte': np.array(cte_values),
        'distances': np.array(distances),
        'path_indices': np.array(path_indices),
        'method': 'vehicle_to_path'
    }

def _cte_path_to_vehicle_correspondence(vehicle_positions, path_points):
    """Each path point finds nearest vehicle position to calculate CTE"""
    cte_values = []
    distances = []
    vehicle_indices = []
    
    for i, path_point in enumerate(path_points[:-1]):  # Exclude last point
        path_segment = [path_points[i], path_points[i + 1]]
        
        # Find vehicle position closest to this segment
        min_distance = float('inf')
        best_cte = np.nan
        best_vehicle_idx = -1
        
        for j, vehicle_pos in enumerate(vehicle_positions):
            cte, distance = point_to_segment_distance_and_cte(
                vehicle_pos, path_segment[0], path_segment[1])
            
            if distance < min_distance:
                min_distance = distance
                best_cte = cte
                best_vehicle_idx = j
        
        cte_values.append(best_cte)
        distances.append(min_distance)
        vehicle_indices.append(best_vehicle_idx)
        
        if (i + 1) % 1000 == 0:
            print(f"  Processed {i + 1}/{len(path_points)-1} path segments")
    
    return {
        'cte': np.array(cte_values),
        'distances': np.array(distances),
        'vehicle_indices': np.array(vehicle_indices),
        'method': 'path_to_vehicle'
    }

def _cte_bidirectional_correspondence(vehicle_positions, path_points):
    """Bidirectional correspondence"""
    # Calculate both directions
    v_to_p = _cte_vehicle_to_path_correspondence(vehicle_positions, path_points)
    p_to_v = _cte_path_to_vehicle_correspondence(vehicle_positions, path_points)
    
    return {
        'vehicle_to_path': v_to_p,
        'path_to_vehicle': p_to_v,
        'method': 'bidirectional'
    }

def apply_smoothing(data, window_size=10, method='moving_average'):
    """
    Apply smoothing filter to CTE data
    
    Parameters:
    - data: pandas Series or numpy array
    - window_size: sliding window size
    - method: smoothing method ('moving_average', 'gaussian')
    """
    if isinstance(data, pd.Series):
        if method == 'moving_average':
            return data.rolling(window=window_size, center=True, min_periods=1).mean()
        elif method == 'gaussian':
            return data.rolling(window=window_size, center=True, min_periods=1, win_type='gaussian').mean(std=window_size/3)
    else:
        # Use pandas temporarily for numpy array
        temp_series = pd.Series(data)
        if method == 'moving_average':
            smoothed = temp_series.rolling(window=window_size, center=True, min_periods=1).mean()
        elif method == 'gaussian':
            smoothed = temp_series.rolling(window=window_size, center=True, min_periods=1, win_type='gaussian').mean(std=window_size/3)
        return smoothed.values
    
    return data

# --- Path Cleaning Functions ---

def remove_outliers_iqr(points, iqr_factor=1.5):
    """Remove outliers using IQR method"""
    if len(points) < 4:
        return points
    
    points = np.array(points)
    
    # Calculate step distances
    distances = np.linalg.norm(np.diff(points, axis=0), axis=1)
    
    if len(distances) == 0:
        return points
    
    Q1 = np.percentile(distances, 25)
    Q3 = np.percentile(distances, 75)
    IQR = Q3 - Q1
    
    # Define outlier threshold
    upper_bound = Q3 + iqr_factor * IQR
    
    # Mark outlier transitions
    outlier_mask = distances > upper_bound
    
    # Keep first point and non-outlier transitions
    keep_mask = np.ones(len(points), dtype=bool)
    keep_mask[1:] = ~outlier_mask
    
    return points[keep_mask]

def remove_duplicates(points, threshold=0.1):
    """Remove duplicate points"""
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
    """Apply smoothing to path"""
    if len(points) < window_size:
        return points
    
    points = np.array(points)
    smoothed = np.copy(points)
    
    for i in range(len(points)):
        start_idx = max(0, i - window_size // 2)
        end_idx = min(len(points), i + window_size // 2 + 1)
        smoothed[i] = np.mean(points[start_idx:end_idx], axis=0)
    
    return smoothed

def clean_path_comprehensive(points, remove_outliers=True, remove_dups=True, smooth=False):
    """Comprehensive path cleaning"""
    if len(points) == 0:
        return points
    
    cleaned_points = np.array(points)
    
    print(f"Original points: {len(cleaned_points)}")
    
    if remove_outliers:
        cleaned_points = remove_outliers_iqr(cleaned_points)
        print(f"After outlier removal: {len(cleaned_points)}")
    
    if remove_dups:
        cleaned_points = remove_duplicates(cleaned_points)
        print(f"After duplicate removal: {len(cleaned_points)}")
    
    if smooth:
        cleaned_points = smooth_path(cleaned_points)
        print(f"After smoothing: {len(cleaned_points)}")
    
    return cleaned_points

# --- Enhanced Curvature Analysis Functions ---

def estimate_curvature_improved(points, window_size=5):
    """
    Improved curvature estimation using larger window and robust calculation
    """
    pts = np.asarray(points, dtype=float)
    n = len(pts)
    kappa = np.full(n, np.nan)
    
    # Use larger window for more stable curvature estimation
    half_window = window_size // 2
    
    for i in range(half_window, n - half_window):
        # Use points from a larger window for more stable estimation
        start_idx = max(0, i - half_window)
        end_idx = min(n, i + half_window + 1)
        
        if end_idx - start_idx < 3:
            continue
            
        window_points = pts[start_idx:end_idx]
        
        # Fit a circle through the window points using least squares
        curvature = fit_circle_curvature(window_points)
        kappa[i] = curvature
    
    # Fill edges with nearest valid values
    valid_mask = ~np.isnan(kappa)
    if np.any(valid_mask):
        first_valid = np.where(valid_mask)[0][0]
        last_valid = np.where(valid_mask)[0][-1]
        
        kappa[:first_valid] = kappa[first_valid]
        kappa[last_valid+1:] = kappa[last_valid]
    
    return np.nan_to_num(kappa)

def fit_circle_curvature(points):
    """
    Fit circle to points and return curvature (1/radius)
    """
    if len(points) < 3:
        return 0.0
    
    # Use three equally spaced points for stability
    n = len(points)
    if n == 3:
        p1, p2, p3 = points[0], points[1], points[2]
    else:
        p1, p2, p3 = points[0], points[n//2], points[-1]
    
    # Calculate curvature using three-point formula
    a = np.linalg.norm(p2 - p1)
    b = np.linalg.norm(p3 - p2)
    c = np.linalg.norm(p3 - p1)
    
    if a < 1e-6 or b < 1e-6 or c < 1e-6:
        return 0.0
    
    # Area of triangle using Heron's formula
    s = (a + b + c) / 2
    area_sq = s * (s - a) * (s - b) * (s - c)
    
    if area_sq <= 0:
        return 0.0
    
    area = np.sqrt(area_sq)
    
    if area < 1e-9:
        return 0.0
    
    # Radius of circumscribed circle
    R = (a * b * c) / (4 * area)
    
    # Curvature is 1/R
    return 1.0 / R

def classify_curvature_adaptive(points, curvature_values):
    """
    Adaptive curvature classification based on data distribution
    """
    valid_curvature = curvature_values[~np.isnan(curvature_values)]
    abs_curvature = np.abs(valid_curvature)
    
    if len(abs_curvature) == 0:
        return np.full(len(curvature_values), 'unknown', dtype=object)
    
    # Use percentiles for adaptive thresholds
    p33 = np.percentile(abs_curvature, 33)
    p67 = np.percentile(abs_curvature, 67)
    
    # Ensure minimum separation
    min_separation = 0.001
    if p67 - p33 < min_separation:
        mean_curv = np.mean(abs_curvature)
        p33 = max(0, mean_curv - min_separation)
        p67 = mean_curv + min_separation
    
    print(f"Adaptive curvature thresholds: straight < {p33:.4f}, mild < {p67:.4f}, sharp >= {p67:.4f}")
    
    # Classify
    curv_class = np.full(len(curvature_values), 'mild', dtype=object)
    abs_kappa = np.abs(curvature_values)
    
    curv_class[abs_kappa < p33] = 'straight'
    curv_class[abs_kappa >= p67] = 'sharp'
    curv_class[np.isnan(curvature_values)] = 'unknown'
    
    return curv_class

def get_segment_cte_statistics_from_analysis(segment_analysis):
    """
    从segment analysis获取CTE统计信息
    """
    segment_stats = []
    
    unique_classes = ['straight', 'mild', 'sharp']
    
    for curv_class in unique_classes:
        class_segments = [seg for seg in segment_analysis if seg['curvature_class'] == curv_class]
        
        if len(class_segments) > 0:
            # 收集所有GT CTE值
            all_gt_cte = []
            all_traj_cte = []
            all_gt_to_traj_cte = []
            
            for seg in class_segments:
                if seg['gt_cte_values']:
                    all_gt_cte.extend(seg['gt_cte_values'])
                if seg['traj_cte_values']:
                    all_traj_cte.extend(seg['traj_cte_values'])
                if seg['gt_to_traj_cte']:
                    all_gt_to_traj_cte.extend(seg['gt_to_traj_cte'])
            
            # 计算GT到Path的统计
            if all_gt_cte:
                gt_cte_array = np.array(all_gt_cte)
                gt_stats = {
                    'count': len(gt_cte_array),
                    'mean': np.mean(gt_cte_array),
                    'std': np.std(gt_cte_array),
                    'median': np.median(gt_cte_array),
                    'min': np.min(gt_cte_array),
                    'max': np.max(gt_cte_array),
                    'rmse': np.sqrt(np.mean(gt_cte_array**2)),
                    'mean_abs': np.mean(np.abs(gt_cte_array))
                }
            else:
                gt_stats = {k: np.nan for k in ['count', 'mean', 'std', 'median', 'min', 'max', 'rmse', 'mean_abs']}
                gt_stats['count'] = 0
            
            # 计算Trajectory到Path的统计
            if all_traj_cte:
                traj_cte_array = np.array(all_traj_cte)
                traj_stats = {
                    'count': len(traj_cte_array),
                    'mean': np.mean(traj_cte_array),
                    'std': np.std(traj_cte_array),
                    'median': np.median(traj_cte_array),
                    'min': np.min(traj_cte_array),
                    'max': np.max(traj_cte_array),
                    'rmse': np.sqrt(np.mean(traj_cte_array**2)),
                    'mean_abs': np.mean(np.abs(traj_cte_array))
                }
            else:
                traj_stats = {k: np.nan for k in ['count', 'mean', 'std', 'median', 'min', 'max', 'rmse', 'mean_abs']}
                traj_stats['count'] = 0
            
            # 计算GT到Trajectory的统计
            if all_gt_to_traj_cte:
                gt_to_traj_array = np.array(all_gt_to_traj_cte)
                gt_to_traj_stats = {
                    'count': len(gt_to_traj_array),
                    'mean': np.mean(gt_to_traj_array),
                    'std': np.std(gt_to_traj_array),
                    'median': np.median(gt_to_traj_array),
                    'min': np.min(gt_to_traj_array),
                    'max': np.max(gt_to_traj_array),
                    'rmse': np.sqrt(np.mean(gt_to_traj_array**2)),
                    'mean_abs': np.mean(np.abs(gt_to_traj_array))
                }
            else:
                gt_to_traj_stats = {k: np.nan for k in ['count', 'mean', 'std', 'median', 'min', 'max', 'rmse', 'mean_abs']}
                gt_to_traj_stats['count'] = 0
            
            stats = {
                'curv_class': curv_class,
                'segment_count': len(class_segments),
                'gt_to_path': gt_stats,
                'traj_to_path': traj_stats,
                'gt_to_traj': gt_to_traj_stats
            }
        else:
            stats = {
                'curv_class': curv_class,
                'segment_count': 0,
                'gt_to_path': {k: np.nan for k in ['count', 'mean', 'std', 'median', 'min', 'max', 'rmse', 'mean_abs']},
                'traj_to_path': {k: np.nan for k in ['count', 'mean', 'std', 'median', 'min', 'max', 'rmse', 'mean_abs']},
                'gt_to_traj': {k: np.nan for k in ['count', 'mean', 'std', 'median', 'min', 'max', 'rmse', 'mean_abs']}
            }
            stats['gt_to_path']['count'] = 0
            stats['traj_to_path']['count'] = 0
            stats['gt_to_traj']['count'] = 0
        
        segment_stats.append(stats)
    
    return segment_stats

def pick_representative_window(idx_list, win=80):
    """Select representative window"""
    if len(idx_list) == 0:
        return None, None
    idx_sorted = np.sort(idx_list)
    mid = idx_sorted[len(idx_sorted)//2]
    start = max(idx_sorted[0], mid - win//2)
    end = start + win
    return start, end

# --- Previous helper functions (kept unchanged) ---

def parse_yaml_log_file_fast(filepath, max_docs=None):
    """Fast parse YAML log file"""
    messages = []
    doc_count = 0
    
    print(f"Reading file: {filepath}")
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
                        
                if doc_count % 1000 == 0:
                    print(f"  Processed {doc_count} documents...")
                    
    except Exception as e:
        print(f"Error reading {filepath}: {e}")
        return None
    
    elapsed = time.time() - start_time
    print(f"Successfully loaded {len(messages)} documents in {elapsed:.2f}s")
    return messages

def smart_path_concatenation(path_msgs, distance_threshold=2.0, continuity_threshold=10.0):
    """Smart path concatenation"""
    print(f"\n=== Smart Path Concatenation ===")
    print(f"Processing {len(path_msgs)} path messages...")
    
    path_segments = []
    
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
                    'msg_id': i
                })
        except Exception as e:
            continue
    
    path_segments.sort(key=lambda x: x['timestamp'])
    print(f"Found {len(path_segments)} valid path segments")
    
    if not path_segments:
        return np.array([]).reshape(0, 2)
    
    final_path = path_segments[0]['points'].copy()
    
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
        else:
            if len(final_path) > 0:
                distances_to_existing = cdist(current_segment, final_path)
                min_distances = np.min(distances_to_existing, axis=1)
                far_points_ratio = np.sum(min_distances > distance_threshold * 2) / len(min_distances)
                
                if far_points_ratio > 0.8:
                    final_path = np.vstack([final_path, current_segment])
    
    return final_path

def extract_pose_points_batch(pose_msgs):
    """Batch extract pose data"""
    pose_data = []
    
    for i, msg in enumerate(pose_msgs):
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
        except (KeyError, TypeError):
            continue
    
    return pose_data

def extract_trajectory_points_proper(traj_msgs, overlap_threshold=0.5, max_points_per_msg=10):
    """Concatenate trajectory data"""
    traj_msgs_with_time = []
    for msg in traj_msgs:
        try:
            ts_sec = msg['header']['stamp']['sec']
            ts_nsec = msg['header']['stamp']['nanosec']
            timestamp = ts_sec + ts_nsec * 1e-9
            traj_msgs_with_time.append((timestamp, msg))
        except (KeyError, TypeError):
            continue
    
    traj_msgs_with_time.sort(key=lambda x: x[0])
    
    complete_traj = np.array([]).reshape(0, 2)
    
    for i, (timestamp, traj_msg) in enumerate(traj_msgs_with_time):
        current_traj_points = []
        for j, point in enumerate(traj_msg.get('points', [])):
            if j >= max_points_per_msg:
                break
                
            if isinstance(point, str):
                continue
            if not isinstance(point, dict):
                continue
            if 'pose' not in point or 'position' not in point['pose']:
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
        else:
            # Simple duplication detection
            if len(complete_traj) > 0 and len(current_traj_points) > 0:
                last_point = complete_traj[-1]
                first_new_point = current_traj_points[0]
                if np.linalg.norm(last_point - first_new_point) > overlap_threshold:
                    complete_traj = np.vstack([complete_traj, current_traj_points])
                else:
                    # Find non-duplicate points to start adding
                    for k, point in enumerate(current_traj_points):
                        if np.linalg.norm(last_point - point) > overlap_threshold:
                            complete_traj = np.vstack([complete_traj, current_traj_points[k:]])
                            break
    
    return complete_traj

def create_path_segments(points, max_gap=20.0):
    """
    Segment path into continuous segments, detect GAPs
    """
    if len(points) < 2:
        return [points], []
    
    distances = np.linalg.norm(np.diff(points, axis=0), axis=1)
    gap_indices = np.where(distances > max_gap)[0]
    
    segments = []
    gaps = []
    last_idx = 0
    
    for gap_idx in gap_indices:
        # Add current segment
        segment = points[last_idx:gap_idx+1]
        if len(segment) > 1:
            segments.append(segment)
        
        # Record GAP information
        gaps.append({
            'gap_distance': distances[gap_idx],
            'start_point': points[gap_idx],
            'end_point': points[gap_idx + 1],
            'start_segment': len(segments) - 1,
            'end_segment': len(segments)
        })
        
        last_idx = gap_idx + 1
    
    # Add last segment
    if last_idx < len(points):
        segment = points[last_idx:]
        if len(segment) > 1:
            segments.append(segment)
    
    return segments, gaps

def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description="CTE analysis for C_path_trajectory_gt")
    parser.add_argument("--timestamp", default="20250812_181747", 
                       help="Timestamp for data files (default: 20250812_181747)")
    return parser.parse_args()

# --- Additional Analysis Functions ---

def calculate_path_quality_metrics(path_points):
    """Calculate path quality metrics"""
    if len(path_points) < 3:
        return {}
    
    # Calculate step distances
    step_distances = np.linalg.norm(np.diff(path_points, axis=0), axis=1)
    
    # Calculate direction changes
    directions = np.diff(path_points, axis=0)
    direction_angles = np.arctan2(directions[:, 1], directions[:, 0])
    angle_changes = np.abs(np.diff(direction_angles))
    
    # Normalize angle changes to [0, pi]
    angle_changes = np.minimum(angle_changes, 2*np.pi - angle_changes)
    
    # Calculate curvature
    curvature = estimate_curvature_improved(path_points)
    
    return {
        'total_length': np.sum(step_distances),
        'avg_step_distance': np.mean(step_distances),
        'step_distance_std': np.std(step_distances),
        'max_step_distance': np.max(step_distances),
        'avg_direction_change': np.mean(angle_changes),
        'max_direction_change': np.max(angle_changes),
        'avg_curvature': np.nanmean(np.abs(curvature)),
        'max_curvature': np.nanmax(np.abs(curvature)),
        'smoothness_index': np.std(step_distances) / np.mean(step_distances)
    }

# --- Main Analysis Process ---

def main():
    # Parse arguments
    args = parse_args()
    timestamp = args.timestamp
    
    # Get file paths
    file_paths = get_file_paths(timestamp)
    
    print(f"=== Enhanced CTE Analysis Based on Clean Path Segments ===")
    print(f"Timestamp: {timestamp}")
    print(f"Results will be saved to: {file_paths['output_dir']}")
    
    # Create output directory
    os.makedirs(file_paths['output_dir'], exist_ok=True)
    
    # Check if files exist
    for file_type, file_path in file_paths.items():
        if file_type != 'output_dir' and not os.path.exists(file_path):
            print(f"Error: File not found: {file_path}")
            sys.exit(1)
    
    # Load data
    print("\n1. Loading data...")
    path_msgs = parse_yaml_log_file_fast(file_paths['path_file'])
    traj_msgs = parse_yaml_log_file_fast(file_paths['trajectory_file'])
    pose_msgs = parse_yaml_log_file_fast(file_paths['pose_file'])
    
    if not all([path_msgs, traj_msgs, pose_msgs]):
        print("Failed to load all required data")
        return
    
    # Process data
    print("\n2. Processing path data...")
    raw_path = smart_path_concatenation(path_msgs)
    
    print("\n3. Processing trajectory data...")
    raw_traj = extract_trajectory_points_proper(traj_msgs)
    
    print("\n4. Processing pose data...")
    pose_data = extract_pose_points_batch(pose_msgs)
    
    # Clean paths using comprehensive cleaning
    print("\n5. Cleaning paths...")
    clean_path = clean_path_comprehensive(raw_path, remove_outliers=True, remove_dups=True, smooth=False)
    clean_traj = clean_path_comprehensive(raw_traj, remove_outliers=True, remove_dups=True, smooth=False)
    
    # Detect path gaps
    path_segments, gaps = create_path_segments(clean_path, max_gap=20.0)
    
    # Prepare analysis data
    df_actual = pd.DataFrame(pose_data)
    vehicle_positions = df_actual[['x', 'y']].values
    
    print(f"Data summary:")
    print(f"- Raw path points: {len(raw_path)} -> Clean path points: {len(clean_path)}")
    print(f"- Raw trajectory points: {len(raw_traj)} -> Clean trajectory points: {len(clean_traj)}")
    print(f"- Path segments: {len(path_segments)} (gaps detected: {len(gaps)})")
    print(f"- Vehicle positions: {len(vehicle_positions)}")
    
    # --- Enhanced Spatial Fidelity Analysis based on Clean Path ---
    print("\n6. Enhanced Spatial Fidelity Analysis based on Clean Path...")
    
    # Improved curvature estimation and adaptive classification based on clean path
    kappa = estimate_curvature_improved(clean_path, window_size=7)
    curv_class = classify_curvature_adaptive(clean_path, kappa)
    
    # Segment-based CTE analysis
    print("\n7. Performing segment-based CTE analysis...")
    segment_analysis = calculate_segment_based_cte_analysis(clean_path, vehicle_positions, clean_traj, curv_class)
    
    # Get enhanced statistics from segment analysis
    enhanced_stats = get_segment_cte_statistics_from_analysis(segment_analysis)
    
    # Traditional CTE methods for comparison
    print("\n8. Calculating traditional CTE methods for comparison...")
    result_v2p = calculate_cte_based_on_correspondence(vehicle_positions, clean_path, 'nearest_path_point')
    
    # Organize results into DataFrame
    df_actual['cte_v2p'] = result_v2p['cte']
    df_actual['seg_idx'] = result_v2p['path_indices']
    df_actual['curv_class'] = np.where(
        (result_v2p['path_indices'] >= 0) & (result_v2p['path_indices'] < len(curv_class)), 
        curv_class[np.clip(result_v2p['path_indices'], 0, len(curv_class)-1)], 
        None
    )
    
    # Remove invalid data
    df_clean = df_actual.dropna(subset=['cte_v2p'])
    print(f"Valid traditional CTE data points: {len(df_clean)}")
    
    # Calculate path quality metrics
    print("\n9. Calculating path quality metrics...")
    path_quality = calculate_path_quality_metrics(clean_path)
    traj_quality = calculate_path_quality_metrics(clean_traj)
    
    # --- Generate enhanced visualizations ---
    print("\n10. Generating enhanced visualizations based on clean path segments...")
    plt.ioff()
    
    # Set consistent color scheme
    color_scheme = {
        'path': '#E74C3C',          # Red - Global Path
        'trajectory': '#2ECC71',     # Green - Local Trajectory  
        'actual': '#3498DB',         # Blue - Actual Vehicle Path
        'gt_to_path': '#E74C3C',     # Red - GT to Path
        'gt_to_traj': '#2ECC71',     # Green - GT to Trajectory
        'path_to_traj': '#9B59B6',   # Purple - Path to Trajectory
        'comparison': '#F39C12',     # Orange - Comparison
        'straight': '#0066CC',       # Blue - Straight
        'mild': '#FFB347',          # Orange - Mild curve
        'sharp': '#FF6B6B'          # Red - Sharp curve
    }
    
    # Figure 1: Enhanced Data Quality Assessment
    plt.figure(figsize=(20, 12))
    
    # Raw vs Clean comparison
    plt.subplot(2, 3, 1)
    if len(raw_path) > 0:
        plt.plot(raw_path[:, 0], raw_path[:, 1], 'o-', color='lightcoral', 
                 markersize=2, linewidth=1, alpha=0.6, label=f'Raw Path ({len(raw_path)} pts)')
    plt.plot(clean_path[:, 0], clean_path[:, 1], 'o-', color=color_scheme['path'], 
             markersize=3, linewidth=2, alpha=0.9, label=f'Clean Path ({len(clean_path)} pts)')
    plt.title('Path Cleaning Results', fontsize=14, fontweight='bold')
    plt.xlabel('X (meters)')
    plt.ylabel('Y (meters)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.axis('equal')
    
    plt.subplot(2, 3, 2)
    if len(raw_traj) > 0:
        plt.plot(raw_traj[:, 0], raw_traj[:, 1], 'o-', color='lightgreen', 
                 markersize=2, linewidth=1, alpha=0.6, label=f'Raw Trajectory ({len(raw_traj)} pts)')
    plt.plot(clean_traj[:, 0], clean_traj[:, 1], 'o-', color=color_scheme['trajectory'], 
             markersize=3, linewidth=2, alpha=0.9, label=f'Clean Trajectory ({len(clean_traj)} pts)')
    plt.title('Trajectory Cleaning Results', fontsize=14, fontweight='bold')
    plt.xlabel('X (meters)')
    plt.ylabel('Y (meters)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.axis('equal')
    
    # Three-layer overlay
    plt.subplot(2, 3, 3)
    plt.plot(clean_path[:, 0], clean_path[:, 1], '-', color=color_scheme['path'], 
             linewidth=3, label='Global Path', alpha=0.8)
    if len(clean_traj) > 0:
        plt.plot(clean_traj[:, 0], clean_traj[:, 1], '-', color=color_scheme['trajectory'], 
                 linewidth=2.5, label='Local Trajectory', alpha=0.7)
    plt.plot(df_actual['x'], df_actual['y'], '-', color=color_scheme['actual'], 
             linewidth=2, label='Ground Truth', alpha=0.9)
    plt.title('Three-layer Overlay', fontsize=14, fontweight='bold')
    plt.xlabel('X (meters)')
    plt.ylabel('Y (meters)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.axis('equal')
    
    # Enhanced curvature classification based on clean path
    plt.subplot(2, 3, 4)
    plt.plot(clean_path[:, 0], clean_path[:, 1], '-', color='lightgray', 
             linewidth=2, alpha=0.5, label='Path')
    
    # Color code by curvature with improved classification
    straight_idx = curv_class == 'straight'
    mild_idx = curv_class == 'mild'
    sharp_idx = curv_class == 'sharp'
    
    if np.any(straight_idx):
        plt.scatter(clean_path[straight_idx, 0], clean_path[straight_idx, 1], 
                   c=color_scheme['straight'], s=30, alpha=0.8, label='Straight', edgecolor='white', linewidth=0.5)
    if np.any(mild_idx):
        plt.scatter(clean_path[mild_idx, 0], clean_path[mild_idx, 1], 
                   c=color_scheme['mild'], s=30, alpha=0.8, label='Mild Curve', edgecolor='white', linewidth=0.5)
    if np.any(sharp_idx):
        plt.scatter(clean_path[sharp_idx, 0], clean_path[sharp_idx, 1], 
                   c=color_scheme['sharp'], s=30, alpha=0.8, label='Sharp Curve', edgecolor='white', linewidth=0.5)
    
    plt.title('Curvature Classification\n(Based on Clean Path)', fontsize=14, fontweight='bold')
    plt.xlabel('X (meters)')
    plt.ylabel('Y (meters)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.axis('equal')
    
    # Segment-based performance visualization
    plt.subplot(2, 3, 5)
    
    # Color code segments by GT-to-Path CTE performance
    for i, seg in enumerate(segment_analysis):
        if seg['gt_count'] > 0 and not np.isnan(seg['gt_cte_mean']):
            # Color based on mean CTE
            cte_val = seg['gt_cte_mean']
            # Normalize to color range
            if abs(cte_val) < 0.1:
                color = 'green'
                alpha = 0.8
            elif abs(cte_val) < 0.2:
                color = 'orange'
                alpha = 0.7
            else:
                color = 'red'
                alpha = 0.9
            
            # Plot segment
            if i < len(clean_path) - 1:
                plt.plot([clean_path[i, 0], clean_path[i+1, 0]], 
                        [clean_path[i, 1], clean_path[i+1, 1]], 
                        color=color, linewidth=4, alpha=alpha)
    
    plt.title('Segment Performance\n(Green=Good, Orange=Fair, Red=Poor)', fontsize=12, fontweight='bold')
    plt.xlabel('X (meters)')
    plt.ylabel('Y (meters)')
    plt.grid(True, alpha=0.3)
    plt.axis('equal')
    
    # Enhanced statistics comparison for different methods
    plt.subplot(2, 3, 6)
    
    if enhanced_stats:
        methods = ['GT→Path', 'Traj→Path', 'GT→Traj']
        classes = ['straight', 'mild', 'sharp']
        
        x = np.arange(len(classes))
        width = 0.25
        
        for i, method in enumerate(methods):
            if method == 'GT→Path':
                values = [stat['gt_to_path']['rmse'] for stat in enhanced_stats]
                label = 'GT to Path'
                color = color_scheme['gt_to_path']
            elif method == 'Traj→Path':
                values = [stat['traj_to_path']['rmse'] for stat in enhanced_stats]
                label = 'Trajectory to Path'
                color = color_scheme['trajectory']
            else:  # GT→Traj
                values = [stat['gt_to_traj']['rmse'] for stat in enhanced_stats]
                label = 'GT to Trajectory'
                color = color_scheme['gt_to_traj']
            
            # Replace NaN with 0 for plotting
            values = [v if not np.isnan(v) else 0 for v in values]
            
            bars = plt.bar(x + i * width, values, width, label=label, 
                          color=color, alpha=0.7, edgecolor='black')
            
            # Add value annotations
            for j, (bar, value) in enumerate(zip(bars, values)):
                if value > 0:
                    plt.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.001,
                            f'{value:.3f}', ha='center', va='bottom', fontsize=8)
        
        plt.title('Segment-based RMSE by Curvature', fontsize=12, fontweight='bold')
        plt.ylabel('RMSE (meters)')
        plt.xlabel('Curvature Class')
        plt.xticks(x + width, classes)
        plt.legend(fontsize=9)
        plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{file_paths["output_dir"]}/01_enhanced_segment_based_analysis.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # Figure 2: Detailed Segment Analysis
    plt.figure(figsize=(18, 14))
    
    # Three detail views for different curvature classes
    segment_configs = [
        ('straight', 'Straight Segment', 1),
        ('mild', 'Mild Curve', 2), 
        ('sharp', 'Sharp Curve', 3)
    ]
    
    for cls, title, subplot_idx in segment_configs:
        ax = plt.subplot(3, 3, subplot_idx)
        
        cls_segments = [seg for seg in segment_analysis if seg['curvature_class'] == cls and seg['gt_count'] > 0]
        
        if len(cls_segments) < 3:
            ax.text(0.5, 0.5, f'Insufficient {cls} segments\nwith GT data', 
                    transform=ax.transAxes, ha='center', va='center')
            ax.set_title(f'{title} (No Data)')
            ax.axis('off')
            continue
        
        # Pick a representative segment
        mid_segment = cls_segments[len(cls_segments)//2]
        seg_idx = mid_segment['segment_idx']
        
        # Define window around this segment
        win_start = max(0, seg_idx - 40)
        win_end = min(len(clean_path), seg_idx + 40)
        path_win = clean_path[win_start:win_end]
        
        ax.plot(path_win[:, 0], path_win[:, 1], '-', color=color_scheme['path'], 
                linewidth=3, alpha=0.9, label='Global Path')
        
        # Plot corresponding GT points
        center = mid_segment['path_center']
        gt_mask = np.linalg.norm(vehicle_positions - center, axis=1) < 25
        if np.any(gt_mask):
            ax.scatter(vehicle_positions[gt_mask, 0], vehicle_positions[gt_mask, 1], 
                      c=color_scheme['actual'], s=20, alpha=0.7, label='GT Points')
        
        # Plot corresponding trajectory points
        if len(clean_traj) > 0:
            traj_mask = np.linalg.norm(clean_traj - center, axis=1) < 25
            if np.any(traj_mask):
                ax.scatter(clean_traj[traj_mask, 0], clean_traj[traj_mask, 1], 
                          c=color_scheme['trajectory'], s=15, alpha=0.7, label='Traj Points')
        
        # Add statistics
        gt_stats = mid_segment['gt_cte_mean']
        gt_count = mid_segment['gt_count']
        traj_stats = mid_segment['traj_cte_mean']
        traj_count = mid_segment['traj_count']
        
        stats_text = f'GT→Path: {gt_stats:+.3f}m (n={gt_count})'
        if not np.isnan(traj_stats):
            stats_text += f'\nTraj→Path: {traj_stats:+.3f}m (n={traj_count})'
        
        ax.text(0.02, 0.98, stats_text, transform=ax.transAxes, va='top',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8))
        
        ax.set_title(f'{title} (Segment {seg_idx})', fontsize=12, fontweight='bold')
        ax.set_xlabel('X (meters)')
        ax.set_ylabel('Y (meters)')
        ax.grid(True, alpha=0.3)
        ax.axis('equal')
        if subplot_idx == 1:
            ax.legend(fontsize=9)
    
    # Curvature distribution
    plt.subplot(3, 3, 4)
    valid_kappa = kappa[~np.isnan(kappa)]
    if len(valid_kappa) > 0:
        plt.hist(valid_kappa, bins=50, alpha=0.7, color='purple', edgecolor='black')
        plt.axvline(0, color='black', linestyle='-', linewidth=1)
        
        # Add adaptive thresholds
        abs_kappa = np.abs(valid_kappa)
        p33 = np.percentile(abs_kappa, 33)
        p67 = np.percentile(abs_kappa, 67)
        
        plt.axvline(p33, color=color_scheme['straight'], linestyle='--', linewidth=2, 
                   label=f'Straight threshold ({p33:.4f})')
        plt.axvline(-p33, color=color_scheme['straight'], linestyle='--', linewidth=2)
        plt.axvline(p67, color=color_scheme['sharp'], linestyle='--', linewidth=2, 
                   label=f'Sharp threshold ({p67:.4f})')
        plt.axvline(-p67, color=color_scheme['sharp'], linestyle='--', linewidth=2)
        
        plt.xlabel('Curvature (1/m)')
        plt.ylabel('Frequency')
        plt.title('Curvature Distribution\n(Clean Path)', fontsize=12, fontweight='bold')
        plt.legend()
        plt.grid(True, alpha=0.3)
    
    # Segment statistics table
    plt.subplot(3, 3, 5)
    
    if enhanced_stats:
        table_data = []
        for stat in enhanced_stats:
            cls = stat['curv_class']
            seg_count = stat['segment_count']
            gt_count = stat['gt_to_path']['count']
            gt_rmse = stat['gt_to_path']['rmse']
            traj_count = stat['traj_to_path']['count']
            traj_rmse = stat['traj_to_path']['rmse']
            
            row = [
                cls.title(),
                seg_count,
                gt_count,
                f'{gt_rmse:.3f}' if not np.isnan(gt_rmse) else 'N/A',
                traj_count,
                f'{traj_rmse:.3f}' if not np.isnan(traj_rmse) else 'N/A'
            ]
            table_data.append(row)
        
        table = plt.table(cellText=table_data,
                         colLabels=['Class', 'Segments', 'GT Points', 'GT RMSE', 'Traj Points', 'Traj RMSE'],
                         cellLoc='center', loc='center')
        table.auto_set_font_size(False)
        table.set_fontsize(9)
        table.scale(1.2, 1.5)
        
        # Color the table rows
        for i, cls in enumerate(['straight', 'mild', 'sharp']):
            for j in range(6):
                table[(i+1, j)].set_facecolor(color_scheme[cls])
                table[(i+1, j)].set_alpha(0.3)
    
    plt.title('Segment Analysis Summary', fontsize=12, fontweight='bold')
    plt.axis('off')
    
    # CTE comparison by method and class
    plt.subplot(3, 3, 6)
    
    if enhanced_stats:
        methods = ['GT→Path', 'Traj→Path', 'GT→Traj']
        method_colors = [color_scheme['gt_to_path'], color_scheme['trajectory'], color_scheme['gt_to_traj']]
        
        for i, (method, color) in enumerate(zip(methods, method_colors)):
            mean_values = []
            class_names = []
            
            for stat in enhanced_stats:
                cls = stat['curv_class']
                if method == 'GT→Path':
                    mean_val = stat['gt_to_path']['mean']
                elif method == 'Traj→Path':
                    mean_val = stat['traj_to_path']['mean']
                else:  # GT→Traj
                    mean_val = stat['gt_to_traj']['mean']
                
                if not np.isnan(mean_val):
                    mean_values.append(mean_val)
                    class_names.append(cls)
            
            if mean_values:
                y_pos = np.arange(len(class_names)) + i * 0.25
                plt.barh(y_pos, mean_values, 0.2, label=method, color=color, alpha=0.7)
        
        plt.ylabel('Curvature Class')
        plt.xlabel('Mean CTE (meters)')
        plt.title('Mean CTE by Method and Class', fontsize=12, fontweight='bold')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.axvline(0, color='black', linestyle='-', alpha=0.5)
    
    # Coverage analysis
    plt.subplot(3, 3, 7)
    
    coverage_data = []
    for stat in enhanced_stats:
        cls = stat['curv_class']
        seg_count = stat['segment_count']
        gt_coverage = stat['gt_to_path']['count'] / max(1, seg_count)
        traj_coverage = stat['traj_to_path']['count'] / max(1, seg_count)
        
        coverage_data.append([cls, gt_coverage, traj_coverage])
    
    if coverage_data:
        classes = [row[0] for row in coverage_data]
        gt_coverage = [row[1] for row in coverage_data]
        traj_coverage = [row[2] for row in coverage_data]
        
        x = np.arange(len(classes))
        width = 0.35
        
        plt.bar(x - width/2, gt_coverage, width, label='GT Coverage', 
               color=color_scheme['actual'], alpha=0.7)
        plt.bar(x + width/2, traj_coverage, width, label='Trajectory Coverage',
               color=color_scheme['trajectory'], alpha=0.7)
        
        plt.ylabel('Points per Segment')
        plt.xlabel('Curvature Class')
        plt.title('Data Coverage by Class', fontsize=12, fontweight='bold')
        plt.xticks(x, classes)
        plt.legend()
        plt.grid(True, alpha=0.3)
    
    # Performance summary
    plt.subplot(3, 3, 8)
    
    summary_text = f"""Segment-based Analysis Summary

Total Path Segments: {len(segment_analysis)}
Segments with GT Data: {sum(1 for seg in segment_analysis if seg['gt_count'] > 0)}
Segments with Trajectory Data: {sum(1 for seg in segment_analysis if seg['traj_count'] > 0)}

Average GT Points per Segment: {np.mean([seg['gt_count'] for seg in segment_analysis]):.1f}
Average Trajectory Points per Segment: {np.mean([seg['traj_count'] for seg in segment_analysis]):.1f}

Path Quality Metrics:
- Total Length: {path_quality.get('total_length', 0):.1f} m
- Average Curvature: {path_quality.get('avg_curvature', 0):.4f} 1/m
- Smoothness Index: {path_quality.get('smoothness_index', 0):.3f}
"""
    
    plt.text(0.05, 0.95, summary_text, transform=plt.gca().transAxes, 
            fontsize=10, va='top', ha='left',
            bbox=dict(boxstyle='round,pad=0.5', facecolor='lightblue', alpha=0.8))
    plt.title('Analysis Summary', fontsize=12, fontweight='bold')
    plt.axis('off')
    
    # Error distribution
    plt.subplot(3, 3, 9)
    
    all_gt_errors = []
    all_traj_errors = []
    error_classes = []
    
    for seg in segment_analysis:
        if seg['gt_cte_values']:
            all_gt_errors.extend(seg['gt_cte_values'])
            error_classes.extend([seg['curvature_class']] * len(seg['gt_cte_values']))
    
    if all_gt_errors:
        plt.hist(all_gt_errors, bins=30, alpha=0.7, color=color_scheme['actual'], 
                edgecolor='black', label='GT to Path CTE')
        plt.axvline(0, color='black', linestyle='-', alpha=0.5)
        plt.axvline(np.mean(all_gt_errors), color='red', linestyle='--', linewidth=2,
                   label=f'Mean: {np.mean(all_gt_errors):+.3f}m')
        
        plt.xlabel('CTE (meters)')
        plt.ylabel('Frequency')
        plt.title('Overall CTE Distribution\n(Segment-based)', fontsize=12, fontweight='bold')
        plt.legend()
        plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{file_paths["output_dir"]}/02_detailed_segment_analysis.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # Figure 3: Comparison with Traditional Methods
    plt.figure(figsize=(16, 10))
    
    # Traditional vs segment-based comparison
    plt.subplot(2, 3, 1)
    
    # Calculate traditional method statistics by curvature class
    df_valid = df_clean[~df_clean['curv_class'].isna()]
    traditional_stats = []
    
    for cls in ['straight', 'mild', 'sharp']:
        cls_data = df_valid[df_valid['curv_class'] == cls]
        if len(cls_data) > 0:
            traditional_stats.append({
                'class': cls,
                'count': len(cls_data),
                'mean': cls_data['cte_v2p'].mean(),
                'rmse': np.sqrt((cls_data['cte_v2p']**2).mean())
            })
    
    if traditional_stats and enhanced_stats:
        classes = [stat['class'] for stat in traditional_stats]
        trad_rmse = [stat['rmse'] for stat in traditional_stats]
        seg_rmse = [stat['gt_to_path']['rmse'] for stat in enhanced_stats]
        
        x = np.arange(len(classes))
        width = 0.35
        
        plt.bar(x - width/2, trad_rmse, width, label='Traditional Method', 
               color='lightblue', alpha=0.7, edgecolor='black')
        plt.bar(x + width/2, seg_rmse, width, label='Segment-based Method',
               color='lightcoral', alpha=0.7, edgecolor='black')
        
        plt.ylabel('RMSE (meters)')
        plt.xlabel('Curvature Class')
        plt.title('Method Comparison: RMSE', fontsize=12, fontweight='bold')
        plt.xticks(x, classes)
        plt.legend()
        plt.grid(True, alpha=0.3)
    
    # Time series of segment performance
    plt.subplot(2, 3, 2)
    
    segment_times = []
    segment_cte = []
    segment_colors = []
    
    for i, seg in enumerate(segment_analysis):
        if seg['gt_count'] > 0 and not np.isnan(seg['gt_cte_mean']):
            segment_times.append(i)
            segment_cte.append(seg['gt_cte_mean'])
            
            cls = seg['curvature_class']
            segment_colors.append(color_scheme.get(cls, 'gray'))
    
    if segment_times:
        plt.scatter(segment_times, segment_cte, c=segment_colors, alpha=0.6, s=30)
        plt.axhline(0, color='black', linestyle='-', alpha=0.5)
        plt.xlabel('Segment Index')
        plt.ylabel('Mean CTE (meters)')
        plt.title('Segment Performance Over Path', fontsize=12, fontweight='bold')
        plt.grid(True, alpha=0.3)
    
    # CTE correlation analysis
    plt.subplot(2, 3, 3)
    
    # Correlate traditional CTE with segment-based CTE
    trad_cte_by_seg = []
    seg_cte_by_seg = []
    
    for seg in segment_analysis:
        seg_idx = seg['segment_idx']
        if seg['gt_count'] > 0 and not np.isnan(seg['gt_cte_mean']):
            # Find traditional CTE values for this segment
            mask = (df_clean['seg_idx'] == seg_idx) & (~df_clean['cte_v2p'].isna())
            if mask.any():
                trad_mean = df_clean[mask]['cte_v2p'].mean()
                trad_cte_by_seg.append(trad_mean)
                seg_cte_by_seg.append(seg['gt_cte_mean'])
    
    if len(trad_cte_by_seg) > 5:
        plt.scatter(trad_cte_by_seg, seg_cte_by_seg, alpha=0.6, s=30)
        
        # Calculate correlation
        correlation = np.corrcoef(trad_cte_by_seg, seg_cte_by_seg)[0, 1]
        
        # Add diagonal line
        min_val = min(min(trad_cte_by_seg), min(seg_cte_by_seg))
        max_val = max(max(trad_cte_by_seg), max(seg_cte_by_seg))
        plt.plot([min_val, max_val], [min_val, max_val], 'r--', alpha=0.8, linewidth=2)
        
        plt.xlabel('Traditional Method CTE (m)')
        plt.ylabel('Segment-based Method CTE (m)')
        plt.title(f'Method Correlation\nr = {correlation:.3f}', fontsize=12, fontweight='bold')
        plt.grid(True, alpha=0.3)
        plt.axis('equal')
    
    # Coverage comparison
    plt.subplot(2, 3, 4)
    
    # Traditional method coverage
    trad_coverage = len(df_clean) / len(df_actual) * 100
    
    # Segment-based coverage
    segments_with_data = sum(1 for seg in segment_analysis if seg['gt_count'] > 0)
    seg_coverage = segments_with_data / len(segment_analysis) * 100
    
    methods = ['Traditional', 'Segment-based']
    coverages = [trad_coverage, seg_coverage]
    colors = ['lightblue', 'lightcoral']
    
    bars = plt.bar(methods, coverages, color=colors, alpha=0.7, edgecolor='black')
    
    for bar, coverage in zip(bars, coverages):
        plt.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 1,
                f'{coverage:.1f}%', ha='center', va='bottom', fontweight='bold')
    
    plt.ylabel('Coverage (%)')
    plt.title('Data Coverage Comparison', fontsize=12, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.ylim(0, 100)
    
    # Error statistics comparison
    plt.subplot(2, 3, 5)
    
    if traditional_stats and enhanced_stats:
        metrics = ['Mean Abs', 'RMSE', 'Std']
        
        trad_means = [np.mean([abs(stat['mean']) for stat in traditional_stats])]
        trad_rmses = [np.mean([stat['rmse'] for stat in traditional_stats])]
        trad_stds = [np.mean([abs(stat['mean']) for stat in traditional_stats])]  # Placeholder
        
        seg_means = [np.nanmean([abs(stat['gt_to_path']['mean']) for stat in enhanced_stats])]
        seg_rmses = [np.nanmean([stat['gt_to_path']['rmse'] for stat in enhanced_stats])]
        seg_stds = [np.nanmean([stat['gt_to_path']['std'] for stat in enhanced_stats])]
        
        x = np.arange(len(metrics))
        width = 0.35
        
        plt.bar(x - width/2, [trad_means[0], trad_rmses[0], trad_stds[0]], width, 
               label='Traditional', color='lightblue', alpha=0.7, edgecolor='black')
        plt.bar(x + width/2, [seg_means[0], seg_rmses[0], seg_stds[0]], width,
               label='Segment-based', color='lightcoral', alpha=0.7, edgecolor='black')
        
        plt.ylabel('Value (meters)')
        plt.xlabel('Metric')
        plt.title('Error Metrics Comparison', fontsize=12, fontweight='bold')
        plt.xticks(x, metrics)
        plt.legend()
        plt.grid(True, alpha=0.3)
    
    # Methodology advantages
    plt.subplot(2, 3, 6)
    
    advantages_text = """Method Comparison Summary

TRADITIONAL METHOD:
✓ Point-to-point correspondence
✓ High data coverage
✓ Computational efficiency
✗ No geometric context
✗ Limited spatial analysis

SEGMENT-BASED METHOD:
✓ Geometric context preservation
✓ Curvature-aware analysis
✓ Spatial correspondence
✓ Multi-reference comparison
✗ Lower data coverage
✗ Higher computational cost

RECOMMENDATION:
Use segment-based method for:
- Spatial fidelity analysis
- Path quality assessment
- Geometric performance evaluation

Use traditional method for:
- Real-time monitoring
- Overall performance metrics
- Coverage maximization
"""
    
    plt.text(0.05, 0.95, advantages_text, transform=plt.gca().transAxes, 
            fontsize=9, va='top', ha='left',
            bbox=dict(boxstyle='round,pad=0.5', facecolor='lightyellow', alpha=0.8))
    plt.title('Methodology Comparison', fontsize=12, fontweight='bold')
    plt.axis('off')
    
    plt.tight_layout()
    plt.savefig(f'{file_paths["output_dir"]}/03_method_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # --- Generate comprehensive analysis report ---
    print("\n11. Generating comprehensive analysis report...")
    
    # Calculate overall statistics
    overall_segment_stats = {
        'total_segments': len(segment_analysis),
        'segments_with_gt': sum(1 for seg in segment_analysis if seg['gt_count'] > 0),
        'segments_with_traj': sum(1 for seg in segment_analysis if seg['traj_count'] > 0),
        'avg_gt_per_segment': np.mean([seg['gt_count'] for seg in segment_analysis]),
        'avg_traj_per_segment': np.mean([seg['traj_count'] for seg in segment_analysis])
    }
    
    # Calculate systematic bias from segment analysis
    all_segment_gt_cte = []
    for seg in segment_analysis:
        if seg['gt_cte_values']:
            all_segment_gt_cte.extend(seg['gt_cte_values'])
    
    segment_based_bias = np.mean(all_segment_gt_cte) if all_segment_gt_cte else np.nan
    traditional_bias = df_clean['cte_v2p'].mean() if len(df_clean) > 0 else np.nan
    
    report = f"""
=== ENHANCED SEGMENT-BASED CTE ANALYSIS REPORT ===
Generated at: {datetime.now()}
Timestamp: {timestamp}

=====================================================
EXECUTIVE SUMMARY
=====================================================

KEY FINDINGS:
1. SEGMENT-BASED SYSTEMATIC BIAS: {segment_based_bias:+.4f} meters
2. TRADITIONAL METHOD BIAS: {traditional_bias:+.4f} meters
3. METHODOLOGY: Clean path segment-based analysis with spatial correspondence
4. COVERAGE: {overall_segment_stats['segments_with_gt']} of {overall_segment_stats['total_segments']} segments with GT data

PERFORMANCE BY CURVATURE CLASS:
"""
    
    if enhanced_stats:
        for stat in enhanced_stats:
            cls = stat['curv_class']
            gt_rmse = stat['gt_to_path']['rmse']
            gt_count = stat['gt_to_path']['count']
            seg_count = stat['segment_count']
            report += f"- {cls.title()}: {gt_count} GT points across {seg_count} segments, RMSE: {gt_rmse:.4f}m\n"
    
    report += f"""

=====================================================
ENHANCED DATA PROCESSING
=====================================================
- Raw path points: {len(raw_path)} -> Clean path points: {len(clean_path)}
- Raw trajectory points: {len(raw_traj)} -> Clean trajectory points: {len(clean_traj)}
- Ground truth pose records: {len(df_actual)}
- Path segments analyzed: {len(segment_analysis)}
- Segments with GT correspondence: {overall_segment_stats['segments_with_gt']}
- Segments with trajectory correspondence: {overall_segment_stats['segments_with_traj']}

SEGMENT-BASED ANALYSIS METHODOLOGY:
1. Curvature classification based on clean path geometry
2. Spatial correspondence between path segments and GT/trajectory points
3. Multi-reference CTE calculation (GT→Path, Traj→Path, GT→Traj)
4. Geometric context preservation for spatial fidelity analysis

IMPROVEMENTS OVER TRADITIONAL METHOD:
✓ Spatial correspondence based on clean path segments
✓ Geometric context awareness through curvature classification
✓ Multi-reference comparison capability
✓ Enhanced spatial fidelity assessment
"""
    
    if enhanced_stats:
        report += f"\nDETAILED SEGMENT STATISTICS:\n"
        for stat in enhanced_stats:
            cls = stat['curv_class']
            report += f"\n{cls.upper()} SEGMENTS:\n"
            report += f"  - Segment count: {stat['segment_count']}\n"
            
            gt_stats = stat['gt_to_path']
            report += f"  - GT to Path: {gt_stats['count']} points, Mean: {gt_stats['mean']:+.4f}m, "
            report += f"RMSE: {gt_stats['rmse']:.4f}m, Std: {gt_stats['std']:.4f}m\n"
            
            traj_stats = stat['traj_to_path']
            if traj_stats['count'] > 0:
                report += f"  - Trajectory to Path: {traj_stats['count']} points, Mean: {traj_stats['mean']:+.4f}m, "
                report += f"RMSE: {traj_stats['rmse']:.4f}m, Std: {traj_stats['std']:.4f}m\n"
            
            gt_traj_stats = stat['gt_to_traj']
            if gt_traj_stats['count'] > 0:
                report += f"  - GT to Trajectory: {gt_traj_stats['count']} correspondences, "
                report += f"Mean: {gt_traj_stats['mean']:+.4f}m, RMSE: {gt_traj_stats['rmse']:.4f}m\n"
    
    report += f"""

=====================================================
VISUALIZATION OUTPUTS
=====================================================

GENERATED FIGURES:
- Figure 1: Enhanced segment-based analysis overview
- Figure 2: Detailed segment analysis by curvature class
- Figure 3: Comparison with traditional methods

KEY VISUALIZATIONS:
1. Segment-based path performance visualization
2. Curvature classification based on clean path
3. Spatial correspondence mapping between references
4. Multi-method performance comparison
5. Coverage and correlation analysis

=====================================================
SPATIAL FIDELITY CONCLUSIONS
=====================================================

SEGMENT-BASED PERFORMANCE:
The enhanced analysis reveals performance variations across path segments:
"""
    
    if enhanced_stats:
        best_class = min(enhanced_stats, key=lambda x: x['gt_to_path']['rmse'] if not np.isnan(x['gt_to_path']['rmse']) else float('inf'))['curv_class']
        worst_class = max(enhanced_stats, key=lambda x: x['gt_to_path']['rmse'] if not np.isnan(x['gt_to_path']['rmse']) else 0)['curv_class']
        
        report += f"- Best performance: {best_class.title()} segments\n"
        report += f"- Worst performance: {worst_class.title()} segments\n"
        
        total_gt_points = sum(stat['gt_to_path']['count'] for stat in enhanced_stats)
        for stat in enhanced_stats:
            cls = stat['curv_class']
            count = stat['gt_to_path']['count']
            percentage = (count / total_gt_points * 100) if total_gt_points > 0 else 0
            rmse = stat['gt_to_path']['rmse']
            report += f"- {cls.title()}: {count} points ({percentage:.1f}%) - RMSE: {rmse:.4f}m\n"
    
    report += f"""

SYSTEMATIC BIAS ANALYSIS:
- Segment-based bias: {segment_based_bias:+.4f}m
- Traditional method bias: {traditional_bias:+.4f}m
- Bias difference: {abs(segment_based_bias - traditional_bias):.4f}m

DATA COVERAGE:
- Traditional method: {len(df_clean) / len(df_actual) * 100:.1f}% of GT points
- Segment-based method: {overall_segment_stats['segments_with_gt'] / overall_segment_stats['total_segments'] * 100:.1f}% of path segments

=====================================================
RECOMMENDATIONS
=====================================================

METHODOLOGY SELECTION:
1. Use segment-based method for spatial fidelity analysis and path quality assessment
2. Use traditional method for real-time monitoring and high-coverage analysis
3. Combine both methods for comprehensive evaluation

TECHNICAL IMPROVEMENTS:
1. Address {abs(segment_based_bias)*100:.1f}cm systematic bias through calibration
2. Focus improvement efforts on {worst_class if 'worst_class' in locals() else 'high-curvature'} segments
3. Enhance spatial correspondence algorithms for better coverage

VALIDATION STEPS:
1. Cross-validate segment-based classification with ground truth geometry
2. Verify spatial correspondence accuracy
3. Conduct systematic bias root cause analysis

=====================================================
CONCLUSION
=====================================================

The segment-based analysis provides enhanced insights into spatial fidelity:
✓ Geometric context preservation through clean path segmentation
✓ Spatial correspondence between path segments and reference data
✓ Multi-reference comparison capability (GT→Path, Traj→Path, GT→Traj)
✓ Curvature-aware performance assessment

Key advantages over traditional methods:
- {abs(segment_based_bias)*100:.1f}cm systematic bias quantified with spatial context
- Geometric performance variations identified across path segments
- Enhanced understanding of path-trajectory-GT relationships
- Robust analysis based on cleaned path geometry

The segment-based approach enables targeted improvements for specific
geometric conditions and provides comprehensive spatial fidelity assessment.

Report generated by: Enhanced Segment-based CTE Analysis System
Analysis timestamp: {timestamp}
"""
    
    print(report)
    
    # Save all results
    with open(f'{file_paths["output_dir"]}/segment_based_comprehensive_analysis_report.txt', 'w') as f:
        f.write(report)
    
    # Save segment analysis data
    segment_df = pd.DataFrame([
        {
            'segment_idx': seg['segment_idx'],
            'curvature_class': seg['curvature_class'],
            'segment_length': seg['segment_length'],
            'gt_count': seg['gt_count'],
            'gt_cte_mean': seg['gt_cte_mean'],
            'gt_cte_std': seg['gt_cte_std'],
            'traj_count': seg['traj_count'],
            'traj_cte_mean': seg['traj_cte_mean'],
            'traj_cte_std': seg['traj_cte_std'],
            'gt_to_traj_count': len(seg['gt_to_traj_cte']),
            'gt_to_traj_mean': seg['gt_to_traj_mean'],
            'gt_to_traj_std': seg['gt_to_traj_std']
        }
        for seg in segment_analysis
    ])
    segment_df.to_csv(f'{file_paths["output_dir"]}/segment_analysis_data.csv', index=False)
    
    # Save enhanced statistics
    if enhanced_stats:
        stats_rows = []
        for stat in enhanced_stats:
            for method in ['gt_to_path', 'traj_to_path', 'gt_to_traj']:
                method_stats = stat[method]
                row = {
                    'curvature_class': stat['curv_class'],
                    'method': method,
                    'segment_count': stat['segment_count'],
                    **method_stats
                }
                stats_rows.append(row)
        
        enhanced_stats_df = pd.DataFrame(stats_rows)
        enhanced_stats_df.to_csv(f'{file_paths["output_dir"]}/enhanced_segment_statistics.csv', index=False)
    
    # Save traditional vs segment comparison
    if len(df_clean) > 0:
        df_clean.to_csv(f'{file_paths["output_dir"]}/traditional_cte_analysis.csv', index=False)
    
    # Save curvature analysis
    curvature_df = pd.DataFrame({
        'segment_idx': range(len(clean_path)),
        'x': clean_path[:, 0],
        'y': clean_path[:, 1],
        'curvature': kappa,
        'curvature_class': curv_class
    })
    curvature_df.to_csv(f'{file_paths["output_dir"]}/clean_path_curvature_analysis.csv', index=False)
    
    print(f"\n=== SEGMENT-BASED CTE ANALYSIS COMPLETED ===")
    print(f"Timestamp: {timestamp}")
    print(f"Key Findings:")
    print(f"  - Segment-based systematic bias: {segment_based_bias:+.1f} cm")
    print(f"  - Segments analyzed: {overall_segment_stats['total_segments']}")
    print(f"  - Segments with GT data: {overall_segment_stats['segments_with_gt']}")
    print(f"  - Average GT points per segment: {overall_segment_stats['avg_gt_per_segment']:.1f}")
    print(f"Results saved to: {file_paths['output_dir']}")
    print(f"Generated 3 comprehensive analysis figures:")
    print(f"  - 01_enhanced_segment_based_analysis.png")
    print(f"  - 02_detailed_segment_analysis.png")
    print(f"  - 03_method_comparison.png")

if __name__ == '__main__':
    main()