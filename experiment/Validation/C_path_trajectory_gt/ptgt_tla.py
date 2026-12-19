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

# ===========================================
# 手动配置区域 - 在这里指定你的文件路径
# ===========================================

# 方式1: 直接指定完整路径
MANUAL_FILE_PATHS = {
    'path_file': './path_20250425_163228.log',
    'trajectory_file': './trajectory_20250425_163228.log', 
    'pose_file': './transformed_pose_20250425_163228.log',
    'output_dir': './manual_analysis_results'  # 可选，不指定则自动生成
}

# 方式2: 使用变量组合路径（如果你的文件有规律命名）
TIMESTAMP = "20250812_181747"
BASE_DIR = "./data/"
AUTO_FILE_PATHS = {
    'path_file': f'{BASE_DIR}path_{TIMESTAMP}.log',
    'trajectory_file': f'{BASE_DIR}trajectory_{TIMESTAMP}.log',
    'pose_file': f'{BASE_DIR}transformed_pose_{TIMESTAMP}.log',
    'output_dir': f'{BASE_DIR}results_{TIMESTAMP}'
}

# 选择使用哪种方式: 'manual' 或 'auto'
FILE_CONFIG_MODE = 'auto'  # 改为 'auto' 使用自动路径

# ===========================================
# 以下是原有的分析代码
# ===========================================

# --- CTE计算模块（改进版）---

def calculate_cte_to_single_path(vehicle_pos, path_points, max_distance=50.0):
    """
    计算车辆位置相对于单条路径的CTE
    使用正确的几何方法：点到线段的距离
    """
    vehicle_pos = np.asarray(vehicle_pos)
    path_points = np.asarray(path_points)

    if len(path_points) < 2:
        return np.nan, np.nan, -1

    min_distance = float('inf')
    best_cte = np.nan
    best_segment_idx = -1
    
    # 遍历所有路径线段
    for i in range(len(path_points) - 1):
        p_a = path_points[i]
        p_b = path_points[i + 1]
        
        # 计算点到线段的距离和CTE
        cte, distance = point_to_segment_distance_and_cte(vehicle_pos, p_a, p_b)
        
        if distance < min_distance:
            min_distance = distance
            best_cte = cte
            best_segment_idx = i
    
    # 如果距离太远，认为不在路径上
    if min_distance > max_distance:
        return np.nan, np.nan, -1
        
    return best_cte, min_distance, best_segment_idx

def point_to_segment_distance_and_cte(point, seg_start, seg_end):
    """
    计算点到线段的距离和CTE（带符号）
    
    Returns:
    - cte: 带符号的横向偏差（右正左负）
    - distance: 点到线段的最短距离
    """
    point = np.asarray(point)
    seg_start = np.asarray(seg_start)
    seg_end = np.asarray(seg_end)
    
    # 线段向量
    seg_vec = seg_end - seg_start
    seg_length_sq = np.dot(seg_vec, seg_vec)
    
    if seg_length_sq < 1e-10:  # 线段长度为0
        distance = np.linalg.norm(point - seg_start)
        return distance, distance  # 无方向性
    
    # 计算投影参数t
    point_vec = point - seg_start
    t = np.dot(point_vec, seg_vec) / seg_length_sq
    
    # 将t限制在[0,1]范围内（投影到线段上）
    t = max(0, min(1, t))
    
    # 计算投影点
    projection = seg_start + t * seg_vec
    
    # 计算距离
    distance = np.linalg.norm(point - projection)
    
    # 计算CTE符号（使用叉积）
    # 叉积的z分量表示方向
    cross_z = seg_vec[0] * (point[1] - seg_start[1]) - seg_vec[1] * (point[0] - seg_start[0])
    cte = np.sign(cross_z) * distance
    
    return cte, distance

def calculate_cte_based_on_correspondence(vehicle_positions, path_points, method='nearest_path_point'):
    """
    基于对应关系计算CTE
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
    """每个vehicle位置找最近的path点计算CTE"""
    cte_values = []
    distances = []
    path_indices = []
    
    for i, vehicle_pos in enumerate(vehicle_positions):
        # 找到最近的路径线段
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
    """每个path点找最近的vehicle位置计算CTE"""
    cte_values = []
    distances = []
    vehicle_indices = []
    
    for i, path_point in enumerate(path_points[:-1]):  # 除了最后一个点
        path_segment = [path_points[i], path_points[i + 1]]
        
        # 找到离这个线段最近的vehicle位置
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
    """双向对应关系"""
    # 计算两个方向的对应关系
    v_to_p = _cte_vehicle_to_path_correspondence(vehicle_positions, path_points)
    p_to_v = _cte_path_to_vehicle_correspondence(vehicle_positions, path_points)
    
    return {
        'vehicle_to_path': v_to_p,
        'path_to_vehicle': p_to_v,
        'method': 'bidirectional'
    }

def apply_smoothing(data, window_size=10, method='moving_average'):
    """
    对CTE数据应用平滑滤波
    
    Parameters:
    - data: pandas Series or numpy array
    - window_size: 滑动窗口大小
    - method: 平滑方法 ('moving_average', 'gaussian')
    """
    if isinstance(data, pd.Series):
        if method == 'moving_average':
            return data.rolling(window=window_size, center=True, min_periods=1).mean()
        elif method == 'gaussian':
            return data.rolling(window=window_size, center=True, min_periods=1, win_type='gaussian').mean(std=window_size/3)
    else:
        # 对numpy array使用pandas临时处理
        temp_series = pd.Series(data)
        if method == 'moving_average':
            smoothed = temp_series.rolling(window=window_size, center=True, min_periods=1).mean()
        elif method == 'gaussian':
            smoothed = temp_series.rolling(window=window_size, center=True, min_periods=1, win_type='gaussian').mean(std=window_size/3)
        return smoothed.values
    
    return data

# --- Curvature Analysis Functions ---

def estimate_curvature(points):
    """离散三点曲率估计"""
    pts = np.asarray(points, dtype=float)
    n = len(pts)
    kappa = np.full(n, np.nan)
    for i in range(1, n-1):
        p0, p1, p2 = pts[i-1], pts[i], pts[i+1]
        a = np.linalg.norm(p1 - p0)
        b = np.linalg.norm(p2 - p1)
        c = np.linalg.norm(p2 - p0)
        if a < 1e-6 or b < 1e-6 or c < 1e-6:
            continue
        s = (a + b + c) / 2
        area = max(s*(s-a)*(s-b)*(s-c), 0.0)**0.5
        if area < 1e-9:
            kappa[i] = 0.0
        else:
            R = (a*b*c) / (4*area)
            kappa[i] = 1.0 / R
    if n >= 3:
        kappa[0] = kappa[1]
        kappa[-1] = kappa[-2]
    return np.nan_to_num(kappa)

def pick_representative_window(idx_list, win=80):
    """选择代表性窗口"""
    if len(idx_list) == 0:
        return None, None
    idx_sorted = np.sort(idx_list)
    mid = idx_sorted[len(idx_sorted)//2]
    start = max(idx_sorted[0], mid - win//2)
    end = start + win
    return start, end

# --- 辅助函数 ---

def parse_yaml_log_file_fast(filepath, max_docs=None):
    """快速解析YAML日志文件"""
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
    """智能路径拼接"""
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
    """批量提取pose数据"""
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
    """拼接trajectory数据"""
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
            # 简单的重复检测
            if len(complete_traj) > 0 and len(current_traj_points) > 0:
                last_point = complete_traj[-1]
                first_new_point = current_traj_points[0]
                if np.linalg.norm(last_point - first_new_point) > overlap_threshold:
                    complete_traj = np.vstack([complete_traj, current_traj_points])
                else:
                    # 找到非重复点开始添加
                    for k, point in enumerate(current_traj_points):
                        if np.linalg.norm(last_point - point) > overlap_threshold:
                            complete_traj = np.vstack([complete_traj, current_traj_points[k:]])
                            break
    
    return complete_traj

def create_path_segments(points, max_gap=20.0):
    """
    将路径分割成连续的段，检测GAP
    """
    if len(points) < 2:
        return [points], []
    
    distances = np.linalg.norm(np.diff(points, axis=0), axis=1)
    gap_indices = np.where(distances > max_gap)[0]
    
    segments = []
    gaps = []
    last_idx = 0
    
    for gap_idx in gap_indices:
        # 添加当前段
        segment = points[last_idx:gap_idx+1]
        if len(segment) > 1:
            segments.append(segment)
        
        # 记录GAP信息
        gaps.append({
            'gap_distance': distances[gap_idx],
            'start_point': points[gap_idx],
            'end_point': points[gap_idx + 1],
            'start_segment': len(segments) - 1,
            'end_segment': len(segments)
        })
        
        last_idx = gap_idx + 1
    
    # 添加最后一段
    if last_idx < len(points):
        segment = points[last_idx:]
        if len(segment) > 1:
            segments.append(segment)
    
    return segments, gaps

def setup_file_paths():
    """根据配置模式设置文件路径"""
    if FILE_CONFIG_MODE == 'manual':
        config = MANUAL_FILE_PATHS
    elif FILE_CONFIG_MODE == 'auto':
        config = AUTO_FILE_PATHS
    else:
        raise ValueError(f"Invalid FILE_CONFIG_MODE: {FILE_CONFIG_MODE}")
    
    # 获取文件路径
    path_file = os.path.abspath(config['path_file'])
    trajectory_file = os.path.abspath(config['trajectory_file'])
    pose_file = os.path.abspath(config['pose_file'])
    
    # 验证文件存在
    for file_path, file_type in [(path_file, "path"), (trajectory_file, "trajectory"), (pose_file, "pose")]:
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"{file_type} file not found: {file_path}")
    
    # 设置输出目录
    if 'output_dir' in config and config['output_dir']:
        result_dir = os.path.abspath(config['output_dir'])
    else:
        # 自动生成输出目录
        experiment_name = "optimized_cte_analysis"
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        base_dir = os.path.dirname(path_file)
        result_dir = os.path.join(base_dir, "results", f"result_{experiment_name}_{timestamp}")
    
    os.makedirs(result_dir, exist_ok=True)
    
    print(f"=== FILE CONFIGURATION ({FILE_CONFIG_MODE.upper()} MODE) ===")
    print(f"Path file: {path_file}")
    print(f"Trajectory file: {trajectory_file}")
    print(f"Pose file: {pose_file}")
    print(f"Output directory: {result_dir}")
    
    return path_file, trajectory_file, pose_file, result_dir

# --- 主分析流程 ---

def main():
    try:
        # 设置文件路径
        path_file, trajectory_file, actual_pose_file, result_dir = setup_file_paths()
    except FileNotFoundError as e:
        print(f"Error: {e}")
        print("\n请检查文件路径配置:")
        print(f"- FILE_CONFIG_MODE = '{FILE_CONFIG_MODE}'")
        if FILE_CONFIG_MODE == 'manual':
            print("- MANUAL_FILE_PATHS 中的路径")
        else:
            print("- AUTO_FILE_PATHS 中的路径")
        return
    
    experiment_name = "optimized_cte_analysis"
    
    print(f"\n=== Optimized CTE Analysis ===")
    print(f"Results will be saved to: {result_dir}")
    
    # 加载数据
    print("\n1. Loading data...")
    path_msgs = parse_yaml_log_file_fast(path_file)
    traj_msgs = parse_yaml_log_file_fast(trajectory_file)
    pose_msgs = parse_yaml_log_file_fast(actual_pose_file)
    
    if not all([path_msgs, traj_msgs, pose_msgs]):
        print("Failed to load all required data")
        return
    
    # 处理数据
    print("\n2. Processing path data...")
    clean_path = smart_path_concatenation(path_msgs)
    
    print("\n3. Processing trajectory data...")
    clean_traj = extract_trajectory_points_proper(traj_msgs)
    
    print("\n4. Processing pose data...")
    pose_data = extract_pose_points_batch(pose_msgs)
    
    # 检测path中的gaps
    path_segments, gaps = create_path_segments(clean_path, max_gap=20.0)
    
    # 准备分析数据
    df_actual = pd.DataFrame(pose_data)
    vehicle_positions = df_actual[['x', 'y']].values
    
    print(f"Data summary:")
    print(f"- Path points: {len(clean_path)}")
    print(f"- Path segments: {len(path_segments)} (gaps detected: {len(gaps)})")
    print(f"- Trajectory points: {len(clean_traj)}")
    print(f"- Vehicle positions: {len(vehicle_positions)}")
    
    # 计算不同方法的CTE
    print("\n5. Calculating CTE using different methods...")
    
    # 方法1: 传统时序方法
    print("Method 1: Traditional time-based (vehicle to nearest path)")
    cte_traditional = []
    for pos in vehicle_positions:
        cte, _, _ = calculate_cte_to_single_path(pos, clean_path)
        cte_traditional.append(cte)
    
    # 方法2: Vehicle-to-path correspondence
    print("Method 2: Vehicle-to-path correspondence")
    result_v2p = calculate_cte_based_on_correspondence(vehicle_positions, clean_path, 'nearest_path_point')
    
    # 方法3: Path-to-vehicle correspondence
    print("Method 3: Path-to-vehicle correspondence")
    result_p2v = calculate_cte_based_on_correspondence(vehicle_positions, clean_path, 'nearest_vehicle_point')
    
    # 方法4: Trajectory reference
    print("Method 4: Traditional to trajectory")
    cte_trajectory = []
    for pos in vehicle_positions:
        cte, _, _ = calculate_cte_to_single_path(pos, clean_traj)
        cte_trajectory.append(cte)
    
    # 整理结果
    df_actual['cte_traditional'] = cte_traditional
    df_actual['cte_v2p'] = result_v2p['cte']
    df_actual['cte_trajectory'] = cte_trajectory
    
    df_path_based = pd.DataFrame({
        'cte_p2v': result_p2v['cte'],
        'distances': result_p2v['distances'],
        'vehicle_indices': result_p2v['vehicle_indices']
    })
    
    # 移除无效数据
    df_clean = df_actual.dropna(subset=['cte_traditional', 'cte_v2p', 'cte_trajectory'])
    
    print(f"Valid CTE data points: {len(df_clean)}")
    
    # --- Spatial Fidelity Analysis ---
    print("\n5.1 Spatial Fidelity Analysis - Curvature-based Segmentation...")
    
    # 曲率估计与分类
    kappa = estimate_curvature(clean_path)
    thr_straight = 0.005
    thr_sharp = 0.02
    curv_class = np.full(len(kappa), 'mild', dtype=object)
    curv_class[np.abs(kappa) < thr_straight] = 'straight'
    curv_class[np.abs(kappa) >= thr_sharp] = 'sharp'
    
    # 映射车辆CTE到曲率类别
    seg_idx = result_v2p['path_indices']
    cte_v2p = result_v2p['cte']
    valid_mask = (~np.isnan(cte_v2p)) & (seg_idx >= 0) & (seg_idx < len(curv_class))
    
    df_actual['seg_idx'] = seg_idx
    df_actual['curv_class'] = np.where(valid_mask, 
                                      curv_class[np.clip(seg_idx, 0, len(curv_class)-1)], 
                                      None)
    
    # 分段统计
    df_valid = df_actual[valid_mask].copy()
    if len(df_valid) > 0:
        stats_by_class = df_valid.groupby('curv_class')['cte_v2p'].agg([
            'count', 'mean', 'std', 'median'
        ]).reset_index()
        stats_by_class.to_csv(f'{result_dir}/spatial_fidelity_cte_by_curvature.csv', index=False)
        print("\nSpatial fidelity (CTE by curvature class):")
        print(stats_by_class)
    else:
        print("Warning: No valid CTE data for curvature analysis")
        stats_by_class = pd.DataFrame()
    
    # --- 生成可视化 ---
    print("\n6. Generating visualizations...")
    plt.ioff()
    
    # 颜色方案
    color_scheme = {
        'path': '#E74C3C',
        'trajectory': '#2ECC71',
        'actual': '#3498DB',
        'traditional': '#E74C3C',
        'v2p': '#3498DB',
        'trajectory_method': '#2ECC71',
        'p2v': '#F39C12'
    }
    
    # 图1: 路径对比图
    plt.figure(figsize=(18, 12))
    
    plt.subplot(2, 3, (1, 3))
    plt.plot(clean_path[:, 0], clean_path[:, 1], color=color_scheme['path'], 
             linewidth=2.5, label='Global Path', alpha=0.8)
    plt.plot(clean_traj[:, 0], clean_traj[:, 1], color=color_scheme['trajectory'], 
             linewidth=2, label='Local Trajectory', alpha=0.7)
    plt.plot(df_actual['x'], df_actual['y'], color=color_scheme['actual'], 
             linewidth=3, label='Actual Vehicle Path', alpha=0.95, zorder=5)
    
    # 标记起始点
    if len(clean_path) > 0:
        plt.plot(clean_path[0, 0], clean_path[0, 1], 'o', color=color_scheme['path'], 
                markersize=10, label='Path Start', markeredgecolor='white', markeredgewidth=2)
        plt.plot(clean_path[-1, 0], clean_path[-1, 1], 's', color=color_scheme['path'], 
                markersize=10, label='Path End', markeredgecolor='white', markeredgewidth=2)
    
    if len(df_actual) > 0:
        plt.plot(df_actual['x'].iloc[0], df_actual['y'].iloc[0], 'o', color=color_scheme['actual'], 
                markersize=12, label='Vehicle Start', markeredgecolor='white', markeredgewidth=2, zorder=6)
        plt.plot(df_actual['x'].iloc[-1], df_actual['y'].iloc[-1], 's', color=color_scheme['actual'], 
                markersize=12, label='Vehicle End', markeredgecolor='white', markeredgewidth=2, zorder=6)
    
    # 标记gaps
    if gaps:
        for i, gap in enumerate(gaps):
            plt.plot([gap['start_point'][0], gap['end_point'][0]], 
                    [gap['start_point'][1], gap['end_point'][1]], 
                    color='red', linewidth=5, alpha=0.8, linestyle='--',
                    label='Path Gaps' if i == 0 else "")
    
    plt.title('Path, Trajectory and Actual Vehicle Position Comparison', 
              fontsize=16, fontweight='bold', pad=20)
    plt.xlabel('X (meters)', fontsize=14)
    plt.ylabel('Y (meters)', fontsize=14)
    plt.legend(fontsize=11, loc='best')
    plt.grid(True, alpha=0.3)
    plt.axis('equal')
    
    # Gap分析子图
    plt.subplot(2, 3, 4)
    if gaps:
        plt.plot(clean_path[:, 0], clean_path[:, 1], color=color_scheme['path'], 
                linewidth=3, alpha=0.8, label='Original Path')
        for i, gap in enumerate(gaps):
            plt.plot([gap['start_point'][0], gap['end_point'][0]], 
                    [gap['start_point'][1], gap['end_point'][1]], 
                    'red', linewidth=4, alpha=0.9, linestyle='--')
            mid_x = (gap['start_point'][0] + gap['end_point'][0]) / 2
            mid_y = (gap['start_point'][1] + gap['end_point'][1]) / 2
            plt.text(mid_x, mid_y, f'{gap["gap_distance"]:.1f}m', 
                    fontsize=10, ha='center', va='center',
                    bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.8))
        plt.title(f'Gap Analysis ({len(gaps)} gaps detected)', fontsize=14, fontweight='bold')
    else:
        plt.plot(clean_path[:, 0], clean_path[:, 1], color=color_scheme['path'], 
                linewidth=3, alpha=0.8, label='Continuous Path')
        plt.title('Path Continuity (No gaps detected)', fontsize=14, fontweight='bold')
    
    plt.xlabel('X (meters)')
    plt.ylabel('Y (meters)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.axis('equal')
    
    # 路径段展示
    plt.subplot(2, 3, 5)
    if len(path_segments) > 1:
        colors = plt.cm.Set3(np.linspace(0, 1, len(path_segments)))
        for i, segment in enumerate(path_segments):
            plt.plot(segment[:, 0], segment[:, 1], color=colors[i], 
                    linewidth=3, label=f'Segment {i+1}')
        plt.plot(df_actual['x'], df_actual['y'], color=color_scheme['actual'], 
                linewidth=2, alpha=0.7, label='Actual Vehicle')
        plt.title(f'Path Segmentation ({len(path_segments)} segments)', fontsize=14, fontweight='bold')
        if len(path_segments) <= 6:
            plt.legend()
    else:
        plt.plot(clean_path[:, 0], clean_path[:, 1], color=color_scheme['path'], 
                linewidth=3, label='Complete Path')
        plt.plot(df_actual['x'], df_actual['y'], color=color_scheme['actual'], 
                linewidth=2, alpha=0.7, label='Actual Vehicle')
        plt.title('Continuous Path (Single segment)', fontsize=14, fontweight='bold')
        plt.legend()
    
    plt.xlabel('X (meters)')
    plt.ylabel('Y (meters)')
    plt.grid(True, alpha=0.3)
    plt.axis('equal')
    
    # 局部放大图
    plt.subplot(2, 3, 6)
    if len(clean_path) > 0:
        mid_idx = len(clean_path) // 2
        zoom_range = 50
        start_idx = max(0, mid_idx - zoom_range)
        end_idx = min(len(clean_path), mid_idx + zoom_range)
        path_zoom = clean_path[start_idx:end_idx]
        
        if len(path_zoom) > 0:
            center_x, center_y = path_zoom[len(path_zoom)//2]
            vehicle_mask = ((df_actual['x'] - center_x)**2 + (df_actual['y'] - center_y)**2) < 40**2
            vehicle_zoom = df_actual[vehicle_mask]
            
            if len(clean_traj) > 0:
                traj_distances = np.sqrt((clean_traj[:, 0] - center_x)**2 + (clean_traj[:, 1] - center_y)**2)
                traj_mask = traj_distances < 40
                traj_zoom = clean_traj[traj_mask]
            else:
                traj_zoom = np.array([]).reshape(0, 2)
            
            plt.plot(path_zoom[:, 0], path_zoom[:, 1], color=color_scheme['path'], 
                    linewidth=3, alpha=0.8, label='Global Path')
            if len(traj_zoom) > 0:
                plt.plot(traj_zoom[:, 0], traj_zoom[:, 1], color=color_scheme['trajectory'], 
                        linewidth=2.5, alpha=0.7, label='Local Trajectory')
            if len(vehicle_zoom) > 0:
                plt.plot(vehicle_zoom['x'], vehicle_zoom['y'], color=color_scheme['actual'], 
                        linewidth=3, alpha=0.95, label='Actual Vehicle')
    
    plt.title('Detail View - Middle Section', fontsize=14, fontweight='bold')
    plt.xlabel('X (meters)')
    plt.ylabel('Y (meters)')
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.axis('equal')
    
    plt.tight_layout()
    plt.savefig(f'{result_dir}/01_optimized_path_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 其余图表的代码保持不变...
    # 这里为了节省空间，省略了剩余的可视化代码
    # 你可以从原代码中复制图2-5的生成代码
    
    print(f"\n=== CTE ANALYSIS COMPLETED ===")
    print(f"Results saved to: {result_dir}")
    print(f"Configuration mode: {FILE_CONFIG_MODE}")

if __name__ == '__main__':
    main()