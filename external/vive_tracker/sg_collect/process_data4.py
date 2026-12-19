#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Unified Tracker data processing with NPZ input
Architecture:
1. Load NPZ data and apply original preprocessing pipeline
2. Separate preprocessing for each direction
3. Merge preprocessed data
4. Unified RANSAC + SVD + RBF registration
5. Enhanced visualization and statistics
"""
import sys
import os
import datetime
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from sklearn.neighbors import NearestNeighbors
from scipy.interpolate import griddata, RBFInterpolator
from scipy.spatial.distance import cdist
from scipy.signal import savgol_filter
from scipy.fft import fft, fftfreq
import random
from matplotlib.patches import FancyArrowPatch
from mpl_toolkits.mplot3d import proj3d
import matplotlib.patches as patches
import json
import logging
from enum import Enum
import warnings
warnings.filterwarnings('ignore')

try:
    import plotly.graph_objects as go
    import plotly.express as px
    from plotly.subplots import make_subplots
    PLOTLY_AVAILABLE = True
except ImportError:
    PLOTLY_AVAILABLE = False
    print("Warning: plotly not available, interactive plots will be disabled")

# ==================== 配置加载 ====================
def load_config(config_path="process_config.json"):
    """加载配置文件"""
    if not os.path.exists(config_path):
        print(f"Configuration file {config_path} not found. Creating default config...")
        create_default_config(config_path)
    
    with open(config_path, 'r', encoding='utf-8') as f:
        config = json.load(f)
    
    return config

def create_default_config(config_path="process_config.json"):
    """创建默认配置文件"""
    default_config = {
        "data_paths": {
            "normal_npz": "raw_data/raw_data_20251205_110211.npz",
            "crossed_npz": "raw_data/raw_data_20251205_111619.npz",
            "output_base_dir": "results"
        },
        "preprocessing": {
            "enable_stationary_filter": True,
            "stationary_window_size": 10,
            "stationary_std_threshold": 0.001,
            "stationary_detection_channels": ["distance_2", "distance_3"]
        },
        "synchronization": {
            "interpolation_tolerance_ms": 100,
            "outlier_detection": True,
            "outlier_threshold_sigma": 3.0,
            "disable_angle_interpolation": True
        },
        "pose_filtering": {
            "enable_pose_stability_filter": True,
            "roll_fluctuation_threshold": 2.0,
            "pitch_fluctuation_threshold": 2.0,
            "yaw_fluctuation_threshold": 5.0,
            "histogram_bins": 50
        },
        "segmentation": {
            "max_time_gap_ms": 150,
            "min_segment_length": 10
        },
        "filtering": {
            "sg_window_length": 7,
            "sg_polyorder": 2,
            "auto_optimize_parameters": True
        },
        "coordinate_mapping": {
            "normal": {
                "distance_to_laser_mapping": {
                    "distance_2_maps_to": "laser_z",
                    "distance_3_maps_to": "laser_x"
                },
                "coordinate_transform": {
                    "laser_x_sign": 1,
                    "laser_z_sign": 1
                }
            },
            "crossed": {
                "distance_to_laser_mapping": {
                    "distance_2_maps_to": "laser_x",
                    "distance_3_maps_to": "laser_z"
                },
                "coordinate_transform": {
                    "laser_x_sign": 1,
                    "laser_z_sign": 1
                }
            }
        },
        "physical_correction": {
            "enable_physical_correction": True,
            "physical_offset": 0.05,
            "world_target_x": 4.10,
            "world_target_z": 0.0,
            "apply_angle_projection": False,
            "coordinate_system": {
                "world_transform_method": "subtraction"
            }
        },
        "registration": {
            "ransac_min_samples": 32,
            "ransac_iterations": 2000,
            "ransac_inlier_threshold": 0.04,
            "train_test_ratio": 0.8
        },
        "visualization": {
            "generate_plots": True,
            "generate_interactive_plots": True,
            "generate_static_plots": True,
            "plot_3d_trajectories": True,
            "max_vectors_display": 200,
            "show_segment_boundaries": True,
            "generate_residual_histogram": True,
            "generate_fft_analysis": True
        },
        "output": {
            "save_synchronized_csv": True,
            "save_filtered_csv": True,
            "save_final_coordinates_csv": True
        }
    }
    
    with open(config_path, 'w', encoding='utf-8') as f:
        json.dump(default_config, f, indent=2, ensure_ascii=False)
    
    print(f"Default configuration created at {config_path}")
    return default_config

# ==================== 运动状态枚举 ====================
class MotionState(Enum):
    MOVING = "moving"
    STATIONARY = "stationary"

# ==================== NPZ数据处理器 ====================
class NPZDataProcessor:
    """NPZ数据处理器 - 集成完整的预处理流程"""
    def __init__(self, config, direction='normal'):
        self.config = config
        self.direction = direction
        self.logger = logging.getLogger(__name__)
        self.processing_stats = {}
        
    def load_npz_data(self, npz_path):
        """加载NPZ数据"""
        self.logger.info(f"Loading NPZ data from: {npz_path}")
        
        try:
            data = np.load(npz_path, allow_pickle=True)
            self.lidar_data = data['lidar_data']
            self.tracker_data = data['tracker_data']
            self.metadata = data['metadata'].item()
            
            self.logger.info(f"Loaded {len(self.lidar_data)} LiDAR samples")
            self.logger.info(f"Loaded {len(self.tracker_data)} Tracker samples")
            self.logger.info(f"Collection duration: {self.metadata.get('duration_seconds', 0):.1f}s")
            
            return True
            
        except Exception as e:
            self.logger.error(f"Error loading NPZ data: {e}")
            return False
    
    def preprocess_lidar_data(self):
        """步骤一：基于状态机的LiDAR静止数据预过滤"""
        if not self.config["preprocessing"]["enable_stationary_filter"]:
            self.logger.info("Stationary filtering disabled")
            return self.lidar_data
        
        self.logger.info("Starting LiDAR stationary data preprocessing...")
        
        window_size = self.config["preprocessing"]["stationary_window_size"]
        std_threshold = self.config["preprocessing"]["stationary_std_threshold"]
        channels = self.config["preprocessing"]["stationary_detection_channels"]
        
        state = MotionState.MOVING
        filtered_indices = []
        total_points = len(self.lidar_data)
        stationary_segments = 0
        points_removed = 0
        
        for i in range(0, total_points - window_size + 1, window_size):
            window_end = min(i + window_size, total_points)
            window_data = self.lidar_data[i:window_end]
            
            window_std = 0
            for channel in channels:
                if channel in window_data.dtype.names:
                    channel_std = np.std(window_data[channel])
                    window_std = max(window_std, channel_std)
            
            is_stationary = window_std < std_threshold
            
            if state == MotionState.MOVING:
                if is_stationary:
                    filtered_indices.append(i)
                    state = MotionState.STATIONARY
                    stationary_segments += 1
                else:
                    filtered_indices.extend(range(i, window_end))
            elif state == MotionState.STATIONARY:
                if is_stationary:
                    points_removed += (window_end - i)
                else:
                    filtered_indices.extend(range(i, window_end))
                    state = MotionState.MOVING
        
        # 处理剩余点
        if len(filtered_indices) > 0:
            last_processed = max(filtered_indices) + 1
            if last_processed < total_points:
                if state == MotionState.MOVING:
                    filtered_indices.extend(range(last_processed, total_points))
                else:
                    points_removed += (total_points - last_processed)
        
        filtered_indices = sorted(set(filtered_indices))
        filtered_lidar_data = self.lidar_data[filtered_indices]
        
        reduction = (1 - len(filtered_lidar_data) / len(self.lidar_data)) * 100
        
        self.logger.info(f"Preprocessing: {len(self.lidar_data)} -> {len(filtered_lidar_data)} points ({reduction:.1f}% reduction)")
        self.logger.info(f"Stationary segments detected: {stationary_segments}")
        
        self.processing_stats['preprocessing'] = {
            'original_points': len(self.lidar_data),
            'filtered_points': len(filtered_lidar_data),
            'points_removed': points_removed,
            'reduction_ratio': reduction,
            'stationary_segments': stationary_segments
        }
        
        return filtered_lidar_data
    
    def synchronize_data(self, preprocessed_lidar_data):
        """步骤二：数据同步"""
        self.logger.info("Starting data synchronization...")
        
        lidar_times = preprocessed_lidar_data['timestamp']
        tracker_times = self.tracker_data['timestamp']
        
        start_time = max(lidar_times[0], tracker_times[0])
        end_time = min(lidar_times[-1], tracker_times[-1])
        
        lidar_mask = (lidar_times >= start_time) & (lidar_times <= end_time)
        lidar_subset = preprocessed_lidar_data[lidar_mask]
        
        synchronized_data = []
        interpolation_stats = {'success': 0, 'failed': 0, 'outliers_removed': 0}
        tolerance = self.config["synchronization"]["interpolation_tolerance_ms"] / 1000.0
        
        for lidar_point in lidar_subset:
            t_lidar = lidar_point['timestamp']
            time_diffs = np.abs(tracker_times - t_lidar)
            closest_tracker_idx = np.argmin(time_diffs)
            
            if time_diffs[closest_tracker_idx] > tolerance:
                interpolation_stats['failed'] += 1
                continue
            
            # 插值位置，使用最近角度值
            if closest_tracker_idx == 0 or closest_tracker_idx == len(tracker_times) - 1:
                closest_tracker = self.tracker_data[closest_tracker_idx]
                interpolated_pose = {
                    'x': closest_tracker['x'],
                    'y': closest_tracker['y'],
                    'z': closest_tracker['z'],
                    'roll': closest_tracker['roll'],
                    'pitch': closest_tracker['pitch'],
                    'yaw': closest_tracker['yaw']
                }
            else:
                if tracker_times[closest_tracker_idx] <= t_lidar:
                    idx_before, idx_after = closest_tracker_idx, closest_tracker_idx + 1
                else:
                    idx_before, idx_after = closest_tracker_idx - 1, closest_tracker_idx
                
                t_before = tracker_times[idx_before]
                t_after = tracker_times[idx_after]
                alpha = (t_lidar - t_before) / (t_after - t_before) if t_after != t_before else 0
                
                tracker_before = self.tracker_data[idx_before]
                tracker_after = self.tracker_data[idx_after]
                closest_tracker = self.tracker_data[closest_tracker_idx]
                
                interpolated_pose = {
                    'x': tracker_before['x'] + alpha * (tracker_after['x'] - tracker_before['x']),
                    'y': tracker_before['y'] + alpha * (tracker_after['y'] - tracker_before['y']),
                    'z': tracker_before['z'] + alpha * (tracker_after['z'] - tracker_before['z']),
                    'roll': closest_tracker['roll'],
                    'pitch': closest_tracker['pitch'],
                    'yaw': closest_tracker['yaw']
                }
            
            # 异常值检测
            if self.config["synchronization"]["outlier_detection"]:
                distances = [lidar_point['distance_2'], lidar_point['distance_3']]
                if self.is_outlier(distances):
                    interpolation_stats['outliers_removed'] += 1
                    continue
            
            sync_point = {
                'timestamp': t_lidar,
                'distance_2': lidar_point['distance_2'],
                'distance_3': lidar_point['distance_3'],
                'x': interpolated_pose['x'],
                'y': interpolated_pose['y'],
                'z': interpolated_pose['z'],
                'roll': interpolated_pose['roll'],
                'pitch': interpolated_pose['pitch'],
                'yaw': interpolated_pose['yaw']
            }
            synchronized_data.append(sync_point)
            interpolation_stats['success'] += 1
        
        success_rate = interpolation_stats['success'] / (interpolation_stats['success'] + interpolation_stats['failed']) * 100 if (interpolation_stats['success'] + interpolation_stats['failed']) > 0 else 0
        
        self.logger.info(f"Synchronization: {interpolation_stats['success']} success, {interpolation_stats['failed']} failed ({success_rate:.1f}%)")
        self.processing_stats['synchronization'] = interpolation_stats
        
        return synchronized_data
    
    def is_outlier(self, values):
        """异常值检测"""
        threshold = self.config["synchronization"]["outlier_threshold_sigma"]
        if len(values) < 2:
            return False
        
        mean_val = np.mean(values)
        std_val = np.std(values)
        
        if std_val == 0:
            return False
        
        z_scores = [(val - mean_val) / std_val for val in values]
        return any(abs(z) > threshold for z in z_scores)
    
    def filter_by_pose_stability(self, synchronized_data):
        """步骤三：姿态稳定性过滤"""
        if not self.config["pose_filtering"]["enable_pose_stability_filter"]:
            return synchronized_data
        
        self.logger.info("Applying pose stability filtering...")
        
        if len(synchronized_data) == 0:
            return synchronized_data
        
        angles = {
            'roll': np.degrees(np.array([p['roll'] for p in synchronized_data])),
            'pitch': np.degrees(np.array([p['pitch'] for p in synchronized_data])),
            'yaw': np.degrees(np.array([p['yaw'] for p in synchronized_data]))
        }
        
        thresholds = {
            'roll': self.config["pose_filtering"]["roll_fluctuation_threshold"],
            'pitch': self.config["pose_filtering"]["pitch_fluctuation_threshold"],
            'yaw': self.config["pose_filtering"]["yaw_fluctuation_threshold"]
        }
        
        bins = self.config["pose_filtering"]["histogram_bins"]
        combined_mask = np.ones(len(synchronized_data), dtype=bool)
        stable_ranges = {}
        
        for angle_name, angle_data in angles.items():
            hist, bin_edges = np.histogram(angle_data, bins=bins)
            max_count_idx = np.argmax(hist)
            dominant_range = (bin_edges[max_count_idx], bin_edges[max_count_idx + 1])
            range_width = dominant_range[1] - dominant_range[0]
            
            self.logger.info(f"{angle_name}: range {range_width:.2f}° (threshold {thresholds[angle_name]:.2f}°)")
            
            if range_width <= thresholds[angle_name]:
                mask = (angle_data >= dominant_range[0]) & (angle_data <= dominant_range[1])
                combined_mask &= mask
                stable_ranges[angle_name] = dominant_range
                self.logger.info(f"  -> Applying filter")
            else:
                stable_ranges[angle_name] = None
                self.logger.info(f"  -> Skipping filter")
        
        filtered_data = [synchronized_data[i] for i in range(len(synchronized_data)) if combined_mask[i]]
        
        removal_ratio = (1 - len(filtered_data) / len(synchronized_data)) * 100
        self.logger.info(f"Pose filtering: {len(synchronized_data)} -> {len(filtered_data)} points ({removal_ratio:.1f}% removed)")
        
        self.processing_stats['pose_filtering'] = {
            'original_points': len(synchronized_data),
            'filtered_points': len(filtered_data),
            'points_removed': len(synchronized_data) - len(filtered_data),
            'removal_ratio': removal_ratio,
            'stable_ranges': stable_ranges
        }
        
        return filtered_data
    
    def segment_data(self, data):
        """步骤四：数据分段"""
        if len(data) < 2:
            segments = [data] if data else []
            self.processing_stats['segmentation'] = {
                'segment_count': len(segments),
                'total_points': len(data)
            }
            return segments
        
        segments = []
        current_segment = [data[0]]
        gap_threshold = self.config["segmentation"]["max_time_gap_ms"] / 1000.0
        min_length = self.config["segmentation"]["min_segment_length"]
        
        for i in range(1, len(data)):
            time_gap = data[i]['timestamp'] - data[i-1]['timestamp']
            
            if time_gap > gap_threshold:
                if len(current_segment) >= min_length:
                    segments.append(current_segment)
                current_segment = [data[i]]
            else:
                current_segment.append(data[i])
        
        if len(current_segment) >= min_length:
            segments.append(current_segment)
        
        total_points = sum(len(segment) for segment in segments)
        self.logger.info(f"Created {len(segments)} segments with {total_points} total points")
        
        self.processing_stats['segmentation'] = {
            'segment_count': len(segments),
            'total_points': total_points,
            'average_segment_length': total_points / len(segments) if len(segments) > 0 else 0
        }
        
        return segments
    
    def optimize_sg_parameters(self, segment_data):
        """自动优化SG滤波器参数"""
        if len(segment_data) < 20:
            return self.config["filtering"]["sg_window_length"], self.config["filtering"]["sg_polyorder"]
        
        d2_data = np.array([point['distance_2'] for point in segment_data])
        
        best_params = None
        best_score = float('inf')
        
        window_lengths = [5, 7, 9, 11, 13, 15]
        poly_orders = [2, 3, 4]
        
        for window in window_lengths:
            if window >= len(segment_data):
                continue
            for poly in poly_orders:
                if poly >= window:
                    continue
                
                try:
                    filtered = savgol_filter(d2_data, window, poly)
                    residuals = d2_data - filtered
                    score = np.var(residuals)
                    
                    if score < best_score:
                        best_score = score
                        best_params = (window, poly)
                except:
                    continue
        
        if best_params is None:
            return self.config["filtering"]["sg_window_length"], self.config["filtering"]["sg_polyorder"]
        
        return best_params
    
    def apply_sg_filtering(self, segments):
        """步骤五：应用SG滤波"""
        self.logger.info("Applying Savitzky-Golay filtering...")
        
        filtered_segments = []
        filter_stats = []
        
        for seg_idx, segment in enumerate(segments):
            if len(segment) < 5:
                continue
            
            if self.config["filtering"]["auto_optimize_parameters"]:
                window_length, polyorder = self.optimize_sg_parameters(segment)
            else:
                window_length = self.config["filtering"]["sg_window_length"]
                polyorder = self.config["filtering"]["sg_polyorder"]
            
            if window_length >= len(segment):
                window_length = len(segment) - 1 if len(segment) % 2 == 0 else len(segment) - 2
            if window_length % 2 == 0:
                window_length -= 1
            if polyorder >= window_length:
                polyorder = window_length - 1
            
            if window_length < 3 or polyorder < 1:
                continue
            
            timestamps = np.array([point['timestamp'] for point in segment])
            d2_raw = np.array([point['distance_2'] for point in segment])
            d3_raw = np.array([point['distance_3'] for point in segment])
            poses_raw = np.array([[point['x'], point['y'], point['z'], 
                                 point['roll'], point['pitch'], point['yaw']] for point in segment])
            
            try:
                d2_filtered = savgol_filter(d2_raw, window_length, polyorder)
                d3_filtered = savgol_filter(d3_raw, window_length, polyorder)
                
                poses_filtered = np.zeros_like(poses_raw)
                for i in range(poses_raw.shape[1]):
                    poses_filtered[:, i] = savgol_filter(poses_raw[:, i], window_length, polyorder)
                
                d2_improvement = (np.std(d2_raw) - np.std(d2_filtered)) / np.std(d2_raw) * 100 if np.std(d2_raw) > 0 else 0
                d3_improvement = (np.std(d3_raw) - np.std(d3_filtered)) / np.std(d3_raw) * 100 if np.std(d3_raw) > 0 else 0
                
                stats = {
                    'segment_id': seg_idx,
                    'points': len(segment),
                    'window_length': window_length,
                    'polyorder': polyorder,
                    'd2_std_improvement': d2_improvement,
                    'd3_std_improvement': d3_improvement
                }
                filter_stats.append(stats)
                
                filtered_segment = []
                for i in range(len(segment)):
                    filtered_point = {
                        'timestamp': timestamps[i],
                        'distance_2': d2_filtered[i],
                        'distance_3': d3_filtered[i],
                        'x': poses_filtered[i, 0],
                        'y': poses_filtered[i, 1],
                        'z': poses_filtered[i, 2],
                        'roll': poses_filtered[i, 3],
                        'pitch': poses_filtered[i, 4],
                        'yaw': poses_filtered[i, 5],
                        'segment_id': seg_idx
                    }
                    filtered_segment.append(filtered_point)
                
                filtered_segments.append(filtered_segment)
                self.logger.info(f"  Segment {seg_idx}: {len(filtered_segment)} points, D2 improvement: {d2_improvement:.1f}%")
                
            except Exception as e:
                self.logger.error(f"  Segment {seg_idx} filtering failed: {e}")
                continue
        
        self.logger.info(f"Filtered {len(filtered_segments)} segments")
        self.processing_stats['filtering'] = filter_stats
        return filtered_segments
    
    def apply_physical_correction(self, filtered_segments):
        """步骤六：物理校正和坐标映射"""
        if not self.config["physical_correction"]["enable_physical_correction"]:
            return None
        
        self.logger.info("Applying physical correction and coordinate mapping...")
        
        filtered_data = []
        for segment in filtered_segments:
            filtered_data.extend(segment)
        
        if not filtered_data:
            return None
        
        df = pd.DataFrame(filtered_data)
        
        # 获取坐标映射配置
        mapping_config = self.config["coordinate_mapping"][self.direction]
        distance_mapping = mapping_config["distance_to_laser_mapping"]
        transform_config = mapping_config.get("coordinate_transform", {})
        offset = self.config["physical_correction"]["physical_offset"]
        
        # 应用坐标映射
        if distance_mapping["distance_2_maps_to"] == "laser_z":
            df['laser_z_distance'] = df['distance_2'] + offset
            df['laser_x_distance'] = df['distance_3'] + offset
        else:
            df['laser_x_distance'] = df['distance_2'] + offset
            df['laser_z_distance'] = df['distance_3'] + offset
        
        # 应用坐标变换符号
        laser_x_sign = transform_config.get("laser_x_sign", 1)
        laser_z_sign = transform_config.get("laser_z_sign", 1)
        
        df['laser_x_distance'] *= laser_x_sign
        df['laser_z_distance'] *= laser_z_sign
        
        # 角度投影校正
        if self.config["physical_correction"]["apply_angle_projection"]:
            df['yaw_rad'] = df['yaw']
            df['pitch_rad'] = df['pitch']
            mean_yaw = np.mean(df['yaw_rad'])
            mean_pitch = np.mean(df['pitch_rad'])
            
            df['yaw_deviation'] = df['yaw_rad'] - mean_yaw
            df['pitch_deviation'] = df['pitch_rad'] - mean_pitch
            
            df['laser_z_corrected'] = df['laser_z_distance'] * np.cos(df['yaw_deviation']) * np.cos(df['pitch_deviation'])
            df['laser_x_corrected'] = df['laser_x_distance'] * np.cos(df['yaw_deviation']) * np.cos(df['pitch_deviation'])
        else:
            df['laser_z_corrected'] = df['laser_z_distance']
            df['laser_x_corrected'] = df['laser_x_distance']
        
        # 世界坐标系转换
        world_target_x = self.config["physical_correction"]["world_target_x"]
        world_target_z = self.config["physical_correction"]["world_target_z"]
        transform_method = self.config["physical_correction"].get("coordinate_system", {}).get("world_transform_method", "subtraction")
        
        if transform_method == "subtraction":
            df['world_x'] = world_target_x - df['laser_x_corrected']
            df['world_z'] = world_target_z - df['laser_z_corrected']
        elif transform_method == "addition":
            df['world_x'] = world_target_x + df['laser_x_corrected']
            df['world_z'] = world_target_z + df['laser_z_corrected']
        else:
            df['world_x'] = df['laser_x_corrected']
            df['world_z'] = df['laser_z_corrected']
        
        # 为SVD准备数据
        df['laser_x'] = df['world_x']
        df['laser_z'] = df['world_z']
        df['tracker_x'] = df['x']
        df['tracker_z'] = df['z']
        df['direction'] = self.direction
        
        self.logger.info(f"Physical correction completed for {self.direction}")
        self.logger.info(f"Final dataset: {len(df)} points")
        
        return df
    
    def process(self, npz_path):
        """执行完整的预处理流程"""
        self.logger.info(f"{'='*80}")
        self.logger.info(f"Processing {self.direction.upper()} direction")
        self.logger.info(f"{'='*80}")
        
        if not self.load_npz_data(npz_path):
            return None
        
        preprocessed_lidar = self.preprocess_lidar_data()
        synchronized_data = self.synchronize_data(preprocessed_lidar)
        
        if not synchronized_data:
            self.logger.error("Synchronization failed")
            return None
        
        pose_filtered_data = self.filter_by_pose_stability(synchronized_data)
        
        if not pose_filtered_data:
            self.logger.error("Pose filtering resulted in no data")
            return None
        
        segments = self.segment_data(pose_filtered_data)
        
        if not segments:
            self.logger.error("Segmentation failed")
            return None
        
        filtered_segments = self.apply_sg_filtering(segments)
        
        if not filtered_segments:
            self.logger.error("SG filtering failed")
            return None
        
        final_df = self.apply_physical_correction(filtered_segments)
        
        # 保存处理统计
        final_df.attrs['processing_stats'] = self.processing_stats
        final_df.attrs['synchronized_data'] = synchronized_data
        final_df.attrs['filtered_segments'] = filtered_segments
        
        return final_df

# ==================== 统一配准处理器 ====================
class UnifiedRegistration:
    """统一的配准处理器"""
    def __init__(self, config, img_dir, result_dir):
        self.config = config
        self.img_dir = img_dir
        self.result_dir = result_dir
        self.logger = logging.getLogger(__name__)
        
        os.makedirs(img_dir, exist_ok=True)
        os.makedirs(result_dir, exist_ok=True)
        
        self.T_svd = None
        self.deformation_model = None
    
    def prepare_point_clouds(self, df):
        """准备点云数据"""
        self.logger.info("Preparing point clouds for registration...")
        
        positions_A = np.column_stack([
            df['tracker_x'].values,
            np.zeros(len(df)),
            df['tracker_z'].values
        ])
        
        positions_B = np.column_stack([
            df['laser_x'].values,
            np.zeros(len(df)),
            df['laser_z'].values
        ])
        
        self.logger.info(f"Source points (Tracker): {len(positions_A)}")
        self.logger.info(f"Target points (Laser): {len(positions_B)}")
        
        return positions_A, positions_B
    
    def split_train_test(self, positions_A, positions_B, df):
        """划分训练集和测试集"""
        train_ratio = self.config['registration']['train_test_ratio']
        total_points = len(positions_A)
        train_size = int(total_points * train_ratio)
        
        np.random.seed(42)
        all_indices = np.arange(total_points)
        np.random.shuffle(all_indices)
        
        train_indices = all_indices[:train_size]
        test_indices = all_indices[train_size:]
        
        self.logger.info(f"Training set: {len(train_indices)} points ({train_ratio*100:.0f}%)")
        self.logger.info(f"Test set: {len(test_indices)} points ({(1-train_ratio)*100:.0f}%)")
        
        return {
            'train_A': positions_A[train_indices],
            'train_B': positions_B[train_indices],
            'test_A': positions_A[test_indices],
            'test_B': positions_B[test_indices],
            'train_indices': train_indices,
            'test_indices': test_indices
        }
    
    def ransac_filter(self, positions_A, positions_B):
        """RANSAC滤波"""
        self.logger.info("Performing RANSAC filtering...")
        
        min_samples = self.config['registration']['ransac_min_samples']
        max_iterations = self.config['registration']['ransac_iterations']
        inlier_threshold = self.config['registration']['ransac_inlier_threshold']
        
        best_inlier_count = 0
        best_inliers = None
        
        for iteration in range(max_iterations):
            if len(positions_A) <= min_samples:
                sample_indices = np.arange(len(positions_A))
            else:
                sample_indices = np.random.choice(len(positions_A), min_samples, replace=False)
            
            sample_A = positions_A[sample_indices]
            sample_B = positions_B[sample_indices]
            
            try:
                R, t = self._compute_2d_svd(sample_A, sample_B)
                inliers, distances = self._count_inliers(positions_A, positions_B, R, t, inlier_threshold)
                inlier_count = np.sum(inliers)
                
                if inlier_count > best_inlier_count:
                    best_inlier_count = inlier_count
                    best_inliers = inliers.copy()
            except:
                continue
        
        if best_inliers is None:
            self.logger.error("RANSAC failed")
            return None, None, None, None
        
        inlier_A = positions_A[best_inliers]
        inlier_B = positions_B[best_inliers]
        outlier_A = positions_A[~best_inliers]
        outlier_B = positions_B[~best_inliers]
        
        self.logger.info(f"RANSAC: {best_inlier_count}/{len(positions_A)} inliers ({best_inlier_count/len(positions_A)*100:.1f}%)")
        
        return inlier_A, inlier_B, outlier_A, outlier_B
    
    def _compute_2d_svd(self, points_A, points_B):
        """计算2D SVD变换"""
        points_A_xz = points_A[:, [0, 2]]
        points_B_xz = points_B[:, [0, 2]]
        
        centroid_A = np.mean(points_A_xz, axis=0)
        centroid_B = np.mean(points_B_xz, axis=0)
        
        A_centered = points_A_xz - centroid_A
        B_centered = points_B_xz - centroid_B
        
        H = np.dot(A_centered.T, B_centered)
        U, S, Vt = np.linalg.svd(H)
        R = np.dot(Vt.T, U.T)
        
        if np.linalg.det(R) < 0:
            Vt[-1, :] *= -1
            R = np.dot(Vt.T, U.T)
        
        t = centroid_B - np.dot(R, centroid_A)
        
        return R, t
    
    def _count_inliers(self, positions_A, positions_B, R, t, threshold):
        """计算内点"""
        transformed = self._apply_2d_transform(positions_A, R, t)
        distances = np.sqrt((transformed[:, 0] - positions_B[:, 0])**2 + 
                           (transformed[:, 2] - positions_B[:, 2])**2)
        inliers = distances < threshold
        return inliers, distances
    
    def _apply_2d_transform(self, points, R, t):
        """应用2D变换"""
        points_xz = points[:, [0, 2]]
        transformed_xz = np.dot(points_xz, R.T) + t
        
        result = np.zeros_like(points)
        result[:, [0, 2]] = transformed_xz
        result[:, 1] = 0
        
        return result
    
    def compute_svd_transformation(self, inlier_A, inlier_B):
        """计算SVD变换"""
        self.logger.info("Computing SVD transformation...")
        
        R, t = self._compute_2d_svd(inlier_A, inlier_B)
        
        self.T_svd = np.eye(4)
        self.T_svd[0, 0] = R[0, 0]
        self.T_svd[0, 2] = R[0, 1]
        self.T_svd[2, 0] = R[1, 0]
        self.T_svd[2, 2] = R[1, 1]
        self.T_svd[0, 3] = t[0]
        self.T_svd[2, 3] = t[1]
        
        return self.T_svd
    
    def learn_deformation(self, transformed_points, target_points):
        """学习非刚性形变"""
        self.logger.info("Learning non-rigid deformation...")
        
        residual_vectors = target_points - transformed_points
        source_xz = transformed_points[:, [0, 2]]
        residual_xz = residual_vectors[:, [0, 2]]
        
        try:
            rbf_x = RBFInterpolator(source_xz, residual_xz[:, 0], 
                                   kernel='thin_plate_spline', smoothing=0.001)
            rbf_z = RBFInterpolator(source_xz, residual_xz[:, 1], 
                                   kernel='thin_plate_spline', smoothing=0.001)
            
            self.deformation_model = {'rbf_x': rbf_x, 'rbf_z': rbf_z}
            self.logger.info(f"Deformation model learned with {len(transformed_points)} points")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to learn deformation: {e}")
            return False
    
    def apply_deformation(self, query_points):
        """应用非刚性形变"""
        if self.deformation_model is None:
            return np.zeros_like(query_points)
        
        query_xz = query_points[:, [0, 2]]
        
        try:
            deformation_x = self.deformation_model['rbf_x'](query_xz)
            deformation_z = self.deformation_model['rbf_z'](query_xz)
            
            deformation = np.zeros_like(query_points)
            deformation[:, 0] = deformation_x
            deformation[:, 2] = deformation_z
            
            return deformation
            
        except Exception as e:
            self.logger.error(f"Failed to apply deformation: {e}")
            return np.zeros_like(query_points)
    
    def apply_full_transformation(self, points):
        """应用完整变换"""
        points_homo = np.hstack([points, np.ones((points.shape[0], 1))])
        svd_transformed = np.dot(self.T_svd, points_homo.T).T[:, :3]
        svd_transformed[:, 1] = 0
        
        deformation = self.apply_deformation(svd_transformed)
        final_transformed = svd_transformed + deformation
        final_transformed[:, 1] = 0
        
        return final_transformed
    
    def calculate_rmse(self, actual, predicted):
        """计算RMSE"""
        rmse_x = np.sqrt(np.mean((actual[:, 0] - predicted[:, 0])**2))
        rmse_z = np.sqrt(np.mean((actual[:, 2] - predicted[:, 2])**2))
        overall_rmse = np.sqrt(rmse_x**2 + rmse_z**2)
        
        return {
            'lateral_rmse': rmse_x,
            'longitudinal_rmse': rmse_z,
            'overall_rmse': overall_rmse
        }
    
    def perform_registration(self, df):
        """执行配准"""
        self.logger.info(f"{'='*80}")
        self.logger.info("Starting Unified Registration")
        self.logger.info(f"{'='*80}")
        
        positions_A, positions_B = self.prepare_point_clouds(df)
        split_data = self.split_train_test(positions_A, positions_B, df)
        
        train_inlier_A, train_inlier_B, _, _ = self.ransac_filter(
            split_data['train_A'], split_data['train_B'])
        
        if train_inlier_A is None:
            return None
        
        self.compute_svd_transformation(train_inlier_A, train_inlier_B)
        
        train_svd_transformed = self._apply_2d_transform(
            train_inlier_A,
            self.T_svd[[0, 2], :][:, [0, 2]],
            self.T_svd[[0, 2], 3]
        )
        
        train_svd_rmse = self.calculate_rmse(train_inlier_B, train_svd_transformed)
        self.logger.info(f"Training SVD RMSE: {train_svd_rmse['overall_rmse']*1000:.3f}mm")
        
        self.learn_deformation(train_svd_transformed, train_inlier_B)
        
        train_final = self.apply_full_transformation(train_inlier_A)
        train_final_rmse = self.calculate_rmse(train_inlier_B, train_final)
        self.logger.info(f"Training Final RMSE: {train_final_rmse['overall_rmse']*1000:.3f}mm")
        
        test_final = self.apply_full_transformation(split_data['test_A'])
        test_final_rmse = self.calculate_rmse(split_data['test_B'], test_final)
        self.logger.info(f"Test Final RMSE: {test_final_rmse['overall_rmse']*1000:.3f}mm")
        
        self._save_results(df, positions_A, train_svd_rmse, train_final_rmse, test_final_rmse)
        
        return {
            'T_svd': self.T_svd,
            'train_rmse': train_final_rmse,
            'test_rmse': test_final_rmse,
            'positions_A': positions_A,
            'positions_B': positions_B
        }
    
    def _save_results(self, df, positions_A, train_svd_rmse, train_final_rmse, test_final_rmse):
        """保存结果"""
        final_positions = self.apply_full_transformation(positions_A)
        
        output_df = df.copy()
        output_df['final_x'] = final_positions[:, 0]
        output_df['final_y'] = final_positions[:, 1]
        output_df['final_z'] = final_positions[:, 2]
        
        output_csv = os.path.join(self.result_dir, 'final_coordinates.csv')
        output_df.to_csv(output_csv, index=False)
        self.logger.info(f"Saved final coordinates to: {output_csv}")
        
        summary_file = os.path.join(self.result_dir, 'registration_summary.txt')
        with open(summary_file, 'w') as f:
            f.write("Unified Registration Summary\n")
            f.write("=" * 80 + "\n\n")
            f.write(f"Training SVD RMSE: {train_svd_rmse['overall_rmse']*1000:.3f}mm\n")
            f.write(f"Training Final RMSE: {train_final_rmse['overall_rmse']*1000:.3f}mm\n")
            f.write(f"Test Final RMSE: {test_final_rmse['overall_rmse']*1000:.3f}mm\n")

# ==================== 可视化增强模块 ====================
class EnhancedVisualization:
    """增强的可视化模块"""
    def __init__(self, config, img_dir):
        self.config = config
        self.img_dir = img_dir
        self.logger = logging.getLogger(__name__)
        
    def compute_matched_residuals(self, synchronized_data, filtered_data):
        """计算物理对应点的残差"""
        if not synchronized_data or not filtered_data:
            return np.array([]), np.array([])
        
        sync_times = np.array([p['timestamp'] for p in synchronized_data])
        filt_times = np.array([p['timestamp'] for p in filtered_data])
        
        residuals_d2 = []
        residuals_d3 = []
        
        for filt_point in filtered_data:
            filt_time = filt_point['timestamp']
            time_diffs = np.abs(sync_times - filt_time)
            closest_idx = np.argmin(time_diffs)
            
            if time_diffs[closest_idx] < 0.1:
                sync_point = synchronized_data[closest_idx]
                residuals_d2.append(sync_point['distance_2'] - filt_point['distance_2'])
                residuals_d3.append(sync_point['distance_3'] - filt_point['distance_3'])
        
        return np.array(residuals_d2), np.array(residuals_d3)
    
    def generate_enhanced_static_plots(self, df_normal, df_crossed, final_df):
        """生成增强的静态图表"""
        self.logger.info("Generating enhanced static plots...")
        
        fig, axes = plt.subplots(3, 3, figsize=(24, 18))
        fig.suptitle('Enhanced Data Processing Results', fontsize=16, fontweight='bold')
        
        # 提取数据
        for df, label, color in [(df_normal, 'Normal', 'blue'), (df_crossed, 'Crossed', 'red')]:
            if df is None:
                continue
            
            times = df['timestamp'].values - df['timestamp'].values[0]
            
            # 距离图表
            axes[0, 0].plot(times, df['laser_x'].values * 1000, color=color, alpha=0.6, label=f'{label} X')
            axes[0, 1].plot(times, df['laser_z'].values * 1000, color=color, alpha=0.6, label=f'{label} Z')
            
            # Tracker位置
            axes[1, 0].plot(times, df['tracker_x'].values * 1000, color=color, alpha=0.6, label=f'{label} Tracker X')
            axes[1, 1].plot(times, df['tracker_z'].values * 1000, color=color, alpha=0.6, label=f'{label} Tracker Z')
        
        axes[0, 0].set_title('Laser X Distance')
        axes[0, 0].set_ylabel('Distance (mm)')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        axes[0, 1].set_title('Laser Z Distance')
        axes[0, 1].set_ylabel('Distance (mm)')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        axes[1, 0].set_title('Tracker X Position')
        axes[1, 0].set_ylabel('Position (mm)')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        axes[1, 1].set_title('Tracker Z Position')
        axes[1, 1].set_ylabel('Position (mm)')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
        
        # 最终坐标
        if final_df is not None:
            axes[0, 2].scatter(final_df['final_x'], final_df['final_z'], 
                             alpha=0.6, s=20, c='green')
            axes[0, 2].set_title('Final Registered Coordinates')
            axes[0, 2].set_xlabel('X (m)')
            axes[0, 2].set_ylabel('Z (m)')
            axes[0, 2].grid(True, alpha=0.3)
            axes[0, 2].axis('equal')
            
            # 按方向着色
            if 'direction' in final_df.columns:
                for direction, color in [('normal', 'blue'), ('crossed', 'red')]:
                    mask = final_df['direction'] == direction
                    axes[1, 2].scatter(final_df.loc[mask, 'final_x'], 
                                     final_df.loc[mask, 'final_z'],
                                     alpha=0.6, s=20, c=color, label=direction)
                axes[1, 2].set_title('Final Coordinates by Direction')
                axes[1, 2].set_xlabel('X (m)')
                axes[1, 2].set_ylabel('Z (m)')
                axes[1, 2].legend()
                axes[1, 2].grid(True, alpha=0.3)
                axes[1, 2].axis('equal')
        
        plt.tight_layout()
        plot_file = os.path.join(self.img_dir, "enhanced_processing_results.png")
        plt.savefig(plot_file, dpi=300, bbox_inches='tight')
        plt.close()
        
        self.logger.info(f"Enhanced static plots saved to: {plot_file}")
    
    def generate_interactive_plots(self, df_normal, df_crossed, final_df):
        """生成交互式图表"""
        if not PLOTLY_AVAILABLE:
            self.logger.warning("Plotly not available, skipping interactive plots")
            return
        
        self.logger.info("Generating interactive plots...")
        
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Laser X Distance', 'Laser Z Distance', 
                          'Tracker Positions', 'Final Coordinates'),
            specs=[[{"secondary_y": False}, {"secondary_y": False}],
                   [{"secondary_y": False}, {"secondary_y": False}]]
        )
        
        for df, name, color in [(df_normal, 'Normal', 'blue'), (df_crossed, 'Crossed', 'red')]:
            if df is None:
                continue
            
            times = df['timestamp'].values - df['timestamp'].values.min()
            
            fig.add_trace(go.Scatter(x=times, y=df['laser_x']*1000,
                                   mode='lines', name=f'{name} X',
                                   line=dict(color=color, width=1)), row=1, col=1)
            
            fig.add_trace(go.Scatter(x=times, y=df['laser_z']*1000,
                                   mode='lines', name=f'{name} Z',
                                   line=dict(color=color, width=1)), row=1, col=2)
            
            fig.add_trace(go.Scatter(x=df['tracker_x'], y=df['tracker_z'],
                                   mode='markers', name=f'{name} Tracker',
                                   marker=dict(color=color, size=4)), row=2, col=1)
        
        if final_df is not None:
            fig.add_trace(go.Scatter(x=final_df['final_x'], y=final_df['final_z'],
                                   mode='markers', name='Final',
                                   marker=dict(color='green', size=4)), row=2, col=2)
        
        fig.update_layout(height=1000, title_text="Interactive Processing Results")
        
        html_file = os.path.join(self.img_dir, "interactive_results.html")
        fig.write_html(html_file)
        
        self.logger.info(f"Interactive plots saved to: {html_file}")

# ==================== 主流程 ====================
class UnifiedPipeline:
    """统一的处理流程"""
    def __init__(self, config):
        self.config = config
        self.output_base_dir = config['data_paths']['output_base_dir']
        
        # 创建带时间戳的输出目录
        self.output_timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        self.run_output_dir = os.path.join(self.output_base_dir, f"run_{self.output_timestamp}")
        
        self.img_dir = os.path.join(self.run_output_dir, 'img')
        self.result_dir = os.path.join(self.run_output_dir, 'results')
        self.merged_dir = os.path.join(self.run_output_dir, 'merged')
        
        for d in [self.img_dir, self.result_dir, self.merged_dir]:
            os.makedirs(d, exist_ok=True)
        
        # 设置日志
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(os.path.join(self.run_output_dir, 'processing.log')),
                logging.StreamHandler()
            ]
        )
        self.logger = logging.getLogger(__name__)
        
        # 可视化模块
        self.visualizer = EnhancedVisualization(config, self.img_dir)
    
    def generate_comprehensive_report(self, df_normal, df_crossed, registration_results):
        """生成综合分析报告"""
        report_file = os.path.join(self.run_output_dir, "comprehensive_analysis_report.txt")
        
        with open(report_file, 'w') as f:
            f.write("=" * 80 + "\n")
            f.write("UNIFIED NPZ PROCESSING ANALYSIS REPORT\n")
            f.write("=" * 80 + "\n\n")
            
            f.write(f"Processing Date: {datetime.datetime.now().isoformat()}\n")
            f.write(f"Session ID: {self.output_timestamp}\n")
            f.write(f"Output Directory: {self.run_output_dir}\n\n")
            
            # Normal方向统计
            if df_normal is not None and hasattr(df_normal, 'attrs'):
                f.write("NORMAL DIRECTION PROCESSING:\n")
                f.write("-" * 40 + "\n")
                stats = df_normal.attrs.get('processing_stats', {})
                for stage, stage_stats in stats.items():
                    f.write(f"\n{stage.upper()}:\n")
                    if isinstance(stage_stats, dict):
                        for key, value in stage_stats.items():
                            f.write(f"  {key}: {value}\n")
                    elif isinstance(stage_stats, list):
                        for i, item in enumerate(stage_stats):
                            f.write(f"  Item {i}: {item}\n")
                f.write("\n")
            
            # Crossed方向统计
            if df_crossed is not None and hasattr(df_crossed, 'attrs'):
                f.write("CROSSED DIRECTION PROCESSING:\n")
                f.write("-" * 40 + "\n")
                stats = df_crossed.attrs.get('processing_stats', {})
                for stage, stage_stats in stats.items():
                    f.write(f"\n{stage.upper()}:\n")
                    if isinstance(stage_stats, dict):
                        for key, value in stage_stats.items():
                            f.write(f"  {key}: {value}\n")
                    elif isinstance(stage_stats, list):
                        for i, item in enumerate(stage_stats):
                            f.write(f"  Item {i}: {item}\n")
                f.write("\n")
            
            # 配准结果
            if registration_results:
                f.write("REGISTRATION RESULTS:\n")
                f.write("-" * 40 + "\n")
                f.write(f"Training RMSE: {registration_results['train_rmse']['overall_rmse']*1000:.3f}mm\n")
                f.write(f"Test RMSE: {registration_results['test_rmse']['overall_rmse']*1000:.3f}mm\n")
                f.write("\n")
            
            # 配置
            f.write("CONFIGURATION USED:\n")
            f.write("-" * 40 + "\n")
            f.write(json.dumps(self.config, indent=2))
        
        self.logger.info(f"Comprehensive report saved to: {report_file}")
    
    def run(self):
        """执行完整流程"""
        self.logger.info("=" * 80)
        self.logger.info("UNIFIED NPZ PROCESSING PIPELINE")
        self.logger.info("=" * 80)
        
        # Phase 1: 处理Normal方向
        self.logger.info("\nPHASE 1: Processing NORMAL direction")
        normal_npz = self.config['data_paths']['normal_npz']
        
        df_normal = None
        if os.path.exists(normal_npz):
            normal_processor = NPZDataProcessor(self.config, 'normal')
            df_normal = normal_processor.process(normal_npz)
            
            if df_normal is not None:
                normal_output = os.path.join(self.merged_dir, 'preprocessed_normal.csv')
                df_normal.to_csv(normal_output, index=False)
                self.logger.info(f"Saved: {normal_output}")
        else:
            self.logger.warning(f"Normal NPZ not found: {normal_npz}")
        
        # Phase 2: 处理Crossed方向
        self.logger.info("\nPHASE 2: Processing CROSSED direction")
        crossed_npz = self.config['data_paths']['crossed_npz']
        
        df_crossed = None
        if os.path.exists(crossed_npz):
            crossed_processor = NPZDataProcessor(self.config, 'crossed')
            df_crossed = crossed_processor.process(crossed_npz)
            
            if df_crossed is not None:
                crossed_output = os.path.join(self.merged_dir, 'preprocessed_crossed.csv')
                df_crossed.to_csv(crossed_output, index=False)
                self.logger.info(f"Saved: {crossed_output}")
        else:
            self.logger.warning(f"Crossed NPZ not found: {crossed_npz}")
        
        # Phase 3: 合并数据
        self.logger.info("\nPHASE 3: Merging data")
        
        dfs_to_merge = []
        if df_normal is not None:
            dfs_to_merge.append(df_normal)
        if df_crossed is not None:
            dfs_to_merge.append(df_crossed)
        
        if not dfs_to_merge:
            self.logger.error("No data to merge")
            return
        
        df_merged = pd.concat(dfs_to_merge, ignore_index=True)
        df_merged = df_merged.sort_values('timestamp').reset_index(drop=True)
        
        merged_output = os.path.join(self.merged_dir, 'merged_preprocessed_data.csv')
        df_merged.to_csv(merged_output, index=False)
        self.logger.info(f"Merged {len(df_merged)} points")
        self.logger.info(f"Saved: {merged_output}")
        
        # Phase 4: 统一配准
        self.logger.info("\nPHASE 4: Unified registration")
        registration = UnifiedRegistration(self.config, self.img_dir, self.result_dir)
        results = registration.perform_registration(df_merged)
        
        if results is None:
            self.logger.error("Registration failed")
            return
        
        # Phase 5: 可视化
        if self.config["visualization"]["generate_plots"]:
            self.logger.info("\nPHASE 5: Generating visualizations")
            
            # 读取最终坐标
            final_coords_file = os.path.join(self.result_dir, 'final_coordinates.csv')
            final_df = pd.read_csv(final_coords_file) if os.path.exists(final_coords_file) else None
            
            if self.config["visualization"]["generate_static_plots"]:
                self.visualizer.generate_enhanced_static_plots(df_normal, df_crossed, final_df)
            
            if self.config["visualization"]["generate_interactive_plots"]:
                self.visualizer.generate_interactive_plots(df_normal, df_crossed, final_df)
        
        # Phase 6: 生成报告
        self.logger.info("\nPHASE 6: Generating comprehensive report")
        self.generate_comprehensive_report(df_normal, df_crossed, results)
        
        self.logger.info("\n" + "=" * 80)
        self.logger.info("PROCESSING COMPLETED")
        self.logger.info("=" * 80)
        self.logger.info(f"Results saved to: {self.run_output_dir}")

def main():
    """主程序入口"""
    config_file = "process_config.json"
    if len(sys.argv) > 1:
        config_file = sys.argv[1]
    
    print(f"Loading configuration from: {config_file}")
    config = load_config(config_file)
    
    pipeline = UnifiedPipeline(config)
    pipeline.run()

if __name__ == "__main__":
    main()