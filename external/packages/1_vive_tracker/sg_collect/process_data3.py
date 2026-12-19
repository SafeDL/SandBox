#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Unified Tracker data processing with NPZ input
Architecture:
1. Load NPZ data and apply original preprocessing pipeline
2. Separate preprocessing for each direction
3. Merge preprocessed data
4. Unified RANSAC + SVD + RBF registration
5. Unified visualization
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
import random
from matplotlib.patches import FancyArrowPatch
from mpl_toolkits.mplot3d import proj3d
import matplotlib.patches as patches
import json
import logging
from enum import Enum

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
            "normal_npz": "data/normal/raw_data_20251205_110211.npz",
            "crossed_npz": "data/crossed/raw_data_20251205_111619.npz",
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
                }
            },
            "crossed": {
                "distance_to_laser_mapping": {
                    "distance_2_maps_to": "laser_x",
                    "distance_3_maps_to": "laser_z"
                }
            }
        },
        "physical_correction": {
            "enable_physical_correction": True,
            "physical_offset": 0.05,
            "world_target_x": 4.10,
            "world_target_z": 0.0,
            "apply_angle_projection": False
        },
        "registration": {
            "ransac_min_samples": 32,
            "ransac_iterations": 2000,
            "ransac_inlier_threshold": 0.04,
            "train_test_ratio": 0.8
        },
        "visualization": {
            "generate_plots": True,
            "plot_3d_trajectories": True,
            "max_vectors_display": 200
        }
    }
    
    with open(config_path, 'w', encoding='utf-8') as f:
        json.dump(default_config, f, indent=2, ensure_ascii=False)
    
    print(f"Default configuration created at {config_path}")
    return default_config

# ==================== 原始数据处理器 (来自你的源代码) ====================
class MotionState(Enum):
    MOVING = "moving"
    STATIONARY = "stationary"

class NPZDataProcessor:
    """NPZ数据处理器 - 集成你原有的预处理流程"""
    def __init__(self, config, direction='normal'):
        self.config = config
        self.direction = direction
        self.logger = logging.getLogger(__name__)
        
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
                else:
                    filtered_indices.extend(range(i, window_end))
            elif state == MotionState.STATIONARY:
                if not is_stationary:
                    filtered_indices.extend(range(i, window_end))
                    state = MotionState.MOVING
        
        filtered_indices = sorted(set(filtered_indices))
        filtered_lidar_data = self.lidar_data[filtered_indices]
        
        reduction = (1 - len(filtered_lidar_data) / len(self.lidar_data)) * 100
        self.logger.info(f"Preprocessing: {len(self.lidar_data)} -> {len(filtered_lidar_data)} points ({reduction:.1f}% reduction)")
        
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
        tolerance = self.config["synchronization"]["interpolation_tolerance_ms"] / 1000.0
        
        for lidar_point in lidar_subset:
            t_lidar = lidar_point['timestamp']
            time_diffs = np.abs(tracker_times - t_lidar)
            closest_tracker_idx = np.argmin(time_diffs)
            
            if time_diffs[closest_tracker_idx] > tolerance:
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
            
            sync_point = {
                'timestamp': t_lidar,
                'distance_2': lidar_point['distance_2'],
                'distance_3': lidar_point['distance_3'],
                'tracker_x': interpolated_pose['x'],
                'tracker_y': interpolated_pose['y'],
                'tracker_z': interpolated_pose['z'],
                'roll': interpolated_pose['roll'],
                'pitch': interpolated_pose['pitch'],
                'yaw': interpolated_pose['yaw']
            }
            synchronized_data.append(sync_point)
        
        self.logger.info(f"Synchronized {len(synchronized_data)} points")
        return synchronized_data
    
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
        
        for angle_name, angle_data in angles.items():
            hist, bin_edges = np.histogram(angle_data, bins=bins)
            max_count_idx = np.argmax(hist)
            dominant_range = (bin_edges[max_count_idx], bin_edges[max_count_idx + 1])
            range_width = dominant_range[1] - dominant_range[0]
            
            if range_width <= thresholds[angle_name]:
                mask = (angle_data >= dominant_range[0]) & (angle_data <= dominant_range[1])
                combined_mask &= mask
                self.logger.info(f"{angle_name}: range {range_width:.2f}° <= {thresholds[angle_name]:.2f}°, applying filter")
        
        filtered_data = [synchronized_data[i] for i in range(len(synchronized_data)) if combined_mask[i]]
        self.logger.info(f"Pose filtering: {len(synchronized_data)} -> {len(filtered_data)} points")
        
        return filtered_data
    
    def segment_data(self, data):
        """步骤四：数据分段"""
        if len(data) < 2:
            return [data] if data else []
        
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
        
        self.logger.info(f"Created {len(segments)} segments")
        return segments
    
    def apply_sg_filtering(self, segments):
        """步骤五：应用SG滤波"""
        self.logger.info("Applying Savitzky-Golay filtering...")
        
        filtered_segments = []
        
        for seg_idx, segment in enumerate(segments):
            if len(segment) < 5:
                continue
            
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
            tracker_x = np.array([point['tracker_x'] for point in segment])
            tracker_z = np.array([point['tracker_z'] for point in segment])
            
            try:
                d2_filtered = savgol_filter(d2_raw, window_length, polyorder)
                d3_filtered = savgol_filter(d3_raw, window_length, polyorder)
                tracker_x_filtered = savgol_filter(tracker_x, window_length, polyorder)
                tracker_z_filtered = savgol_filter(tracker_z, window_length, polyorder)
                
                filtered_segment = []
                for i in range(len(segment)):
                    filtered_point = {
                        'timestamp': timestamps[i],
                        'distance_2': d2_filtered[i],
                        'distance_3': d3_filtered[i],
                        'tracker_x': tracker_x_filtered[i],
                        'tracker_z': tracker_z_filtered[i],
                        'segment_id': seg_idx
                    }
                    filtered_segment.append(filtered_point)
                
                filtered_segments.append(filtered_segment)
                
            except Exception as e:
                self.logger.error(f"Segment {seg_idx} filtering failed: {e}")
                continue
        
        self.logger.info(f"Filtered {len(filtered_segments)} segments")
        return filtered_segments
    
    def apply_physical_correction(self, filtered_segments):
        """步骤六：物理校正和坐标映射"""
        if not self.config["physical_correction"]["enable_physical_correction"]:
            return None
        
        self.logger.info("Applying physical correction and coordinate mapping...")
        
        # 展平数据
        filtered_data = []
        for segment in filtered_segments:
            filtered_data.extend(segment)
        
        if not filtered_data:
            return None
        
        df = pd.DataFrame(filtered_data)
        
        # 获取坐标映射配置
        mapping_config = self.config["coordinate_mapping"][self.direction]
        distance_mapping = mapping_config["distance_to_laser_mapping"]
        offset = self.config["physical_correction"]["physical_offset"]
        
        # 应用坐标映射
        if distance_mapping["distance_2_maps_to"] == "laser_z":
            df['laser_z'] = df['distance_2'] + offset
            df['laser_x'] = df['distance_3'] + offset
        else:
            df['laser_x'] = df['distance_2'] + offset
            df['laser_z'] = df['distance_3'] + offset
        
        # 添加方向标签
        df['direction'] = self.direction
        
        self.logger.info(f"Physical correction completed for {self.direction}")
        self.logger.info(f"Final dataset: {len(df)} points")
        
        return df
    
    def process(self, npz_path):
        """执行完整的预处理流程"""
        self.logger.info(f"{'='*80}")
        self.logger.info(f"Processing {self.direction.upper()} direction")
        self.logger.info(f"{'='*80}")
        
        # 1. 加载NPZ数据
        if not self.load_npz_data(npz_path):
            return None
        
        # 2. 预处理LiDAR数据
        preprocessed_lidar = self.preprocess_lidar_data()
        
        # 3. 同步
        synchronized_data = self.synchronize_data(preprocessed_lidar)
        if not synchronized_data:
            self.logger.error("Synchronization failed")
            return None
        
        # 4. 姿态过滤
        pose_filtered_data = self.filter_by_pose_stability(synchronized_data)
        if not pose_filtered_data:
            self.logger.error("Pose filtering resulted in no data")
            return None
        
        # 5. 分段
        segments = self.segment_data(pose_filtered_data)
        if not segments:
            self.logger.error("Segmentation failed")
            return None
        
        # 6. SG滤波
        filtered_segments = self.apply_sg_filtering(segments)
        if not filtered_segments:
            self.logger.error("SG filtering failed")
            return None
        
        # 7. 物理校正和坐标映射
        final_df = self.apply_physical_correction(filtered_segments)
        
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
        
        # Tracker点云(源)
        positions_A = np.column_stack([
            df['tracker_x'].values,
            np.zeros(len(df)),
            df['tracker_z'].values
        ])
        
        # Laser点云(目标)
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
                    
            except Exception as e:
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
            'test_rmse': test_final_rmse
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

# ==================== 主流程 ====================
class UnifiedPipeline:
    """统一的处理流程"""
    def __init__(self, config):
        self.config = config
        self.output_base_dir = config['data_paths']['output_base_dir']
        
        self.img_dir = os.path.join(self.output_base_dir, 'img')
        self.result_dir = os.path.join(self.output_base_dir, 'results')
        self.merged_dir = os.path.join(self.output_base_dir, 'merged')
        
        for d in [self.img_dir, self.result_dir, self.merged_dir]:
            os.makedirs(d, exist_ok=True)
        
        # 设置日志
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(os.path.join(self.output_base_dir, 'processing.log')),
                logging.StreamHandler()
            ]
        )
        self.logger = logging.getLogger(__name__)
    
    def run(self):
        """执行完整流程"""
        self.logger.info("=" * 80)
        self.logger.info("UNIFIED NPZ PROCESSING PIPELINE")
        self.logger.info("=" * 80)
        
        # Phase 1: 处理Normal方向
        self.logger.info("\nPHASE 1: Processing NORMAL direction")
        normal_npz = self.config['data_paths']['normal_npz']
        
        if not os.path.exists(normal_npz):
            self.logger.error(f"Normal NPZ not found: {normal_npz}")
            return
        
        normal_processor = NPZDataProcessor(self.config, 'normal')
        df_normal = normal_processor.process(normal_npz)
        
        if df_normal is None:
            self.logger.error("Normal processing failed")
            return
        
        # 保存
        normal_output = os.path.join(self.merged_dir, 'preprocessed_normal.csv')
        df_normal.to_csv(normal_output, index=False)
        self.logger.info(f"Saved: {normal_output}")
        
        # Phase 2: 处理Crossed方向
        self.logger.info("\nPHASE 2: Processing CROSSED direction")
        crossed_npz = self.config['data_paths']['crossed_npz']
        
        if not os.path.exists(crossed_npz):
            self.logger.error(f"Crossed NPZ not found: {crossed_npz}")
            return
        
        crossed_processor = NPZDataProcessor(self.config, 'crossed')
        df_crossed = crossed_processor.process(crossed_npz)
        
        if df_crossed is None:
            self.logger.error("Crossed processing failed")
            return
        
        # 保存
        crossed_output = os.path.join(self.merged_dir, 'preprocessed_crossed.csv')
        df_crossed.to_csv(crossed_output, index=False)
        self.logger.info(f"Saved: {crossed_output}")
        
        # Phase 3: 合并数据
        self.logger.info("\nPHASE 3: Merging data")
        df_merged = pd.concat([df_normal, df_crossed], ignore_index=True)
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
        
        self.logger.info("\n" + "=" * 80)
        self.logger.info("PROCESSING COMPLETED")
        self.logger.info("=" * 80)
        self.logger.info(f"Results saved to: {self.output_base_dir}")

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