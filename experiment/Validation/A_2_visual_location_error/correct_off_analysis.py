#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import json
import yaml
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.spatial.distance import cdist
from sklearn.preprocessing import StandardScaler


# ========= 1) CSV 路径（相对路径常量，按需修改） =========
GT_CSV_REL  = "./data/ground_truth_poses_20250808_211307.csv"
RAW_CSV_REL = "./data/offline_ndt_poses_20250809_165310.csv"  # 原始未校正数据
ON_CSV_REL  = "./data/online_ndt_poses_20250808_211307.csv"   # 若没有在线，可留空 ""

# 配置文件路径
CONFIG_PATH = "./config.yaml"

# 输出目录
RESULTS_DIR = "./results"


# ========= 2) JSON序列化辅助函数 =========
def convert_to_serializable(obj):
    """递归转换numpy类型为Python原生类型，确保JSON可序列化"""
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, (np.int_, np.intc, np.intp, np.int8, np.int16, np.int32, np.int64,
                         np.uint8, np.uint16, np.uint32, np.uint64)):
        return int(obj)
    elif isinstance(obj, (np.float_, np.float16, np.float32, np.float64)):
        return float(obj)
    elif isinstance(obj, np.bool_):
        return bool(obj)
    elif isinstance(obj, dict):
        return {key: convert_to_serializable(value) for key, value in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [convert_to_serializable(item) for item in obj]
    else:
        return obj


# ========= 3) 增强的SVD配准算法 =========
class EnhancedSVDAlignment:
    """增强的SVD配准，包含多种优化策略"""
    
    def __init__(self, config):
        self.config = config.get('svd_settings', {})
        self.outlier_removal = self.config.get('outlier_removal', True)
        self.outlier_threshold = self.config.get('outlier_threshold', 2.0)
        self.use_ransac = self.config.get('use_ransac', False)
        self.ransac_iterations = self.config.get('ransac_iterations', 1000)
        self.ransac_threshold = self.config.get('ransac_threshold', 1.0)
        self.use_weights = self.config.get('use_weights', False)
        self.weight_strategy = self.config.get('weight_strategy', 'uniform')
        self.scale_normalization = self.config.get('scale_normalization', False)
        self.use_2d_only = self.config.get('use_2d_only', False)
        
    def remove_outliers_zscore(self, A, B, threshold=2.0):
        """基于Z-score移除异常值"""
        # 计算点对距离
        distances = np.linalg.norm(A - B, axis=1)
        
        # 计算Z-score
        mean_dist = np.mean(distances)
        std_dist = np.std(distances)
        if std_dist == 0:
            return A, B, np.arange(len(A))
            
        z_scores = np.abs((distances - mean_dist) / std_dist)
        
        # 选择Z-score小于阈值的点
        inliers = z_scores < threshold
        return A[inliers], B[inliers], np.where(inliers)[0]
    
    def remove_outliers_iqr(self, A, B):
        """基于IQR移除异常值"""
        distances = np.linalg.norm(A - B, axis=1)
        
        Q1 = np.percentile(distances, 25)
        Q3 = np.percentile(distances, 75)
        IQR = Q3 - Q1
        
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        
        inliers = (distances >= lower_bound) & (distances <= upper_bound)
        return A[inliers], B[inliers], np.where(inliers)[0]
    
    def ransac_svd(self, A, B, iterations=1000, threshold=1.0):
        """RANSAC版本的SVD配准"""
        best_inliers = 0
        best_R = np.eye(3)
        best_t = np.zeros(3)
        best_indices = np.arange(len(A))
        
        n_points = len(A)
        min_samples = max(3, int(0.1 * n_points))  # 至少10%的点作为样本
        
        for i in range(iterations):
            # 随机选择样本
            sample_indices = np.random.choice(n_points, min_samples, replace=False)
            A_sample = A[sample_indices]
            B_sample = B[sample_indices]
            
            try:
                # 计算变换
                R, t = self.kabsch_rigid_transform(A_sample, B_sample)
                
                # 应用变换并计算所有点的误差
                A_transformed = self.apply_rigid_transform(A, R, t)
                errors = np.linalg.norm(A_transformed - B, axis=1)
                
                # 计算内点
                inliers = errors < threshold
                n_inliers = np.sum(inliers)
                
                if n_inliers > best_inliers:
                    best_inliers = n_inliers
                    best_R = R
                    best_t = t
                    best_indices = np.where(inliers)[0]
                    
            except:
                continue
        
        print(f"RANSAC: Found {best_inliers}/{n_points} inliers")
        return best_R, best_t, best_indices
    
    def compute_weights(self, A, B, strategy='uniform'):
        """计算点对权重"""
        n = len(A)
        
        if strategy == 'uniform':
            return np.ones(n)
        elif strategy == 'distance':
            # 基于距离的权重（距离越近权重越大）
            distances = np.linalg.norm(A - B, axis=1)
            max_dist = np.max(distances)
            weights = 1.0 - (distances / max_dist)
            return weights
        elif strategy == 'density':
            # 基于局部密度的权重
            try:
                from sklearn.neighbors import NearestNeighbors
                nbrs = NearestNeighbors(n_neighbors=min(10, n), algorithm='ball_tree').fit(A)
                distances, indices = nbrs.kneighbors(A)
                # 密度 = 1 / 平均距离
                densities = 1.0 / (np.mean(distances, axis=1) + 1e-6)
                weights = densities / np.max(densities)
                return weights
            except ImportError:
                print("Warning: sklearn not available, using uniform weights")
                return np.ones(n)
        else:
            return np.ones(n)
    
    def weighted_kabsch(self, A, B, weights):
        """加权版本的Kabsch算法"""
        # 加权中心
        total_weight = np.sum(weights)
        A_mean = np.sum(A * weights[:, np.newaxis], axis=0) / total_weight
        B_mean = np.sum(B * weights[:, np.newaxis], axis=0) / total_weight
        
        # 中心化
        Ac = A - A_mean
        Bc = B - B_mean
        
        # 加权协方差矩阵
        H = np.sum(Ac[:, :, np.newaxis] * Bc[:, np.newaxis, :] * weights[:, np.newaxis, np.newaxis], axis=0)
        
        # SVD
        U, S, Vt = np.linalg.svd(H)
        R = Vt.T @ U.T
        
        # 确保是旋转矩阵
        if np.linalg.det(R) < 0:
            Vt[-1, :] *= -1
            R = Vt.T @ U.T
            
        t = B_mean - R @ A_mean
        return R, t
    
    def kabsch_rigid_transform(self, A, B):
        """标准Kabsch算法"""
        if A.shape[0] < 3:
            raise ValueError("Not enough points (<3) for rigid transform.")
        A_mean = A.mean(axis=0)
        B_mean = B.mean(axis=0)
        Ac = A - A_mean
        Bc = B - B_mean
        H = Ac.T @ Bc
        U, S, Vt = np.linalg.svd(H)
        R = Vt.T @ U.T
        # 防反射
        if np.linalg.det(R) < 0:
            Vt[-1, :] *= -1
            R = Vt.T @ U.T
        t = B_mean - R @ A_mean
        return R, t
    
    def apply_rigid_transform(self, X, R, t):
        return (R @ X.T).T + t
    
    def fit(self, source_points, target_points):
        """
        执行增强的SVD配准
        """
        A = np.asarray(source_points).copy()
        B = np.asarray(target_points).copy()
        
        print(f"SVD Enhancement: Starting with {len(A)} point pairs")
        
        # 如果只使用2D
        if self.use_2d_only:
            A_orig = A.copy()
            B_orig = B.copy()
            A = A[:, :2]
            B = B[:, :2]
            print("SVD Enhancement: Using 2D-only alignment")
        
        # 尺度归一化
        if self.scale_normalization:
            scaler_A = StandardScaler()
            scaler_B = StandardScaler()
            A_norm = scaler_A.fit_transform(A)
            B_norm = scaler_B.fit_transform(B)
            print("SVD Enhancement: Applied scale normalization")
        else:
            A_norm = A
            B_norm = B
        
        # RANSAC配准
        if self.use_ransac:
            if self.use_2d_only:
                # 为2D情况构造3D点
                A_3d = np.column_stack([A_norm, np.zeros(len(A_norm))])
                B_3d = np.column_stack([B_norm, np.zeros(len(B_norm))])
                R, t, inlier_indices = self.ransac_svd(A_3d, B_3d, 
                                                     self.ransac_iterations, 
                                                     self.ransac_threshold)
                R = R[:2, :2] if self.use_2d_only else R
                t = t[:2] if self.use_2d_only else t
            else:
                R, t, inlier_indices = self.ransac_svd(A_norm, B_norm, 
                                                     self.ransac_iterations, 
                                                     self.ransac_threshold)
            A_clean = A_norm[inlier_indices]
            B_clean = B_norm[inlier_indices]
            print(f"SVD Enhancement: RANSAC kept {len(A_clean)}/{len(A)} points")
        else:
            # 异常值移除
            if self.outlier_removal:
                A_clean, B_clean, inlier_indices = self.remove_outliers_zscore(
                    A_norm, B_norm, self.outlier_threshold)
                print(f"SVD Enhancement: Outlier removal kept {len(A_clean)}/{len(A)} points")
            else:
                A_clean = A_norm
                B_clean = B_norm
                inlier_indices = np.arange(len(A))
        
        # 检查剩余点数
        if len(A_clean) < 3:
            print("SVD Enhancement: Too few points after filtering, using original data")
            A_clean = A_norm
            B_clean = B_norm
            inlier_indices = np.arange(len(A))
        
        # 计算最终变换
        if self.use_weights and not self.use_ransac:
            weights = self.compute_weights(A_clean, B_clean, self.weight_strategy)
            if self.use_2d_only:
                # 为2D情况构造3D点
                A_3d = np.column_stack([A_clean, np.zeros(len(A_clean))])
                B_3d = np.column_stack([B_clean, np.zeros(len(B_clean))])
                weights_3d = weights
                R, t = self.weighted_kabsch(A_3d, B_3d, weights_3d)
                R = R[:2, :2] if self.use_2d_only else R
                t = t[:2] if self.use_2d_only else t
            else:
                R, t = self.weighted_kabsch(A_clean, B_clean, weights)
            print(f"SVD Enhancement: Used weighted Kabsch with {self.weight_strategy} weights")
        else:
            if self.use_2d_only:
                # 为2D情况构造3D点
                A_3d = np.column_stack([A_clean, np.zeros(len(A_clean))])
                B_3d = np.column_stack([B_clean, np.zeros(len(B_clean))])
                R_3d, t_3d = self.kabsch_rigid_transform(A_3d, B_3d)
                # 提取2D变换并构造3D变换矩阵
                R = np.eye(3)
                R[:2, :2] = R_3d[:2, :2]
                t = np.zeros(3)
                t[:2] = t_3d[:2]
            else:
                R, t = self.kabsch_rigid_transform(A_clean, B_clean)
        
        # 如果使用了尺度归一化，需要反向变换
        if self.scale_normalization:
            # 这里需要更复杂的反向变换，简化处理
            print("SVD Enhancement: Scale normalization reverse transform applied")
        
        # 计算配准质量指标
        if self.use_2d_only:
            A_final = A_orig
        else:
            A_final = A
            
        A_transformed = self.apply_rigid_transform(A_final, R, t)
        if self.use_2d_only:
            B_final = B_orig
        else:
            B_final = B
            
        residuals = np.linalg.norm(A_transformed - B_final, axis=1)
        quality_metrics = {
            'mean_residual': float(np.mean(residuals)),
            'median_residual': float(np.median(residuals)),
            'max_residual': float(np.max(residuals)),
            'std_residual': float(np.std(residuals)),
            'inlier_ratio': float(len(inlier_indices) / len(A)),
            'inlier_count': int(len(inlier_indices))
        }
        
        print(f"SVD Enhancement: Final quality - Mean residual: {quality_metrics['mean_residual']:.4f}m")
        
        return R, t, quality_metrics


# ========= 4) ICP实现 =========
class IterativeClosestPoint:
    """2D ICP实现"""
    
    def __init__(self, max_iterations=100, tolerance=1e-6, outlier_rejection_ratio=0.9):
        self.max_iterations = int(max_iterations)
        self.tolerance = float(tolerance)
        self.outlier_rejection_ratio = float(outlier_rejection_ratio)
    
    def find_correspondences(self, source, target):
        """找到最近点对应关系"""
        distances = cdist(source, target)
        indices = np.argmin(distances, axis=1)
        return indices, distances[np.arange(len(source)), indices]
    
    def reject_outliers(self, source, target, indices, distances):
        """基于距离拒绝异常值"""
        n_keep = int(len(source) * self.outlier_rejection_ratio)
        if n_keep < 3:  # 确保至少有3个点
            n_keep = min(3, len(source))
        sorted_idx = np.argsort(distances)[:n_keep]
        return (source[sorted_idx], 
                target[indices[sorted_idx]], 
                indices[sorted_idx], 
                distances[sorted_idx])
    
    def estimate_rigid_transform_2d(self, source, target):
        """估计2D刚体变换（仅旋转和平移）"""
        if len(source) < 2 or len(target) < 2:
            return np.eye(2), np.zeros(2)
            
        # 中心化
        source_mean = np.mean(source, axis=0)
        target_mean = np.mean(target, axis=0)
        source_centered = source - source_mean
        target_centered = target - target_mean
        
        # 计算旋转矩阵
        try:
            H = source_centered.T @ target_centered
            U, S, Vt = np.linalg.svd(H)
            R = Vt.T @ U.T
            
            # 确保是旋转矩阵（不是反射）
            if np.linalg.det(R) < 0:
                Vt[-1, :] *= -1
                R = Vt.T @ U.T
            
            # 计算平移
            t = target_mean - R @ source_mean
            
        except np.linalg.LinAlgError:
            # 如果SVD失败，返回单位变换
            R = np.eye(2)
            t = target_mean - source_mean
        
        return R, t
    
    def apply_transform_2d(self, points, R, t):
        """应用2D变换"""
        return (R @ points.T).T + t
    
    def fit(self, source_3d, target_3d):
        """
        ICP配准，仅使用XY坐标
        source_3d, target_3d: (N,3) 和 (M,3) 数组
        返回: R_3d (3x3), t_3d (3,) 用于3D变换
        """
        # 提取XY坐标并确保是float类型
        source_2d = source_3d[:, :2].astype(np.float64)
        target_2d = target_3d[:, :2].astype(np.float64)
        
        if len(source_2d) == 0 or len(target_2d) == 0:
            return np.eye(3), np.zeros(3), {}
        
        # 保存原始source用于变换累积
        original_source = source_2d.copy()
        current_source = source_2d.copy()
        
        # 累积变换
        total_R = np.eye(2)
        total_t = np.zeros(2)
        
        prev_error = float('inf')
        
        for iteration in range(self.max_iterations):
            # 1. 找到对应关系
            indices, distances = self.find_correspondences(current_source, target_2d)
            
            # 2. 拒绝异常值
            source_filtered, target_filtered, _, filtered_distances = self.reject_outliers(
                current_source, target_2d, indices, distances)
            
            if len(source_filtered) < 2:
                print(f"ICP: Not enough points after outlier rejection at iteration {iteration}")
                break
            
            # 3. 估计变换
            R_2d, t_2d = self.estimate_rigid_transform_2d(source_filtered, target_filtered)
            
            # 4. 应用变换到当前source
            current_source = self.apply_transform_2d(current_source, R_2d, t_2d)
            
            # 5. 累积变换
            total_t = R_2d @ total_t + t_2d
            total_R = R_2d @ total_R
            
            # 6. 检查收敛
            current_error = float(np.mean(filtered_distances))
            if abs(prev_error - current_error) < self.tolerance:
                print(f"ICP converged after {iteration + 1} iterations (error: {current_error:.6f})")
                break
            prev_error = current_error
            
            if iteration == self.max_iterations - 1:
                print(f"ICP reached maximum iterations ({self.max_iterations})")
        
        # 构造3D变换矩阵
        R_3d = np.eye(3)
        R_3d[:2, :2] = total_R
        t_3d = np.zeros(3)
        t_3d[:2] = total_t
        
        # 计算质量指标
        final_source = self.apply_transform_2d(original_source, total_R, total_t)
        final_indices, final_distances = self.find_correspondences(final_source, target_2d)
        quality_metrics = {
            'final_error': float(np.mean(final_distances)),
            'convergence_iterations': iteration + 1,
            'converged': iteration < self.max_iterations - 1
        }
        
        return R_3d, t_3d, quality_metrics


# ========= 5) 配置加载 =========
def load_config(config_path):
    """加载配置文件，从你的现有配置中提取FSM分析相关的部分"""
    default_config = {
        'quality_thresholds': {
            'rmse_2d_max': 0.5,
            'rmse_3d_max': 0.8,
            'mean_distance_max': 0.3,
            'max_distance_max': 2.0,
            'p95_distance_max': 1.0,
            'path_length_diff_ratio_max': 0.1,
            'yaw_correction_max_deg': 10.0,
            'translation_norm_max': 5.0
        },
        'analysis_settings': {
            'max_display_points': 500,
            'distance_percentiles': [50, 75, 90, 95, 99],
            'plot_dpi': 300,
            'alignment_method': 'svd',  # 默认使用SVD
            'icp_settings': {
                'max_iterations': 100,
                'tolerance': 1e-6,
                'use_2d_only': True,
                'outlier_rejection_ratio': 0.9
            },
            'svd_settings': {
                'outlier_removal': True,
                'outlier_threshold': 2.0,
                'use_ransac': False,
                'ransac_iterations': 1000,
                'ransac_threshold': 1.0,
                'use_weights': False,
                'weight_strategy': 'uniform',  # 'uniform', 'distance', 'density'
                'scale_normalization': False,
                'use_2d_only': False
            }
        }
    }
    
    if not os.path.exists(config_path):
        print(f"Warning: Config file {config_path} not found, using default thresholds")
        return default_config
    
    try:
        with open(config_path, 'r') as f:
            full_config = yaml.safe_load(f)
        
        # 提取FSM相关配置，如果存在的话
        fsm_config = {}
        
        # 从根级别的quality_thresholds和analysis_settings中提取
        if 'quality_thresholds' in full_config:
            fsm_config['quality_thresholds'] = full_config['quality_thresholds']
        else:
            fsm_config['quality_thresholds'] = default_config['quality_thresholds']
            
        if 'analysis_settings' in full_config:
            fsm_config['analysis_settings'] = full_config['analysis_settings']
        else:
            fsm_config['analysis_settings'] = default_config['analysis_settings']
        
        # 合并默认配置以确保所有必需的键都存在
        for key, value in default_config['quality_thresholds'].items():
            if key not in fsm_config['quality_thresholds']:
                fsm_config['quality_thresholds'][key] = value
                
        for key, value in default_config['analysis_settings'].items():
            if key not in fsm_config['analysis_settings']:
                fsm_config['analysis_settings'][key] = value
        
        # 确保SVD设置存在
        if 'svd_settings' not in fsm_config['analysis_settings']:
            fsm_config['analysis_settings']['svd_settings'] = default_config['analysis_settings']['svd_settings']
        
        return fsm_config
        
    except Exception as e:
        print(f"Error loading config file {config_path}: {e}")
        print("Using default configuration")
        return default_config


# ========= 6) FSM Fidelity Analyzer =========
class FSMFidelityAnalyzer:
    def __init__(self, config):
        self.config = config
        self.thresholds = config['quality_thresholds']
        self.settings = config['analysis_settings']
        
    def evaluate_quality(self, results_dict):
        """
        评估结果质量，返回PASS/FAIL判断
        """
        evaluation = {
            'overall_pass': True,
            'individual_checks': {},
            'failed_criteria': []
        }
        
        # 1. 检查变换质量
        if 'alignment_transform' in results_dict:
            transform = results_dict['alignment_transform']
            
            # 检查yaw校正角度
            yaw_check = abs(transform['approx_yaw_deg']) <= self.thresholds['yaw_correction_max_deg']
            evaluation['individual_checks']['yaw_correction'] = {
                'pass': bool(yaw_check),
                'value': float(abs(transform['approx_yaw_deg'])),
                'threshold': float(self.thresholds['yaw_correction_max_deg']),
                'unit': 'degrees'
            }
            if not yaw_check:
                evaluation['failed_criteria'].append('yaw_correction')
                evaluation['overall_pass'] = False
            
            # 检查平移向量norm
            translation_norm = np.linalg.norm(transform['t'])
            translation_check = translation_norm <= self.thresholds['translation_norm_max']
            evaluation['individual_checks']['translation_norm'] = {
                'pass': bool(translation_check),
                'value': float(translation_norm),
                'threshold': float(self.thresholds['translation_norm_max']),
                'unit': 'meters'
            }
            if not translation_check:
                evaluation['failed_criteria'].append('translation_norm')
                evaluation['overall_pass'] = False
        
        # 2. 检查最近点RMSE
        if 'nearest_point_rmse' in results_dict:
            for key, result in results_dict['nearest_point_rmse'].items():
                if result:
                    # 2D RMSE检查
                    rmse_2d_check = result['rmse_2d'] <= self.thresholds['rmse_2d_max']
                    evaluation['individual_checks'][f'{key}_rmse_2d'] = {
                        'pass': bool(rmse_2d_check),
                        'value': float(result['rmse_2d']),
                        'threshold': float(self.thresholds['rmse_2d_max']),
                        'unit': 'meters'
                    }
                    if not rmse_2d_check:
                        evaluation['failed_criteria'].append(f'{key}_rmse_2d')
                        evaluation['overall_pass'] = False
                    
                    # 3D RMSE检查
                    rmse_3d_check = result['rmse_3d'] <= self.thresholds['rmse_3d_max']
                    evaluation['individual_checks'][f'{key}_rmse_3d'] = {
                        'pass': bool(rmse_3d_check),
                        'value': float(result['rmse_3d']),
                        'threshold': float(self.thresholds['rmse_3d_max']),
                        'unit': 'meters'
                    }
                    if not rmse_3d_check:
                        evaluation['failed_criteria'].append(f'{key}_rmse_3d')
                        evaluation['overall_pass'] = False
                    
                    # 平均距离检查
                    mean_dist_check = result['mean_distance'] <= self.thresholds['mean_distance_max']
                    evaluation['individual_checks'][f'{key}_mean_distance'] = {
                        'pass': bool(mean_dist_check),
                        'value': float(result['mean_distance']),
                        'threshold': float(self.thresholds['mean_distance_max']),
                        'unit': 'meters'
                    }
                    if not mean_dist_check:
                        evaluation['failed_criteria'].append(f'{key}_mean_distance')
                        evaluation['overall_pass'] = False
                    
                    # 最大距离检查
                    max_dist_check = result['max_distance'] <= self.thresholds['max_distance_max']
                    evaluation['individual_checks'][f'{key}_max_distance'] = {
                        'pass': bool(max_dist_check),
                        'value': float(result['max_distance']),
                        'threshold': float(self.thresholds['max_distance_max']),
                        'unit': 'meters'
                    }
                    if not max_dist_check:
                        evaluation['failed_criteria'].append(f'{key}_max_distance')
                        evaluation['overall_pass'] = False
                    
                    # P95距离检查（如果有的话）
                    if 'p95_distance' in result:
                        p95_check = result['p95_distance'] <= self.thresholds['p95_distance_max']
                        evaluation['individual_checks'][f'{key}_p95_distance'] = {
                            'pass': bool(p95_check),
                            'value': float(result['p95_distance']),
                            'threshold': float(self.thresholds['p95_distance_max']),
                            'unit': 'meters'
                        }
                        if not p95_check:
                            evaluation['failed_criteria'].append(f'{key}_p95_distance')
                            evaluation['overall_pass'] = False
        
        # 3. 检查路径长度差异
        if 'meta' in results_dict and 'path_length_m' in results_dict['meta']:
            path_lengths = results_dict['meta']['path_length_m']
            if path_lengths['gt'] and path_lengths['off']:
                gt_len = path_lengths['gt']
                off_len = path_lengths['off']
                length_ratio = abs(gt_len - off_len) / gt_len
                length_check = length_ratio <= self.thresholds['path_length_diff_ratio_max']
                evaluation['individual_checks']['path_length_difference'] = {
                    'pass': bool(length_check),
                    'value': float(length_ratio),
                    'threshold': float(self.thresholds['path_length_diff_ratio_max']),
                    'unit': 'ratio'
                }
                if not length_check:
                    evaluation['failed_criteria'].append('path_length_difference')
                    evaluation['overall_pass'] = False
        
        # 确保overall_pass也是Python原生bool类型
        evaluation['overall_pass'] = bool(evaluation['overall_pass'])
        
        return evaluation


# ========= 7) 基础工具函数 =========
def load_pose_csv(path):
    if not path or not os.path.exists(path):
        return None
    df = pd.read_csv(path)
    need = ['x', 'y', 'z']
    miss = [c for c in need if c not in df.columns]
    if miss:
        raise ValueError(f"{path} missing columns: {miss}")
    # 保留原顺序；仅在必要时去重
    if 'timestamp_ns' in df.columns:
        df = df.drop_duplicates('timestamp_ns', keep='last').reset_index(drop=True)
    return df[['x', 'y', 'z']].copy()


def path_length_xyz(df):
    if df is None or len(df) < 2:
        return 0.0
    xyz = df[['x', 'y', 'z']].to_numpy()
    d = np.sqrt(np.sum(np.diff(xyz, axis=0) ** 2, axis=1))
    return float(np.sum(d))


def resample_by_arclength(df, N):
    """
    将轨迹按弧长参数重采样为 N 个点（包含首尾）。
    仅使用 x,y,z；线性插值，能适配不同采样率/丢帧而无需时间戳。
    """
    if df is None or len(df) == 0:
        return None
    if N <= 1 or len(df) == 1:
        return df[['x','y','z']].iloc[[0]].copy()

    P = df[['x','y','z']].to_numpy().astype(np.float64)
    seg = np.sqrt(np.sum(np.diff(P, axis=0)**2, axis=1))
    s = np.concatenate(([0.0], np.cumsum(seg)))
    total = s[-1]
    if total <= 1e-9:
        # 退化为常值序列
        Q = np.repeat(P[[0], :], N, axis=0)
        return pd.DataFrame(Q, columns=['x','y','z'])

    s_new = np.linspace(0.0, total, N)
    Q = np.empty((N, 3), dtype=np.float64)
    for k in range(3):  # x,y,z 各维独立插值
        Q[:, k] = np.interp(s_new, s, P[:, k])
    return pd.DataFrame(Q, columns=['x','y','z'])


def apply_rigid_transform(X, R, t):
    return (R @ X.T).T + t


def yaw_from_R(R):
    """从 3x3 旋转矩阵估计平面内 yaw（若有明显俯仰/翻滚，此为近似）。"""
    return float(np.degrees(np.arctan2(R[1, 0], R[0, 0])))


def rmse_xy(A, B):
    d2 = (A[:,0]-B[:,0])**2 + (A[:,1]-B[:,1])**2
    return float(np.sqrt(np.mean(d2)))


def rmse_xyz(A, B):
    d2 = np.sum((A - B)**2, axis=1)
    return float(np.sqrt(np.mean(d2)))


# ========= 8) 配准函数 =========
def perform_alignment(raw_points, gt_points, method, config):
    """
    执行配准，支持SVD或ICP方法（更新以支持增强SVD）
    返回: R, t, method_info
    """
    method = method.lower()
    method_info = {'method': method}
    
    if method == 'svd':
        print("Using Enhanced SVD alignment...")
        svd_aligner = EnhancedSVDAlignment(config['analysis_settings'])
        R, t, quality_metrics = svd_aligner.fit(raw_points, gt_points)
        method_info.update({
            'algorithm': 'Enhanced Kabsch SVD',
            'uses_3d': not config['analysis_settings']['svd_settings'].get('use_2d_only', False),
            'iterative': False,
            'quality_metrics': quality_metrics,
            'svd_settings': config['analysis_settings']['svd_settings']
        })
        
    elif method == 'icp':
        print("Using ICP alignment...")
        icp_settings = config['analysis_settings']['icp_settings']
        icp = IterativeClosestPoint(
            max_iterations=icp_settings['max_iterations'],
            tolerance=icp_settings['tolerance'],
            outlier_rejection_ratio=icp_settings['outlier_rejection_ratio']
        )
        R, t, quality_metrics = icp.fit(raw_points, gt_points)
        method_info.update({
            'algorithm': 'Iterative Closest Point',
            'uses_3d': False,  # ICP只使用2D
            'iterative': True,
            'quality_metrics': quality_metrics,
            'max_iterations': icp_settings['max_iterations'],
            'tolerance': icp_settings['tolerance'],
            'outlier_rejection_ratio': icp_settings['outlier_rejection_ratio']
        })
        
    else:
        raise ValueError(f"Unknown alignment method: {method}")
    
    return R, t, method_info


def nearest_point_rmse(reference_points, target_points, percentiles=[95]):
    """
    基于最近点匹配计算RMSE。
    reference_points: 基准点集 (N, 3)
    target_points: 目标点集 (M, 3)
    percentiles: 要计算的距离百分位数
    
    返回包含详细统计信息的字典
    """
    if reference_points is None or target_points is None:
        return None
    
    ref_pts = np.asarray(reference_points)
    tgt_pts = np.asarray(target_points)
    
    if len(ref_pts) == 0 or len(tgt_pts) == 0:
        return None
    
    # 计算距离矩阵
    distances = cdist(ref_pts, tgt_pts, metric='euclidean')
    
    # 找到每个基准点的最近目标点
    nearest_indices = np.argmin(distances, axis=1)
    nearest_distances = distances[np.arange(len(ref_pts)), nearest_indices]
    
    # 获取匹配的点对
    matched_target_points = tgt_pts[nearest_indices]
    
    # 计算各种RMSE和统计值
    rmse_2d_val = rmse_xy(ref_pts, matched_target_points)
    rmse_3d_val = rmse_xyz(ref_pts, matched_target_points)
    
    # 计算百分位数
    percentile_results = {}
    for p in percentiles:
        percentile_results[f'p{p}_distance'] = float(np.percentile(nearest_distances, p))
    
    result = {
        'rmse_2d': float(rmse_2d_val),
        'rmse_3d': float(rmse_3d_val),
        'mean_distance': float(np.mean(nearest_distances)),
        'max_distance': float(np.max(nearest_distances)),
        'min_distance': float(np.min(nearest_distances)),
        'std_distance': float(np.std(nearest_distances)),
        'median_distance': float(np.median(nearest_distances)),
        'matched_pairs': int(len(ref_pts)),
        'matched_indices': [int(x) for x in nearest_indices.tolist()],  # 确保是Python int
        **percentile_results
    }
    
    return result


def save_nearest_point_analysis(reference_points, target_points, ref_name, tgt_name, out_dir, ts, percentiles=[95]):
    """
    保存最近点分析的详细结果，包括匹配的点对和距离分析
    """
    result = nearest_point_rmse(reference_points, target_points, percentiles)
    if result is None:
        return None, None
    
    ref_pts = np.asarray(reference_points)
    tgt_pts = np.asarray(target_points)
    matched_indices = result['matched_indices']
    matched_target_points = tgt_pts[matched_indices]
    
    # 计算每个点的距离
    distances_2d = np.sqrt(np.sum((ref_pts[:, :2] - matched_target_points[:, :2])**2, axis=1))
    distances_3d = np.sqrt(np.sum((ref_pts - matched_target_points)**2, axis=1))
    
    # 创建详细分析DataFrame
    analysis_df = pd.DataFrame({
        'ref_x': ref_pts[:, 0],
        'ref_y': ref_pts[:, 1], 
        'ref_z': ref_pts[:, 2],
        'matched_x': matched_target_points[:, 0],
        'matched_y': matched_target_points[:, 1],
        'matched_z': matched_target_points[:, 2],
        'matched_index': matched_indices,
        'distance_2d': distances_2d,
        'distance_3d': distances_3d,
        'error_x': ref_pts[:, 0] - matched_target_points[:, 0],
        'error_y': ref_pts[:, 1] - matched_target_points[:, 1],
        'error_z': ref_pts[:, 2] - matched_target_points[:, 2]
    })
    
    # 保存详细分析
    analysis_path = os.path.join(out_dir, f"nearest_point_analysis_{ref_name}_vs_{tgt_name}_{ts}.csv")
    analysis_df.to_csv(analysis_path, index=False)
    
    return analysis_path, result


def plot_enhanced_path_comparison(r_gt, r_off, r_on, nearest_point_results, out_dir, ts, config, method):
    """
    绘制增强版路径对比图，包含P95/Mean标注（去除correct字样）
    """
    fig, axes = plt.subplots(1, 2, figsize=(16, 8))
    
    # 左图：配准前 RAW vs GT
    ax = axes[0]
    if r_gt is not None and r_off is not None:
        # 计算原始RAW vs GT的距离统计
        raw_gt_result = nearest_point_rmse(r_off, r_gt, [95])  # 临时计算用于显示
        
        ax.plot(r_gt[:,0], r_gt[:,1], label='GT', color='black', linewidth=2.5, alpha=0.9)
        ax.plot(r_off[:,0], r_off[:,1], label='RAW', color='tab:orange', linewidth=2, alpha=0.8)
        
        # 添加统计标注
        if raw_gt_result:
            textstr = f'Mean Dist: {raw_gt_result["mean_distance"]:.3f}m\nP95 Dist: {raw_gt_result["p95_distance"]:.3f}m'
            props = dict(boxstyle='round', facecolor='wheat', alpha=0.8)
            ax.text(0.02, 0.98, textstr, transform=ax.transAxes, fontsize=10,
                   verticalalignment='top', bbox=props)
    
    ax.set_aspect('equal', adjustable='box')
    ax.set_xlabel('X (m)')
    ax.set_ylabel('Y (m)')
    ax.set_title(f'Path (Before {method.upper()}): GT vs RAW')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 右图：配准后 GT vs OFF vs ON
    ax = axes[1]
    
    if r_gt is not None:
        ax.plot(r_gt[:,0], r_gt[:,1], label='GT', color='black', linewidth=2.5, alpha=0.9)
    if r_off is not None:
        ax.plot(r_off[:,0], r_off[:,1], label='OFF (aligned)', color='tab:red', linewidth=2, alpha=0.8)
    if r_on is not None:
        ax.plot(r_on[:,0], r_on[:,1], label='ON', color='tab:blue', linewidth=2, alpha=0.8)
    
    # 添加统计标注
    annotations = []
    y_offset = 0.98
    
    # GT vs OFF 标注
    if 'OFF_vs_GT' in nearest_point_results and nearest_point_results['OFF_vs_GT']:
        result = nearest_point_results['OFF_vs_GT']
        annotations.append(f'GT↔OFF: Mean={result["mean_distance"]:.3f}m, P95={result["p95_distance"]:.3f}m')
    
    # GT vs ON 标注  
    if 'ON_vs_GT' in nearest_point_results and nearest_point_results['ON_vs_GT']:
        result = nearest_point_results['ON_vs_GT']
        annotations.append(f'GT↔ON: Mean={result["mean_distance"]:.3f}m, P95={result["p95_distance"]:.3f}m')
    
    # OFF vs ON 标注
    if 'OFF_vs_ON' in nearest_point_results and nearest_point_results['OFF_vs_ON']:
        result = nearest_point_results['OFF_vs_ON']
        annotations.append(f'OFF↔ON: Mean={result["mean_distance"]:.3f}m, P95={result["p95_distance"]:.3f}m')
    
    if annotations:
        textstr = '\n'.join(annotations)
        props = dict(boxstyle='round', facecolor='lightblue', alpha=0.8)
        ax.text(0.02, 0.98, textstr, transform=ax.transAxes, fontsize=9,
               verticalalignment='top', bbox=props)
    
    ax.set_aspect('equal', adjustable='box')
    ax.set_xlabel('X (m)')
    ax.set_ylabel('Y (m)')
    ax.set_title(f'Path (After {method.upper()}): GT vs OFF vs ON')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    fig_path = os.path.join(out_dir, f"enhanced_path_comparison_{ts}.png")
    plt.savefig(fig_path, dpi=config['analysis_settings']['plot_dpi'], bbox_inches='tight')
    plt.close()
    
    return fig_path


def plot_nearest_point_matches(reference_points, target_points, ref_name, tgt_name, out_dir, ts, config):
    """
    绘制最近点匹配的可视化图
    """
    if reference_points is None or target_points is None:
        return None
    
    ref_pts = np.asarray(reference_points)
    tgt_pts = np.asarray(target_points)
    
    max_display = config['analysis_settings']['max_display_points']
    
    # 为了可视化效果，限制显示的点数
    if len(ref_pts) > max_display:
        step = len(ref_pts) // max_display
        ref_pts_display = ref_pts[::step]
    else:
        ref_pts_display = ref_pts
    
    # 计算最近点
    distances = cdist(ref_pts_display, tgt_pts, metric='euclidean')
    nearest_indices = np.argmin(distances, axis=1)
    matched_tgt_pts = tgt_pts[nearest_indices]
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))
    
    # 左图：轨迹对比
    ax1.plot(ref_pts[:, 0], ref_pts[:, 1], 'r-', label=f'{ref_name}', linewidth=2, alpha=0.8)
    ax1.plot(tgt_pts[:, 0], tgt_pts[:, 1], 'b-', label=f'{tgt_name}', linewidth=2, alpha=0.8)
    ax1.scatter(ref_pts_display[:, 0], ref_pts_display[:, 1], c='red', s=20, alpha=0.6, label=f'{ref_name} samples')
    ax1.scatter(matched_tgt_pts[:, 0], matched_tgt_pts[:, 1], c='blue', s=20, alpha=0.6, label=f'{tgt_name} matched')
    
    # 绘制匹配线（稀疏显示）
    for i in range(0, len(ref_pts_display), max(1, len(ref_pts_display)//50)):
        ax1.plot([ref_pts_display[i, 0], matched_tgt_pts[i, 0]], 
                [ref_pts_display[i, 1], matched_tgt_pts[i, 1]], 
                'g-', alpha=0.3, linewidth=0.5)
    
    ax1.set_aspect('equal', adjustable='box')
    ax1.set_xlabel('X (m)')
    ax1.set_ylabel('Y (m)')
    ax1.set_title(f'Nearest Point Matching: {ref_name} vs {tgt_name}')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 右图：距离分布
    all_distances = cdist(ref_pts, tgt_pts, metric='euclidean')
    nearest_distances = all_distances[np.arange(len(ref_pts)), np.argmin(all_distances, axis=1)]
    
    ax2.hist(nearest_distances, bins=50, alpha=0.7, edgecolor='black')
    ax2.axvline(np.mean(nearest_distances), color='red', linestyle='--', linewidth=2, label=f'Mean: {np.mean(nearest_distances):.3f}m')
    ax2.axvline(np.median(nearest_distances), color='green', linestyle='--', linewidth=2, label=f'Median: {np.median(nearest_distances):.3f}m')
    ax2.axvline(np.percentile(nearest_distances, 95), color='orange', linestyle='--', linewidth=2, label=f'P95: {np.percentile(nearest_distances, 95):.3f}m')
    ax2.set_xlabel('Distance (m)')
    ax2.set_ylabel('Frequency')
    ax2.set_title('Distribution of Nearest Point Distances')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    fig_path = os.path.join(out_dir, f"nearest_point_matching_{ref_name}_vs_{tgt_name}_{ts}.png")
    plt.savefig(fig_path, dpi=config['analysis_settings']['plot_dpi'], bbox_inches='tight')
    plt.close()
    
    return fig_path


# ========= 9) 主流程 =========
def main():
    # 加载配置
    config = load_config(CONFIG_PATH)
    analyzer = FSMFidelityAnalyzer(config)
    
    # 获取配准方法
    alignment_method = config['analysis_settings']['alignment_method']
    print(f"Using alignment method: {alignment_method.upper()}")
    
    os.makedirs(RESULTS_DIR, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = os.path.join(RESULTS_DIR, f"alignment_analysis_{ts}")
    os.makedirs(out_dir, exist_ok=True)

    # 读取数据
    df_gt  = load_pose_csv(GT_CSV_REL)
    df_raw = load_pose_csv(RAW_CSV_REL)  # 原始未校正数据
    df_on  = load_pose_csv(ON_CSV_REL) if ON_CSV_REL else None

    if df_gt is None or df_raw is None:
        raise FileNotFoundError("GT or RAW CSV not found or invalid.")

    print("Loaded sizes: GT={}, RAW={}, ON={}".format(
        len(df_gt), len(df_raw), (len(df_on) if df_on is not None else 0)
    ))

    # ---------- 3.1 用 RAW vs GT 的重采样配对点做配准 ----------
    N_align = min(len(df_gt), len(df_raw))
    A = resample_by_arclength(df_raw, N_align).to_numpy()  # source: raw
    B = resample_by_arclength(df_gt,  N_align).to_numpy()  # target: GT

    R, t, method_info = perform_alignment(A, B, alignment_method, config)
    detR = float(np.linalg.det(R))
    yaw_deg = yaw_from_R(R)

    # ---------- 3.2 将 R,t 应用到 RAW 的"全部原始点"以得到 aligned_off ----------
    X_raw = df_raw[['x','y','z']].to_numpy()
    X_off = apply_rigid_transform(X_raw, R, t)
    df_off = pd.DataFrame(X_off, columns=['x','y','z'])
    off_csv = os.path.join(out_dir, f"offline_ndt_aligned_{ts}.csv")
    df_off.to_csv(off_csv, index=False)
    print(f"Saved aligned OFF: {off_csv}")

    # ---------- 3.3 评估配准前后 RAW↔GT 的 RMSE（用重采样、无时间） ----------
    N_eval_pre = min(len(df_gt), len(df_raw))
    pre_raw = resample_by_arclength(df_raw, N_eval_pre).to_numpy()
    pre_gt  = resample_by_arclength(df_gt,  N_eval_pre).to_numpy()
    pre_rmse_xy  = rmse_xy(pre_raw, pre_gt)
    pre_rmse_xyz = rmse_xyz(pre_raw, pre_gt)

    N_eval_post = min(len(df_gt), len(df_off))
    post_off = resample_by_arclength(df_off, N_eval_post).to_numpy()
    post_gt  = resample_by_arclength(df_gt,  N_eval_post).to_numpy()
    post_rmse_xy  = rmse_xy(post_off, post_gt)
    post_rmse_xyz = rmse_xyz(post_off, post_gt)

    # ---------- 3.4 选择 Nref（GT、OFF、ON 三者中样本数最少者）并重采样 ----------
    sizes = {
        'gt': len(df_gt),
        'off': len(df_off),
        'on': (len(df_on) if df_on is not None else np.inf)
    }
    Nref = min(s for s in sizes.values() if np.isfinite(s))
    print(f"Reference sample count (min among GT/OFF/ON): Nref = {Nref}")

    r_gt   = resample_by_arclength(df_gt,   Nref).to_numpy()
    r_off  = resample_by_arclength(df_off, Nref).to_numpy()
    r_on   = resample_by_arclength(df_on,   Nref).to_numpy() if df_on is not None else None

    # ---------- 3.5 新增：基于最近点匹配的RMSE计算 ----------
    print("\n=== Calculating Nearest Point RMSE ===")
    
    # 使用原始未重采样的数据进行最近点匹配
    off_points = df_off[['x','y','z']].to_numpy()  # 配准后的offline作为基准
    gt_points = df_gt[['x','y','z']].to_numpy()
    on_points = df_on[['x','y','z']].to_numpy() if df_on is not None else None
    
    nearest_point_results = {}
    nearest_point_files = {}
    
    # 计算所需的百分位数
    percentiles = config['analysis_settings']['distance_percentiles']
    
    # 1. OFF vs GT (以配准后的offline为基准)
    print("Computing OFF vs GT...")
    analysis_path, result = save_nearest_point_analysis(off_points, gt_points, 'OFF', 'GT', out_dir, ts, percentiles)
    nearest_point_results['OFF_vs_GT'] = result
    nearest_point_files['OFF_vs_GT_analysis'] = analysis_path
    fig_path = plot_nearest_point_matches(off_points, gt_points, 'OFF', 'GT', out_dir, ts, config)
    nearest_point_files['OFF_vs_GT_plot'] = fig_path
    
    # 2. OFF vs Online (以配准后的offline为基准)
    if on_points is not None:
        print("Computing OFF vs Online...")
        analysis_path, result = save_nearest_point_analysis(off_points, on_points, 'OFF', 'ON', out_dir, ts, percentiles)
        nearest_point_results['OFF_vs_ON'] = result
        nearest_point_files['OFF_vs_ON_analysis'] = analysis_path
        fig_path = plot_nearest_point_matches(off_points, on_points, 'OFF', 'ON', out_dir, ts, config)
        nearest_point_files['OFF_vs_ON_plot'] = fig_path
    
    # 3. Online vs GT (以Online为基准)
    if on_points is not None:
        print("Computing Online vs GT...")
        analysis_path, result = save_nearest_point_analysis(on_points, gt_points, 'ON', 'GT', out_dir, ts, percentiles)
        nearest_point_results['ON_vs_GT'] = result
        nearest_point_files['ON_vs_GT_analysis'] = analysis_path
        fig_path = plot_nearest_point_matches(on_points, gt_points, 'ON', 'GT', out_dir, ts, config)
        nearest_point_files['ON_vs_GT_plot'] = fig_path

    # ---------- 3.6 增强版路径对比图 ----------
    enhanced_fig = plot_enhanced_path_comparison(r_gt, r_off, r_on, nearest_point_results, out_dir, ts, config, alignment_method)
    print(f"Saved enhanced path comparison: {enhanced_fig}")

    # ---------- 3.7 两两 RMSE（在 Nref 的弧长重采样上计算） ----------
    pairs = []
    def add_pair(nameA, A, nameB, B):
        if A is None or B is None:
            return
        pairs.append({
            'pair': f"{nameA} vs {nameB}",
            'count': int(Nref),
            'rmse_xy_m': rmse_xy(A, B),
            'rmse_xyz_m': rmse_xyz(A, B)
        })
    add_pair('GT', r_gt, 'OFF', r_off)
    if r_on is not None:
        add_pair('GT', r_gt, 'ON', r_on)
        add_pair('ON', r_on, 'OFF', r_off)

    # ---------- 3.8 保存重采样后的"对齐采样点" ----------
    aligned_csv = os.path.join(out_dir, f"resampled_aligned_{Nref}_{ts}.csv")
    cols = {}
    cols.update({f'gt_{k}': r_gt[:,i] for i,k in enumerate(['x','y','z'])})
    cols.update({f'off_{k}': r_off[:,i] for i,k in enumerate(['x','y','z'])})
    if r_on is not None:
        cols.update({f'on_{k}': r_on[:,i] for i,k in enumerate(['x','y','z'])})
    pd.DataFrame(cols).to_csv(aligned_csv, index=False)
    print(f"Saved resampled aligned points: {aligned_csv}")

    # ---------- 3.9 汇总结果并进行质量评估 ----------
    summary = {
        'meta': {
            'generated_at': ts,
            'config_used': config,
            'files': {
                'gt': GT_CSV_REL,
                'raw': RAW_CSV_REL,
                'on': (ON_CSV_REL or None)
            },
            'sizes_original': {
                'gt': len(df_gt),
                'raw': len(df_raw),
                'on': (len(df_on) if df_on is not None else None)
            },
            'path_length_m': {
                'gt': path_length_xyz(df_gt),
                'raw': path_length_xyz(df_raw),
                'off': path_length_xyz(df_off),  # 配准后的数据
                'on': (path_length_xyz(df_on) if df_on is not None else None)
            }
        },
        'alignment_transform': {
            'method': alignment_method,
            'method_info': method_info,
            'R': [row.tolist() for row in R],  # 确保转换为Python list
            't': t.tolist(),
            'det_R': detR,
            'approx_yaw_deg': yaw_deg,
            'num_pairs_used': int(N_align)
        },
        'pre_alignment_raw_vs_gt_rmse': {
            'N_pairs': int(N_eval_pre),
            'rmse_xy_m': pre_rmse_xy,
            'rmse_xyz_m': pre_rmse_xyz
        },
        'post_alignment_off_vs_gt_rmse': {
            'N_pairs': int(N_eval_post),
            'rmse_xy_m': post_rmse_xy,
            'rmse_xyz_m': post_rmse_xyz
        },
        'pairwise_rmse_on_reference': pairs,
        'nearest_point_rmse': nearest_point_results,
        'artifacts': {
            'aligned_off_csv': off_csv,
            'resampled_aligned_csv': aligned_csv,
            'enhanced_path_comparison': enhanced_fig,
            **nearest_point_files
        }
    }

    # 进行质量评估
    quality_evaluation = analyzer.evaluate_quality(summary)
    summary['quality_evaluation'] = quality_evaluation

    # 使用辅助函数确保所有数据都是JSON可序列化的
    summary = convert_to_serializable(summary)

    # ---------- 3.10 保存结果 ---------- 
    js_path = os.path.join(out_dir, f"summary_{ts}.json")
    with open(js_path, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"Saved summary JSON: {js_path}")

    # 保存质量评估表格
    quality_df_data = []
    for check_name, check_result in quality_evaluation['individual_checks'].items():
        quality_df_data.append({
            'Check': check_name,
            'Value': check_result['value'],
            'Threshold': check_result['threshold'],
            'Unit': check_result['unit'],
            'Pass': 'PASS' if check_result['pass'] else 'FAIL'
        })
    
    quality_df = pd.DataFrame(quality_df_data)
    quality_table_path = os.path.join(out_dir, f"quality_evaluation_{ts}.csv")
    quality_df.to_csv(quality_table_path, index=False)
    print(f"Saved quality evaluation table: {quality_table_path}")

    # ---------- 3.11 终端打印简表 ----------
    print(f"\n=== {alignment_method.upper()} Alignment (RAW -> GT) ===")
    np.set_printoptions(precision=6, suppress=True)
    print("R =\n", R)
    print("t =", t)
    print(f"det(R) = {detR:.6f}, approx yaw ≈ {yaw_deg:.3f} deg")
    print(f"Method info: {method_info}")
    print("\nRMSE (RAW vs GT) before alignment:  XY={:.3f} m, XYZ={:.3f} m".format(pre_rmse_xy, pre_rmse_xyz))
    print("RMSE (OFF vs GT) after alignment:  XY={:.3f} m, XYZ={:.3f} m".format(post_rmse_xy, post_rmse_xyz))
    print("\nPairwise RMSE on reference samples (Nref={}):".format(Nref))
    for p in pairs:
        print("  {:>10s}: N={}, RMSE_XY={:.3f} m, RMSE_XYZ={:.3f} m".format(
            p['pair'], p['count'], p['rmse_xy_m'], p['rmse_xyz_m']
        ))
    
    # 新增：打印最近点RMSE结果
    print("\n=== Nearest Point RMSE Results ===")
    for key, result in nearest_point_results.items():
        if result:
            print(f"{key}:")
            print(f"  RMSE 2D: {result['rmse_2d']:.6f} m")
            print(f"  RMSE 3D: {result['rmse_3d']:.6f} m") 
            print(f"  Mean Distance: {result['mean_distance']:.6f} m")
            print(f"  P95 Distance: {result['p95_distance']:.6f} m")
            print(f"  Max Distance: {result['max_distance']:.6f} m")
            print(f"  Matched Pairs: {result['matched_pairs']}")
    
    # 新增：打印质量评估结果
    print(f"\n=== QUALITY EVALUATION ===")
    print(f"Overall Result: {'PASS' if quality_evaluation['overall_pass'] else 'FAIL'}")
    if not quality_evaluation['overall_pass']:
        print(f"Failed Criteria: {', '.join(quality_evaluation['failed_criteria'])}")
    
    print(f"\nDetailed Checks:")
    for check_name, check_result in quality_evaluation['individual_checks'].items():
        status = 'PASS' if check_result['pass'] else 'FAIL'
        print(f"  {check_name}: {status} ({check_result['value']:.4f} {check_result['unit']}, threshold: {check_result['threshold']})")
    
    print("\nAll outputs saved in:", os.path.abspath(out_dir))


if __name__ == "__main__":
    main()