#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Tracker data processing script with RANSAC + SVD + Non-rigid Deformation Learning (Y-axis constrained)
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
import random

# Create timestamp for output directory
current_time = datetime.datetime.now()
timestamp = current_time.strftime("%Y-%m-%d_%H-%M-%S")

# 1:28缩放后的RMSE目标
SCALE_FACTOR = 28
REAL_WORLD_LATERAL_TARGET = 0.10  # 真实世界本地道路横向精度要求 (10cm)
REAL_WORLD_LONGITUDINAL_TARGET = 0.10  # 真实世界本地道路纵向精度要求 (10cm)

# 缩放后的目标
SCALED_LATERAL_TARGET = REAL_WORLD_LATERAL_TARGET / SCALE_FACTOR  # 3.125mm
SCALED_LONGITUDINAL_TARGET = REAL_WORLD_LONGITUDINAL_TARGET / SCALE_FACTOR  # 3.125mm
SCALED_COMBINED_TARGET = np.sqrt(SCALED_LATERAL_TARGET**2 + SCALED_LONGITUDINAL_TARGET**2)  # ~4.42mm

# 使用更严格的目标
TARGET_RMSE = 0.004  # 4mm

# RANSAC 参数
RANSAC_MIN_SAMPLES = 32  # 最少点数
RANSAC_ITERATIONS = 2000  # 迭代次数
RANSAC_INLIER_THRESHOLD = 0.055  # 内点阈值 30mm (0.030m)

# Create output directory
script_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(script_dir)
result_dir = os.path.join(parent_dir, "results")
##########################################################
#corrected_tracker_data_0703_162626
#crossed_corrected_tracker_data_0707_125849
#combined_corrected_tracker_data_2
#########################################################
LASER_TRACKER_CSV = os.path.join(parent_dir, "data/final_coordinates_0730.csv")
csv_filename = os.path.basename(LASER_TRACKER_CSV)
output_dir = os.path.join(result_dir, f"RANSAC_SVD_Deformation_{timestamp}_1to28_scale_RMSE_{TARGET_RMSE*1000:.1f}mm_{csv_filename}")
os.makedirs(output_dir, exist_ok=True)

# Create subdirectories
log_dir = os.path.join(output_dir, "log")
data_dir = os.path.join(output_dir, "data")
result_dir = os.path.join(output_dir, "results")
img_dir = os.path.join(output_dir, "img")

for directory in [log_dir, data_dir, result_dir, img_dir]:
    os.makedirs(directory, exist_ok=True)

# Setup logging
import logging
log_file = os.path.join(log_dir, "tracker_process.log")
logging.basicConfig(
    filename=log_file,
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

console = logging.StreamHandler()
console.setLevel(logging.INFO)
formatter = logging.Formatter('%(levelname)s - %(message)s')
console.setFormatter(formatter)
logger.addHandler(console)

# File paths

TRACKER_X="tracker_x"
TRACKER_Y="tracker_z"
LASER_X="laser_x"
LASER_Y="laser_z"

class RANSACFilter:
    """
    RANSAC-based data filtering for point cloud registration (without distance filtering)
    """
    def __init__(self, min_samples=12, max_iterations=100, inlier_threshold=0.030):
        self.min_samples = min_samples
        self.max_iterations = max_iterations
        self.inlier_threshold = inlier_threshold
        self.best_inliers = None
        self.best_transformation = None
        self.iteration_stats = []
        
    def compute_2d_svd_transformation(self, points_A, points_B):
        """计算2D SVD变换（只考虑XZ平面）"""
        points_A = np.array(points_A)
        points_B = np.array(points_B)
        
        # 只使用XZ坐标
        points_A_xz = points_A[:, [0, 2]]
        points_B_xz = points_B[:, [0, 2]]
        
        # 计算质心
        centroid_A = np.mean(points_A_xz, axis=0)
        centroid_B = np.mean(points_B_xz, axis=0)
        
        # 去中心化
        A_centered = points_A_xz - centroid_A
        B_centered = points_B_xz - centroid_B
        
        # SVD计算旋转矩阵
        H = np.dot(A_centered.T, B_centered)
        U, S, Vt = np.linalg.svd(H)
        R = np.dot(Vt.T, U.T)
        
        # 确保旋转矩阵的行列式为正
        if np.linalg.det(R) < 0:
            Vt[-1, :] *= -1
            R = np.dot(Vt.T, U.T)
        
        # 计算平移向量
        t = centroid_B - np.dot(R, centroid_A)
        
        return R, t
    
    def apply_2d_transformation(self, points, R, t):
        """应用2D变换到点集"""
        points = np.array(points)
        points_xz = points[:, [0, 2]]
        
        # 应用变换
        transformed_xz = np.dot(points_xz, R.T) + t
        
        # 重构3D点（保持Y=0）
        transformed = np.zeros_like(points)
        transformed[:, [0, 2]] = transformed_xz
        transformed[:, 1] = 0  # Y轴约束
        
        return transformed
    
    def count_inliers(self, positions_A, positions_B, R, t):
        """计算内点数量"""
        # 应用变换
        transformed_A = self.apply_2d_transformation(positions_A, R, t)
        
        # 计算变换后的距离（只考虑XZ平面）
        distances = np.sqrt((transformed_A[:, 0] - positions_B[:, 0])**2 + 
                           (transformed_A[:, 2] - positions_B[:, 2])**2)
        
        # 统计内点
        inliers = distances < self.inlier_threshold
        
        return inliers, distances
    
    def ransac_filter(self, positions_A, positions_B):
        """执行RANSAC滤波（不进行距离预过滤）"""
        logger.info("=== Starting RANSAC Data Filtering ===")
        
        positions_A = np.array(positions_A)
        positions_B = np.array(positions_B)
        
        if len(positions_A) < self.min_samples:
            logger.error(f"Only {len(positions_A)} points available, less than minimum required {self.min_samples}")
            return None, None, None, None
        
        best_inlier_count = 0
        best_inliers = None
        best_R = None
        best_t = None
        
        logger.info(f"RANSAC parameters:")
        logger.info(f"  - Min samples: {self.min_samples}")
        logger.info(f"  - Max iterations: {self.max_iterations}")
        logger.info(f"  - Inlier threshold: {self.inlier_threshold*1000:.1f}mm")
        logger.info(f"  - Total points: {len(positions_A)}")
        
        # RANSAC迭代
        for iteration in range(self.max_iterations):
            # 随机采样
            if len(positions_A) <= self.min_samples:
                sample_indices = np.arange(len(positions_A))
            else:
                sample_indices = np.random.choice(len(positions_A), self.min_samples, replace=False)
            
            sample_A = positions_A[sample_indices]
            sample_B = positions_B[sample_indices]
            
            try:
                # 计算变换
                R, t = self.compute_2d_svd_transformation(sample_A, sample_B)
                
                # 验证变换
                inliers, distances = self.count_inliers(positions_A, positions_B, R, t)
                inlier_count = np.sum(inliers)
                
                # 记录统计信息
                self.iteration_stats.append({
                    'iteration': iteration,
                    'inlier_count': inlier_count,
                    'inlier_ratio': inlier_count / len(positions_A),
                    'mean_distance': np.mean(distances[inliers]) if inlier_count > 0 else float('inf')
                })
                
                # 更新最佳模型
                if inlier_count > best_inlier_count:
                    best_inlier_count = inlier_count
                    best_inliers = inliers.copy()
                    best_R = R.copy()
                    best_t = t.copy()
                    
                    logger.info(f"  Iteration {iteration}: New best model with {inlier_count}/{len(positions_A)} inliers ({inlier_count/len(positions_A)*100:.1f}%)")
                
            except Exception as e:
                logger.warning(f"  Iteration {iteration}: Failed to compute transformation: {e}")
                continue
        
        if best_inliers is None:
            logger.error("RANSAC failed to find any valid transformation")
            return None, None, None, None
        
        # 提取最佳内点
        inlier_A = positions_A[best_inliers]
        inlier_B = positions_B[best_inliers]
        outlier_A = positions_A[~best_inliers]
        outlier_B = positions_B[~best_inliers]
        
        logger.info(f"RANSAC completed:")
        logger.info(f"  - Best inlier count: {best_inlier_count}/{len(positions_A)} ({best_inlier_count/len(positions_A)*100:.1f}%)")
        logger.info(f"  - Outliers removed: {len(positions_A) - best_inlier_count}")
        
        # 存储结果
        self.best_inliers = best_inliers
        self.best_transformation = (best_R, best_t)
        
        return inlier_A, inlier_B, outlier_A, outlier_B
    
    def visualize_ransac_results(self, original_A, original_B, inlier_A, inlier_B, outlier_A, outlier_B):
        """可视化RANSAC结果"""
        logger.info("Creating RANSAC visualization...")
        
        # 确保所有数组都是numpy数组
        original_A = np.array(original_A)
        original_B = np.array(original_B)
        
        fig = plt.figure(figsize=(20, 12))
        
        # 3D视图 - 剔除前
        ax1 = fig.add_subplot(231, projection='3d')
        ax1.scatter(original_A[:, 0], original_A[:, 2], original_A[:, 1], 
                   c='blue', marker='o', s=30, label='Source Points', alpha=0.7)
        ax1.scatter(original_B[:, 0], original_B[:, 2], original_B[:, 1], 
                   c='red', marker='^', s=30, label='Target Points', alpha=0.7)
        ax1.set_xlabel('X [m]')
        ax1.set_ylabel('Z [m]')
        ax1.set_zlabel('Y [m]')
        ax1.set_title(f'Before RANSAC (Total: {len(original_A)} points)')
        ax1.legend()
        ax1.set_zlim(-0.1, 0.1)
        
        # 3D视图 - 剔除后（内点）
        ax2 = fig.add_subplot(232, projection='3d')
        if len(inlier_A) > 0:
            ax2.scatter(inlier_A[:, 0], inlier_A[:, 2], inlier_A[:, 1], 
                       c='green', marker='o', s=30, label='Inlier Source', alpha=0.7)
            ax2.scatter(inlier_B[:, 0], inlier_B[:, 2], inlier_B[:, 1], 
                       c='darkgreen', marker='^', s=30, label='Inlier Target', alpha=0.7)
        ax2.set_xlabel('X [m]')
        ax2.set_ylabel('Z [m]')
        ax2.set_zlabel('Y [m]')
        ax2.set_title(f'After RANSAC - Inliers ({len(inlier_A)} points)')
        ax2.legend()
        ax2.set_zlim(-0.1, 0.1)
        
        # 3D视图 - 被剔除的点（外点）
        ax3 = fig.add_subplot(233, projection='3d')
        if len(outlier_A) > 0:
            ax3.scatter(outlier_A[:, 0], outlier_A[:, 2], outlier_A[:, 1], 
                       c='orange', marker='o', s=30, label='Outlier Source', alpha=0.7)
            ax3.scatter(outlier_B[:, 0], outlier_B[:, 2], outlier_B[:, 1], 
                       c='red', marker='^', s=30, label='Outlier Target', alpha=0.7)
        ax3.set_xlabel('X [m]')
        ax3.set_ylabel('Z [m]')
        ax3.set_zlabel('Y [m]')
        ax3.set_title(f'Removed Outliers ({len(outlier_A)} points)')
        ax3.legend()
        ax3.set_zlim(-0.1, 0.1)
        
        # XZ平面视图 - 剔除前
        ax4 = fig.add_subplot(234)
        ax4.scatter(original_A[:, 0], original_A[:, 2], c='blue', marker='o', s=30, 
                   label='Source Points', alpha=0.7)
        ax4.scatter(original_B[:, 0], original_B[:, 2], c='red', marker='^', s=30, 
                   label='Target Points', alpha=0.7)
        ax4.set_xlabel('X (Lateral) [m]')
        ax4.set_ylabel('Z (Longitudinal) [m]')
        ax4.set_title(f'XZ Plane - Before RANSAC ({len(original_A)} points)')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        ax4.axis('equal')
        
        # XZ平面视图 - 剔除后（内点）
        ax5 = fig.add_subplot(235)
        if len(inlier_A) > 0:
            ax5.scatter(inlier_A[:, 0], inlier_A[:, 2], c='green', marker='o', s=30, 
                       label='Inlier Source', alpha=0.7)
            ax5.scatter(inlier_B[:, 0], inlier_B[:, 2], c='darkgreen', marker='^', s=30, 
                       label='Inlier Target', alpha=0.7)
        ax5.set_xlabel('X (Lateral) [m]')
        ax5.set_ylabel('Z (Longitudinal) [m]')
        ax5.set_title(f'XZ Plane - Inliers ({len(inlier_A)} points)')
        ax5.legend()
        ax5.grid(True, alpha=0.3)
        ax5.axis('equal')
        
        # XZ平面视图 - 被剔除的点
        ax6 = fig.add_subplot(236)
        if len(outlier_A) > 0:
            ax6.scatter(outlier_A[:, 0], outlier_A[:, 2], c='orange', marker='o', s=30, 
                       label='Outlier Source', alpha=0.7)
            ax6.scatter(outlier_B[:, 0], outlier_B[:, 2], c='red', marker='^', s=30, 
                       label='Outlier Target', alpha=0.7)
        ax6.set_xlabel('X (Lateral) [m]')
        ax6.set_ylabel('Z (Longitudinal) [m]')
        ax6.set_title(f'XZ Plane - Outliers ({len(outlier_A)} points)')
        ax6.legend()
        ax6.grid(True, alpha=0.3)
        ax6.axis('equal')
        
        plt.tight_layout()
        plt.savefig(os.path.join(img_dir, 'ransac_filtering_results.png'), dpi=300, bbox_inches='tight')
        plt.close()
        
        # 创建RANSAC迭代统计图
        self.plot_ransac_statistics()
        
        logger.info("RANSAC visualization saved")
    
    def plot_ransac_statistics(self):
        """绘制RANSAC迭代统计"""
        if not self.iteration_stats:
            return
        
        iterations = [stat['iteration'] for stat in self.iteration_stats]
        inlier_counts = [stat['inlier_count'] for stat in self.iteration_stats]
        inlier_ratios = [stat['inlier_ratio'] for stat in self.iteration_stats]
        mean_distances = [stat['mean_distance'] for stat in self.iteration_stats if stat['mean_distance'] != float('inf')]
        
        fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 6))
        
        # 内点数量
        ax1.plot(iterations, inlier_counts, 'b-', alpha=0.7)
        ax1.scatter(iterations, inlier_counts, c='blue', s=20, alpha=0.7)
        if inlier_counts:
            best_iter = iterations[np.argmax(inlier_counts)]
            best_count = max(inlier_counts)
            ax1.axhline(y=best_count, color='red', linestyle='--', alpha=0.7, label=f'Best: {best_count}')
            ax1.scatter([best_iter], [best_count], c='red', s=100, marker='*', label=f'Best iteration: {best_iter}')
        ax1.set_xlabel('Iteration')
        ax1.set_ylabel('Inlier Count')
        ax1.set_title('RANSAC Inlier Count per Iteration')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 内点比例
        ax2.plot(iterations, [ratio*100 for ratio in inlier_ratios], 'g-', alpha=0.7)
        ax2.scatter(iterations, [ratio*100 for ratio in inlier_ratios], c='green', s=20, alpha=0.7)
        if inlier_ratios:
            best_ratio = max(inlier_ratios) * 100
            ax2.axhline(y=best_ratio, color='red', linestyle='--', alpha=0.7, label=f'Best: {best_ratio:.1f}%')
        ax2.set_xlabel('Iteration')
        ax2.set_ylabel('Inlier Ratio [%]')
        ax2.set_title('RANSAC Inlier Ratio per Iteration')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # 平均距离
        if mean_distances:
            valid_iters = [iterations[i] for i, stat in enumerate(self.iteration_stats) if stat['mean_distance'] != float('inf')]
            ax3.plot(valid_iters, [d*1000 for d in mean_distances], 'orange', alpha=0.7)
            ax3.scatter(valid_iters, [d*1000 for d in mean_distances], c='orange', s=20, alpha=0.7)
            ax3.axhline(y=self.inlier_threshold*1000, color='red', linestyle='--', alpha=0.7, 
                       label=f'Threshold: {self.inlier_threshold*1000:.1f}mm')
        ax3.set_xlabel('Iteration')
        ax3.set_ylabel('Mean Inlier Distance [mm]')
        ax3.set_title('RANSAC Mean Inlier Distance per Iteration')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(img_dir, 'ransac_statistics.png'), dpi=300, bbox_inches='tight')
        plt.close()
    
    def save_ransac_results(self, original_A, original_B, inlier_A, inlier_B, outlier_A, outlier_B, original_df=None):
        """保存RANSAC结果"""
        # 保存内点
        if len(inlier_A) > 0:
            inlier_data = np.hstack([inlier_A, inlier_B])
            np.savetxt(os.path.join(result_dir, "ransac_inliers.txt"), inlier_data, 
                      header="source_x source_y source_z target_x target_y target_z")
        
        # 保存外点
        if len(outlier_A) > 0:
            outlier_data = np.hstack([outlier_A, outlier_B])
            np.savetxt(os.path.join(result_dir, "ransac_outliers.txt"), outlier_data, 
                      header="source_x source_y source_z target_x target_y target_z")
        
        # 生成内点CSV文件（新增功能）
        if len(inlier_A) > 0 and original_df is not None:
            self.save_inlier_csv(original_A, original_B, inlier_A, inlier_B, original_df)
        
        # 保存RANSAC参数和结果摘要
        with open(os.path.join(result_dir, "ransac_summary.txt"), "w") as f:
            f.write("RANSAC Filtering Summary\n")
            f.write("=" * 30 + "\n")
            f.write(f"Parameters:\n")
            f.write(f"  - Min samples: {self.min_samples}\n")
            f.write(f"  - Max iterations: {self.max_iterations}\n")
            f.write(f"  - Inlier threshold: {self.inlier_threshold*1000:.1f}mm\n")
            f.write(f"\nResults:\n")
            f.write(f"  - Original points: {len(original_A)}\n")
            f.write(f"  - Inliers: {len(inlier_A)} ({len(inlier_A)/len(original_A)*100:.1f}%)\n")
            f.write(f"  - Outliers: {len(outlier_A)} ({len(outlier_A)/len(original_A)*100:.1f}%)\n")
            if self.best_transformation:
                f.write(f"  - Best transformation found: Yes\n")
            else:
                f.write(f"  - Best transformation found: No\n")
    
    def save_inlier_csv(self, original_A, original_B, inlier_A, inlier_B, original_df):
        """保存内点的CSV文件"""
        logger.info("Generating inlier CSV file...")
        
        # 创建原始点到内点的映射
        original_A = np.array(original_A)
        original_B = np.array(original_B)
        
        # 找到内点在原始数据中的索引
        inlier_indices = []
        
        for i, (inlier_a, inlier_b) in enumerate(zip(inlier_A, inlier_B)):
            # 在原始数据中找到匹配的点对
            for j, (orig_a, orig_b) in enumerate(zip(original_A, original_B)):
                # 检查是否为同一个点对（使用小的容差）
                if (np.allclose(inlier_a, orig_a, atol=1e-10) and 
                    np.allclose(inlier_b, orig_b, atol=1e-10)):
                    inlier_indices.append(j)
                    break
        
        # 创建内点数据框
        if len(inlier_indices) > 0:
            inlier_df = original_df.iloc[inlier_indices].copy()
            inlier_df.reset_index(drop=True, inplace=True)
            
            # 添加RANSAC标记列
            inlier_df['ransac_inlier'] = True
            inlier_df['ransac_index'] = range(len(inlier_df))
            
            # 保存为CSV
            inlier_csv_path = os.path.join(result_dir, "ransac_inlier_data.csv")
            inlier_df.to_csv(inlier_csv_path, index=False)
            
            logger.info(f"Inlier CSV saved: {inlier_csv_path}")
            logger.info(f"Inlier CSV contains {len(inlier_df)} rows")
            
            # 保存列信息
            with open(os.path.join(result_dir, "inlier_csv_info.txt"), "w") as f:
                f.write("RANSAC Inlier CSV Information\n")
                f.write("=" * 40 + "\n")
                f.write(f"File: ransac_inlier_data.csv\n")
                f.write(f"Total rows: {len(inlier_df)}\n")
                f.write(f"Columns: {list(inlier_df.columns)}\n")
                f.write(f"Original dataset rows: {len(original_df)}\n")
                f.write(f"Inlier ratio: {len(inlier_df)/len(original_df)*100:.2f}%\n")
                f.write(f"\nColumn descriptions:\n")
                f.write(f"  - ransac_inlier: Always True for this file\n")
                f.write(f"  - ransac_index: Sequential index in inlier dataset\n")
                f.write(f"  - Other columns: Same as original dataset\n")
        else:
            logger.warning("No inlier indices found - CSV not generated")

class NonRigidDeformationModel:
    """
    Non-rigid deformation model using Radial Basis Function (RBF) interpolation
    """
    def __init__(self, method='thin_plate_spline', smoothing=0.001, constrain_y=True):
        self.method = method
        self.smoothing = smoothing
        self.constrain_y = constrain_y
        self.rbf_x = None
        self.rbf_z = None
        self.source_points = None
        
    def learn_deformation(self, source_points, residual_vectors):
        """
        学习非刚性形变模型
        source_points: SVD变换后的源点 (N, 3)
        residual_vectors: 残差向量 (N, 3)
        """
        source_points = np.array(source_points)
        residual_vectors = np.array(residual_vectors)
        
        # 只在XZ平面上学习形变
        if self.constrain_y:
            source_xz = source_points[:, [0, 2]]
            residual_xz = residual_vectors[:, [0, 2]]
            
            # 学习X方向的形变
            try:
                self.rbf_x = RBFInterpolator(
                    source_xz, 
                    residual_xz[:, 0], 
                    kernel=self.method,
                    smoothing=self.smoothing
                )
                
                # 学习Z方向的形变
                self.rbf_z = RBFInterpolator(
                    source_xz, 
                    residual_xz[:, 1], 
                    kernel=self.method,
                    smoothing=self.smoothing
                )
                
                self.source_points = source_xz
                logger.info(f"Non-rigid deformation model learned with {len(source_points)} control points")
                return True
                
            except Exception as e:
                logger.error(f"Failed to learn deformation model: {e}")
                return False
        else:
            # 3D形变学习（暂时不实现，因为约束Y轴）
            logger.warning("3D deformation learning not implemented with Y-axis constraint")
            return False
    
    def predict_deformation(self, query_points):
        """
        预测给定点的形变
        query_points: 查询点 (M, 3)
        返回: 形变向量 (M, 3)
        """
        if self.rbf_x is None or self.rbf_z is None:
            logger.error("Deformation model not trained yet")
            return np.zeros_like(query_points)
        
        query_points = np.array(query_points)
        
        if self.constrain_y:
            query_xz = query_points[:, [0, 2]]
            
            try:
                # 预测X和Z方向的形变
                deformation_x = self.rbf_x(query_xz)
                deformation_z = self.rbf_z(query_xz)
                
                # 构造完整的形变向量
                deformation = np.zeros_like(query_points)
                deformation[:, 0] = deformation_x
                deformation[:, 2] = deformation_z
                # Y方向形变保持为0
                
                return deformation
                
            except Exception as e:
                logger.error(f"Failed to predict deformation: {e}")
                return np.zeros_like(query_points)
        else:
            return np.zeros_like(query_points)
    
    def visualize_deformation_field(self, bounds, resolution=50):
        """
        可视化形变场
        bounds: [x_min, x_max, z_min, z_max]
        resolution: 网格分辨率
        """
        if self.rbf_x is None or self.rbf_z is None:
            logger.warning("Cannot visualize: deformation model not trained")
            return
        
        x_min, x_max, z_min, z_max = bounds
        x_grid = np.linspace(x_min, x_max, resolution)
        z_grid = np.linspace(z_min, z_max, resolution)
        X, Z = np.meshgrid(x_grid, z_grid)
        
        # 构造查询点
        query_points_2d = np.column_stack([X.ravel(), Z.ravel()])
        
        try:
            # 预测形变
            deformation_x = self.rbf_x(query_points_2d)
            deformation_z = self.rbf_z(query_points_2d)
            
            # 重塑为网格
            Dx = deformation_x.reshape(X.shape)
            Dz = deformation_z.reshape(X.shape)
            
            # 可视化
            fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 6))
            
            # X方向形变
            im1 = ax1.contourf(X, Z, Dx*1000, levels=20, cmap='RdBu_r')
            ax1.quiver(X[::5, ::5], Z[::5, ::5], Dx[::5, ::5]*1000, np.zeros_like(Dx[::5, ::5]), 
                      scale=10, alpha=0.7)
            plt.colorbar(im1, ax=ax1)
            ax1.set_title('X-direction Deformation [mm]')
            ax1.set_xlabel('X [m]')
            ax1.set_ylabel('Z [m]')
            
            # Z方向形变
            im2 = ax2.contourf(X, Z, Dz*1000, levels=20, cmap='RdBu_r')
            ax2.quiver(X[::5, ::5], Z[::5, ::5], np.zeros_like(Dz[::5, ::5]), Dz[::5, ::5]*1000, 
                      scale=10, alpha=0.7)
            plt.colorbar(im2, ax=ax2)
            ax2.set_title('Z-direction Deformation [mm]')
            ax2.set_xlabel('X [m]')
            ax2.set_ylabel('Z [m]')
            
            # 形变大小
            magnitude = np.sqrt(Dx**2 + Dz**2) * 1000
            im3 = ax3.contourf(X, Z, magnitude, levels=20, cmap='viridis')
            ax3.quiver(X[::5, ::5], Z[::5, ::5], Dx[::5, ::5]*1000, Dz[::5, ::5]*1000, 
                      scale=10, alpha=0.7)
            plt.colorbar(im3, ax=ax3)
            ax3.set_title('Deformation Magnitude [mm]')
            ax3.set_xlabel('X [m]')
            ax3.set_ylabel('Z [m]')
            
            # 叠加控制点
            if self.source_points is not None:
                for ax in [ax1, ax2, ax3]:
                    ax.scatter(self.source_points[:, 0], self.source_points[:, 1], 
                             c='black', s=20, marker='o', alpha=0.8, label='Control Points')
                    ax.legend()
            
            plt.tight_layout()
            plt.savefig(os.path.join(img_dir, 'deformation_field.png'), dpi=300, bbox_inches='tight')
            plt.close()
            
            logger.info("Deformation field visualization saved")
            
        except Exception as e:
            logger.error(f"Failed to visualize deformation field: {e}")

class CoordinateTransformer:
    """
    Three-stage coordinate transformation: RANSAC filtering + SVD coarse + Non-rigid deformation learning
    """
    def __init__(self, positions_A=None, positions_B=None, original_df=None):
        self.T_svd = None
        self.deformation_model = None
        self.ransac_filter = None
        self.__positions_A = positions_A
        self.__positions_B = positions_B
        self.__original_df = original_df
        self.__filtered_positions_A = None
        self.__filtered_positions_B = None
        
    @staticmethod
    def construct_transformation_matrix(rotation_matrix, translation):
        T = np.eye(4)
        T[:3, :3] = rotation_matrix
        T[:3, 3] = translation
        return T

    def calculate_svd_transformation(self, positions_A=None, positions_B=None):
        """Stage 2: SVD-based coarse registration with Y-axis constraint (after RANSAC filtering)"""
        if positions_A is not None and positions_B is not None:
            self.__filtered_positions_A = positions_A
            self.__filtered_positions_B = positions_B
        elif self.__filtered_positions_A is None or self.__filtered_positions_B is None:
            logger.error("Please provide filtered position data first!")
            return

        positions_A = np.array(self.__filtered_positions_A)
        positions_B = np.array(self.__filtered_positions_B)

        # 只使用XZ坐标进行SVD变换
        positions_A_xz = positions_A[:, [0, 2]]
        positions_B_xz = positions_B[:, [0, 2]]

        centroid_A_xz = np.mean(positions_A_xz, axis=0)
        centroid_B_xz = np.mean(positions_B_xz, axis=0)

        H = np.dot((positions_A_xz - centroid_A_xz).T, (positions_B_xz - centroid_B_xz))
        U, S, Vt = np.linalg.svd(H)
        R_2d = np.dot(Vt.T, U.T)
        if np.linalg.det(R_2d) < 0:
            Vt[-1, :] *= -1
            R_2d = np.dot(Vt.T, U.T)
        
        translation_2d = centroid_B_xz.T - np.dot(R_2d, centroid_A_xz.T)
        
        # 构造3D变换矩阵
        self.T_svd = np.eye(4)
        self.T_svd[0, 0] = R_2d[0, 0]
        self.T_svd[0, 2] = R_2d[0, 1]
        self.T_svd[2, 0] = R_2d[1, 0]
        self.T_svd[2, 2] = R_2d[1, 1]
        self.T_svd[0, 3] = translation_2d[0]
        self.T_svd[2, 3] = translation_2d[1]
        
        logger.info("SVD transformation matrix calculated (Y-axis constrained, post-RANSAC)")
        return R_2d, translation_2d

    def apply_transformation(self, positions, T):
        """Apply transformation matrix to positions"""
        positions = np.array(positions)
        positions_homo = np.hstack([positions, np.ones((positions.shape[0], 1))])
        transformed = np.dot(T, positions_homo.T).T
        result = transformed[:, :3]
        # 确保Y坐标保持为0
        result[:, 1] = 0
        return result

    def calculate_directional_rmse(self, actual, predicted):
        """Calculate RMSE for each direction separately"""
        actual = np.array(actual)
        predicted = np.array(predicted)
        
        # 只考虑XZ平面的误差，因为Y轴被约束为0
        rmse_lateral = np.sqrt(np.mean((actual[:, 0] - predicted[:, 0])**2))
        rmse_vertical = 0.0  # Y轴被约束，误差为0
        rmse_longitudinal = np.sqrt(np.mean((actual[:, 2] - predicted[:, 2])**2))
        
        overall_rmse = np.sqrt(rmse_lateral**2 + rmse_longitudinal**2)
        horizontal_rmse = overall_rmse  # 等同于overall_rmse，因为Y=0
        
        return {
            'lateral_rmse': rmse_lateral,
            'vertical_rmse': rmse_vertical,
            'longitudinal_rmse': rmse_longitudinal,
            'horizontal_rmse': horizontal_rmse,
            'overall_rmse': overall_rmse
        }

    def evaluate_performance(self, actual, predicted):
        """Evaluate performance against targets"""
        rmse_results = self.calculate_directional_rmse(actual, predicted)
        
        lateral_pass = rmse_results['lateral_rmse'] <= SCALED_LATERAL_TARGET
        longitudinal_pass = rmse_results['longitudinal_rmse'] <= SCALED_LONGITUDINAL_TARGET
        horizontal_pass = rmse_results['horizontal_rmse'] <= SCALED_COMBINED_TARGET
        overall_pass = rmse_results['overall_rmse'] <= TARGET_RMSE
        
        real_world_equivalent = {
            'lateral_real_world_eq': rmse_results['lateral_rmse'] * SCALE_FACTOR,
            'longitudinal_real_world_eq': rmse_results['longitudinal_rmse'] * SCALE_FACTOR,
            'horizontal_real_world_eq': rmse_results['horizontal_rmse'] * SCALE_FACTOR,
            'overall_real_world_eq': rmse_results['overall_rmse'] * SCALE_FACTOR
        }
        
        return {
            'rmse_results': rmse_results,
            'pass_criteria': {
                'lateral_pass': lateral_pass,
                'longitudinal_pass': longitudinal_pass,
                'horizontal_pass': horizontal_pass,
                'overall_pass': overall_pass
            },
            'real_world_equivalent': real_world_equivalent
        }

    def visualize_transformation_stage(self, stage_name, positions_A, positions_B, transformed_positions, rmse_results, residual_vectors=None):
        """Visualize transformation results for a specific stage"""
        positions_A = np.array(positions_A)
        positions_B = np.array(positions_B)
        transformed_positions = np.array(transformed_positions)
        
        # 确保所有Y坐标都为0（用于显示）
        positions_A[:, 1] = 0
        positions_B[:, 1] = 0
        transformed_positions[:, 1] = 0
        
        # 计算个体误差（只考虑XZ平面）
        individual_errors = np.sqrt((positions_B[:, 0] - transformed_positions[:, 0])**2 + 
                                   (positions_B[:, 2] - transformed_positions[:, 2])**2)
        
        # 3D可视化
        fig = plt.figure(figsize=(20, 12))
        
        # 3D散点图
        ax1 = fig.add_subplot(221, projection='3d')
        
        ax1.scatter(positions_A[:, 0], positions_A[:, 2], positions_A[:, 1], 
                   c='blue', marker='o', s=50, label='Source Points', alpha=0.7)
        ax1.scatter(positions_B[:, 0], positions_B[:, 2], positions_B[:, 1], 
                   c='red', marker='^', s=50, label='Target Points', alpha=0.7)
        ax1.scatter(transformed_positions[:, 0], transformed_positions[:, 2], transformed_positions[:, 1], 
                   c='green', marker='x', s=50, label='Transformed Points', alpha=0.7)
        
        ax1.set_xlabel('X (Lateral) [m]')
        ax1.set_ylabel('Z (Longitudinal) [m]')
        ax1.set_zlabel('Y (Vertical) [m]')
        ax1.set_title(f'{stage_name} - 3D Point Cloud Registration')
        ax1.legend()
        
        # 设置Z轴范围以便更好地观察
        ax1.set_zlim(-0.1, 0.1)
        
        # 误差分布
        ax2 = fig.add_subplot(222)
        ax2.hist(individual_errors * 1000, bins=20, color='skyblue', edgecolor='black', alpha=0.7)
        ax2.axvline(x=TARGET_RMSE*1000, color='r', linestyle='--', linewidth=2, 
                   label=f'Target RMSE ({TARGET_RMSE*1000:.1f}mm)')
        ax2.set_xlabel('Individual Point Error [mm]')
        ax2.set_ylabel('Frequency')
        ax2.set_title(f'{stage_name} - Error Distribution')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # RMSE by direction
        ax3 = fig.add_subplot(223)
        directions = ['Lateral', 'Longitudinal', 'Horizontal', 'Overall']
        rmse_values = [
            rmse_results['lateral_rmse'] * 1000,
            rmse_results['longitudinal_rmse'] * 1000,
            rmse_results['horizontal_rmse'] * 1000,
            rmse_results['overall_rmse'] * 1000
        ]
        targets = [
            SCALED_LATERAL_TARGET * 1000,
            SCALED_LONGITUDINAL_TARGET * 1000,
            SCALED_COMBINED_TARGET * 1000,
            TARGET_RMSE * 1000
        ]
        
        bars = ax3.bar(directions, rmse_values, color=['lightblue', 'lightcoral', 'lightyellow', 'lightpink'])
        for i, (bar, target) in enumerate(zip(bars, targets)):
            ax3.axhline(y=target, color='red', linestyle='--', alpha=0.7)
            if rmse_values[i] <= target:
                bar.set_color('green')
                bar.set_alpha(0.7)
            else:
                bar.set_color('red')
                bar.set_alpha(0.7)
        
        ax3.set_ylabel('RMSE [mm]')
        ax3.set_title(f'{stage_name} - RMSE by Direction')
        ax3.tick_params(axis='x', rotation=45)
        ax3.grid(True, alpha=0.3)
        
        # XZ平面视图（最重要的导航视图）
        ax4 = fig.add_subplot(224)
        ax4.scatter(positions_A[:, 0], positions_A[:, 2], c='blue', marker='o', s=50, 
                   label='Source Points', alpha=0.7)
        ax4.scatter(positions_B[:, 0], positions_B[:, 2], c='red', marker='^', s=50, 
                   label='Target Points', alpha=0.7)
        ax4.scatter(transformed_positions[:, 0], transformed_positions[:, 2], c='green', marker='x', s=50, 
                   label='Transformed Points', alpha=0.7)
        
        # 绘制误差向量
        for i in range(len(positions_B)):
            if individual_errors[i] > TARGET_RMSE:
                ax4.plot([positions_B[i, 0], transformed_positions[i, 0]], 
                        [positions_B[i, 2], transformed_positions[i, 2]], 
                        'k--', alpha=0.3)
        
        # 如果有残差向量，绘制残差向量场
        if residual_vectors is not None:
            residual_vectors = np.array(residual_vectors)
            scale_factor = 20  # 放大向量以便可视化
            ax4.quiver(transformed_positions[:, 0], transformed_positions[:, 2], 
                      residual_vectors[:, 0] * scale_factor, residual_vectors[:, 2] * scale_factor, 
                      angles='xy', scale_units='xy', scale=1, color='purple', alpha=0.6, 
                      label='Residual Vectors (×20)')
        
        ax4.set_xlabel('X (Lateral) [m]')
        ax4.set_ylabel('Z (Longitudinal) [m]')
        ax4.set_title(f'{stage_name} - XZ Plane View')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        ax4.axis('equal')
        
        plt.tight_layout()
        
        # 保存阶段特定的文件名
        filename = f'{stage_name.lower().replace(" ", "_").replace("(", "").replace(")", "")}_transformation_results.png'
        plt.savefig(os.path.join(img_dir, filename), dpi=300, bbox_inches='tight')
        plt.close()
        
        # 创建详细的性能摘要图
        self._create_performance_summary(stage_name, rmse_results)

    def _create_performance_summary(self, stage_name, rmse_results):
        """Create detailed performance summary visualization"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
        
        # Performance vs targets
        categories = ['Lateral', 'Longitudinal', 'Horizontal', 'Overall']
        actual_values = [
            rmse_results['lateral_rmse'] * 1000,
            rmse_results['longitudinal_rmse'] * 1000,
            rmse_results['horizontal_rmse'] * 1000,
            rmse_results['overall_rmse'] * 1000
        ]
        target_values = [
            SCALED_LATERAL_TARGET * 1000,
            SCALED_LONGITUDINAL_TARGET * 1000,
            SCALED_COMBINED_TARGET * 1000,
            TARGET_RMSE * 1000
        ]
        
        x = np.arange(len(categories))
        width = 0.35
        
        bars1 = ax1.bar(x - width/2, actual_values, width, label='Actual RMSE', alpha=0.8)
        bars2 = ax1.bar(x + width/2, target_values, width, label='Target RMSE', alpha=0.8)
        
        # Color bars based on performance
        for i, (actual, target) in enumerate(zip(actual_values, target_values)):
            if actual <= target:
                bars1[i].set_color('green')
            else:
                bars1[i].set_color('red')
        
        ax1.set_xlabel('Direction')
        ax1.set_ylabel('RMSE [mm]')
        ax1.set_title(f'{stage_name} - Performance vs Targets')
        ax1.set_xticks(x)
        ax1.set_xticklabels(categories)
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Real-world equivalent
        real_world_eq = [val * SCALE_FACTOR / 10 for val in actual_values]  # Convert to cm
        
        bars3 = ax2.bar(categories, real_world_eq, color='lightblue', alpha=0.8)
        ax2.axhline(y=REAL_WORLD_LATERAL_TARGET * 100, color='red', linestyle='--', 
                   label=f'Real-world Target ({REAL_WORLD_LATERAL_TARGET * 100:.0f}cm)')
        
        ax2.set_xlabel('Direction')
        ax2.set_ylabel('Real-world Equivalent [cm]')
        ax2.set_title(f'{stage_name} - Real-world Equivalent Performance')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        filename = f'{stage_name.lower().replace(" ", "_").replace("(", "").replace(")", "")}_performance_summary.png'
        plt.savefig(os.path.join(img_dir, filename), dpi=300, bbox_inches='tight')
        plt.close()

    def three_stage_registration(self):
        """Perform three-stage registration: RANSAC + SVD + Non-rigid deformation learning"""
        if self.__positions_A is None or self.__positions_B is None:
            logger.error("Please provide position data first!")
            return None, None
        
        logger.info("=== Starting Three-Stage Registration (RANSAC + SVD + Non-rigid Deformation) ===")
        
        original_positions_A = np.array(self.__positions_A)
        original_positions_B = np.array(self.__positions_B)
        
        # Stage 1: RANSAC data filtering (without distance pre-filtering)
        logger.info("Stage 1: RANSAC Data Filtering (No distance pre-filtering)")
        self.ransac_filter = RANSACFilter(
            min_samples=RANSAC_MIN_SAMPLES,
            max_iterations=RANSAC_ITERATIONS,
            inlier_threshold=RANSAC_INLIER_THRESHOLD
        )
        
        inlier_A, inlier_B, outlier_A, outlier_B = self.ransac_filter.ransac_filter(
            original_positions_A, original_positions_B
        )
        
        if inlier_A is None or len(inlier_A) == 0:
            logger.error("RANSAC filtering failed - no inliers found")
            return None, None
        
        # 可视化RANSAC结果
        self.ransac_filter.visualize_ransac_results(
            original_positions_A, original_positions_B, 
            inlier_A, inlier_B, outlier_A, outlier_B
        )
        
        # 保存RANSAC结果（包括内点CSV）
        self.ransac_filter.save_ransac_results(
            original_positions_A, original_positions_B,
            inlier_A, inlier_B, outlier_A, outlier_B, self.__original_df
        )
        
        # 后续步骤使用过滤后的数据
        self.__filtered_positions_A = inlier_A
        self.__filtered_positions_B = inlier_B
        
        # Stage 2: SVD coarse registration
        logger.info("Stage 2: SVD Coarse Registration (Post-RANSAC)")
        self.calculate_svd_transformation()
        
        # Apply SVD transformation
        svd_transformed = self.apply_transformation(self.__filtered_positions_A, self.T_svd)
        
        # Evaluate SVD results
        svd_rmse_results = self.calculate_directional_rmse(self.__filtered_positions_B, svd_transformed)
        svd_performance = self.evaluate_performance(self.__filtered_positions_B, svd_transformed)
        
        logger.info(f"SVD Overall RMSE (post-RANSAC): {svd_rmse_results['overall_rmse']*1000:.3f}mm")
        
        # 计算残差向量
        residual_vectors = self.__filtered_positions_B - svd_transformed
        logger.info(f"Calculated residual vectors for {len(residual_vectors)} points")
        
        # 分析残差向量统计信息
        residual_magnitudes = np.sqrt(np.sum(residual_vectors**2, axis=1))
        logger.info(f"Residual vector statistics:")
        logger.info(f"  Mean magnitude: {np.mean(residual_magnitudes)*1000:.3f}mm")
        logger.info(f"  Max magnitude: {np.max(residual_magnitudes)*1000:.3f}mm")
        logger.info(f"  Std magnitude: {np.std(residual_magnitudes)*1000:.3f}mm")
        
        # Visualize SVD results with residual vectors
        self.visualize_transformation_stage("SVD Coarse Registration (Post-RANSAC)", 
                                           self.__filtered_positions_A, self.__filtered_positions_B, svd_transformed, 
                                           svd_rmse_results, residual_vectors)
        
        # Stage 3: Learn non-rigid deformation
        logger.info("Stage 3: Learning Non-rigid Deformation")
        
        # 初始化形变模型
        self.deformation_model = NonRigidDeformationModel(
            method='thin_plate_spline',
            smoothing=0.001,
            constrain_y=True
        )
        
        # 学习形变模型
        success = self.deformation_model.learn_deformation(svd_transformed, residual_vectors)
        
        if not success:
            logger.error("Failed to learn deformation model")
            return None, None
        
        # 应用学习到的形变
        predicted_deformation = self.deformation_model.predict_deformation(svd_transformed)
        final_transformed = svd_transformed + predicted_deformation
        
        # 确保Y坐标保持为0
        final_transformed[:, 1] = 0
        
        # Evaluate final results
        final_rmse_results = self.calculate_directional_rmse(self.__filtered_positions_B, final_transformed)
        final_performance = self.evaluate_performance(self.__filtered_positions_B, final_transformed)
        
        logger.info(f"Final Overall RMSE: {final_rmse_results['overall_rmse']*1000:.3f}mm")
        
        # 计算形变校正后的残差
        final_residuals = self.__filtered_positions_B - final_transformed
        final_residual_magnitudes = np.sqrt(np.sum(final_residuals**2, axis=1))
        logger.info(f"Final residual statistics:")
        logger.info(f"  Mean magnitude: {np.mean(final_residual_magnitudes)*1000:.3f}mm")
        logger.info(f"  Max magnitude: {np.max(final_residual_magnitudes)*1000:.3f}mm")
        logger.info(f"  Improvement: {(np.mean(residual_magnitudes) - np.mean(final_residual_magnitudes))*1000:.3f}mm")
        
        # Visualize final results
        self.visualize_transformation_stage("Non-rigid Deformation Final", 
                                           self.__filtered_positions_A, self.__filtered_positions_B, final_transformed, 
                                           final_rmse_results, final_residuals)
        
        # 可视化形变场
        if len(self.__filtered_positions_A) > 0:
            # 计算点云边界
            x_min, x_max = np.min(svd_transformed[:, 0]), np.max(svd_transformed[:, 0])
            z_min, z_max = np.min(svd_transformed[:, 2]), np.max(svd_transformed[:, 2])
            
            # 扩展边界
            x_range = x_max - x_min
            z_range = z_max - z_min
            bounds = [
                x_min - 0.1 * x_range, x_max + 0.1 * x_range,
                z_min - 0.1 * z_range, z_max + 0.1 * z_range
            ]
            
            self.deformation_model.visualize_deformation_field(bounds, resolution=30)
        
        # Print detailed results
        self._print_detailed_results(svd_performance, final_performance, len(original_positions_A), len(inlier_A))
        
        # Save transformation matrices and deformation model
        self._save_transformation_data()
        
        return self.T_svd, final_rmse_results

    def _print_detailed_results(self, svd_performance, final_performance, original_count, filtered_count):
        """Print detailed performance analysis"""
        logger.info("\n=== Detailed Performance Analysis ===")
        
        logger.info("RANSAC Filtering Results:")
        logger.info(f"  Original points: {original_count}")
        logger.info(f"  Filtered points: {filtered_count}")
        logger.info(f"  Points removed: {original_count - filtered_count} ({(original_count - filtered_count)/original_count*100:.1f}%)")
        
        logger.info("SVD Stage Results (Post-RANSAC):")
        svd_rmse = svd_performance['rmse_results']
        logger.info(f"  Lateral RMSE: {svd_rmse['lateral_rmse']*1000:.3f}mm")
        logger.info(f"  Longitudinal RMSE: {svd_rmse['longitudinal_rmse']*1000:.3f}mm")
        logger.info(f"  Overall RMSE: {svd_rmse['overall_rmse']*1000:.3f}mm")
        
        logger.info("Final (RANSAC + SVD + Deformation) Results:")
        final_rmse = final_performance['rmse_results']
        logger.info(f"  Lateral RMSE: {final_rmse['lateral_rmse']*1000:.3f}mm")
        logger.info(f"  Longitudinal RMSE: {final_rmse['longitudinal_rmse']*1000:.3f}mm")
        logger.info(f"  Overall RMSE: {final_rmse['overall_rmse']*1000:.3f}mm")
        
        # 计算改进
        improvement = (svd_rmse['overall_rmse'] - final_rmse['overall_rmse']) * 1000
        improvement_pct = improvement / (svd_rmse['overall_rmse'] * 1000) * 100
        logger.info(f"  Improvement: {improvement:.3f}mm ({improvement_pct:.1f}%)")
        
        logger.info("Target Achievement:")
        pass_criteria = final_performance['pass_criteria']
        logger.info(f"  Overall target achieved: {'✓' if pass_criteria['overall_pass'] else '✗'}")
        logger.info(f"  Target RMSE: {TARGET_RMSE*1000:.2f}mm")
        
        # Real-world equivalent
        rw_eq = final_performance['real_world_equivalent']
        logger.info("Real-world Equivalent Performance:")
        logger.info(f"  Overall equivalent: {rw_eq['overall_real_world_eq']*100:.2f}cm")

    def _save_transformation_data(self):
        """Save transformation matrices and deformation model data"""
        # Save SVD transformation
        if self.T_svd is not None:
            np.savetxt(os.path.join(result_dir, "T_svd.txt"), self.T_svd)
        
        # Save deformation model parameters if available
        if self.deformation_model is not None and self.deformation_model.source_points is not None:
            # Save control points
            np.savetxt(os.path.join(result_dir, "deformation_control_points.txt"), 
                      self.deformation_model.source_points)
            
            # Save model metadata
            with open(os.path.join(result_dir, "deformation_model_info.txt"), "w") as f:
                f.write(f"Method: {self.deformation_model.method}\n")
                f.write(f"Smoothing: {self.deformation_model.smoothing}\n")
                f.write(f"Y-axis constrained: {self.deformation_model.constrain_y}\n")
                f.write(f"Control points: {len(self.deformation_model.source_points)}\n")
            
        logger.info("Transformation data saved to results directory")

def process_laser_tracker_data(input_file):
    """Process laser tracker data"""
    logger.info(f"Processing laser tracker data from {input_file}")
    
    try:
        df = pd.read_csv(input_file)
        
        logger.info(f"Processed {len(df)} data points")
        
        return df
        
    except Exception as e:
        logger.error(f"Error processing laser tracker data: {e}")
        return None

def main():
    """Main function"""
    logger.info("Starting 1:32 scale model tracker data processing with RANSAC + SVD + Non-rigid Deformation")
    logger.info(f"Scale factor: {SCALE_FACTOR}")
    logger.info(f"Target RMSE: {TARGET_RMSE*1000:.2f}mm")
    logger.info(f"RANSAC parameters: min_samples={RANSAC_MIN_SAMPLES}, iterations={RANSAC_ITERATIONS}, threshold={RANSAC_INLIER_THRESHOLD*1000:.1f}mm")
    logger.info("RANSAC: No distance pre-filtering applied")
    
    global LASER_TRACKER_CSV
    if len(sys.argv) > 1:
        LASER_TRACKER_CSV = sys.argv[1]
    
    if not os.path.exists(LASER_TRACKER_CSV):
        logger.error(f"Laser tracker data file {LASER_TRACKER_CSV} not found.")
        logger.info("Usage: python script.py <path_to_laser_tracker.csv>")
        return
    
    # Process laser tracker data
    logger.info("Processing laser tracker data...")
    df = process_laser_tracker_data(LASER_TRACKER_CSV)
    
    if df is None:
        logger.error("Failed to process laser tracker data")
        return
    
    # Prepare data for transformation
    positions_A = [[row[TRACKER_X], 0, row[TRACKER_Y]] for _, row in df.iterrows()]
    positions_B = [[row[LASER_X], 0, row[LASER_Y]] for _, row in df.iterrows()]
    
    logger.info(f"Loaded {len(positions_A)} point pairs for registration")
    
    # Perform three-stage registration
    transformer = CoordinateTransformer(positions_A, positions_B, df)
    T_svd, final_rmse_results = transformer.three_stage_registration()
    
    if T_svd is not None and final_rmse_results is not None:
        success = final_rmse_results['overall_rmse'] <= TARGET_RMSE
        if success:
            logger.info(f"SUCCESS: Registration completed with RMSE {final_rmse_results['overall_rmse']*1000:.3f}mm")
        else:
            logger.info(f"PARTIAL: Registration completed, but RMSE {final_rmse_results['overall_rmse']*1000:.3f}mm exceeds target {TARGET_RMSE*1000:.2f}mm")
        
        # Save final summary
        summary_file = os.path.join(output_dir, "registration_summary.txt")
        with open(summary_file, "w") as f:
            f.write("Three-Stage Registration Summary (RANSAC + SVD + Non-rigid Deformation)\n")
            f.write("=" * 80 + "\n")
            f.write(f"Scale Factor: {SCALE_FACTOR}\n")
            f.write(f"Target RMSE: {TARGET_RMSE*1000:.2f}mm\n")
            f.write(f"Final RMSE: {final_rmse_results['overall_rmse']*1000:.3f}mm\n")
            f.write(f"Success: {'Yes' if success else 'No'}\n")
            f.write(f"Points processed: {len(positions_A)}\n")
            f.write(f"Points after RANSAC: {len(transformer._CoordinateTransformer__filtered_positions_A) if hasattr(transformer, '_CoordinateTransformer__filtered_positions_A') and transformer._CoordinateTransformer__filtered_positions_A is not None else 'N/A'}\n")
            f.write(f"Real-world equivalent: {final_rmse_results['overall_rmse']*SCALE_FACTOR*100:.2f}cm\n")
            f.write(f"\nRANSAC Parameters:\n")
            f.write(f"  Min samples: {RANSAC_MIN_SAMPLES}\n")
            f.write(f"  Iterations: {RANSAC_ITERATIONS}\n")
            f.write(f"  Inlier threshold: {RANSAC_INLIER_THRESHOLD*1000:.1f}mm\n")
            f.write(f"  Distance pre-filtering: Disabled\n")
            f.write("\nMethod: RANSAC outlier removal + SVD coarse registration + RBF-based non-rigid deformation learning\n")
            f.write("Deformation model: Thin-plate spline interpolation with Y-axis constraint\n")
            f.write("\nOutput files:\n")
            f.write("  - ransac_inlier_data.csv: Filtered point pairs for further processing\n")
            f.write("  - ransac_inliers.txt: Inlier coordinates\n")
            f.write("  - ransac_outliers.txt: Outlier coordinates\n")
    else:
        logger.error("Registration failed")
    
    logger.info("Processing complete")

if __name__ == "__main__":
    main()