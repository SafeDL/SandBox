#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Project: Lidar & Tracker Fusion System (Industrial Edition - Revised Flow)
Description: 
    修正后的全流程激光雷达与定位系统融合程序。
    
    Flow:
    1. [Parallel] Load & Preprocess Normal Data (Validation -> Sync -> Filter -> Physical Correct)
    2. [Parallel] Load & Preprocess Crossed Data (Validation -> Sync -> Filter -> Physical Correct)
    3. [Merge] Combine Normal & Crossed Data into one Global Dataset
    4. [Global] Registration (RANSAC + SVD + RBF) on the combined dataset
    5. [Global] Visualization & Reporting

Modules:
    - ConfigManager, DataLoader, LidarValidator, TimeSynchronizer, 
      SignalProcessor, CoordinateTransformer, RegistrationSolver, Visualizer, Pipeline
"""

import sys
import os
import json
import logging
import warnings
import time
import argparse
from typing import Dict, List, Optional, Tuple, Any, Union
from dataclasses import dataclass
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter
from scipy.interpolate import RBFInterpolator
from scipy.spatial.transform import Rotation as R

# 忽略 Pandas 的 SettingWithCopyWarning
pd.options.mode.chained_assignment = None 

# ==========================================
# 0. 基础设置与日志模块
# ==========================================

def setup_logging(output_dir: str, log_level: str = "INFO") -> logging.Logger:
    """配置全局日志系统"""
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    log_filename = os.path.join(output_dir, f"fusion_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
    
    logger = logging.getLogger("FusionSystem")
    logger.setLevel(getattr(logging, log_level.upper()))
    
    if logger.hasHandlers():
        logger.handlers.clear()
        
    # File Handler
    fh = logging.FileHandler(log_filename, encoding='utf-8')
    fh.setLevel(getattr(logging, log_level.upper()))
    fh_formatter = logging.Formatter('%(asctime)s - %(name)s - [%(levelname)s] - %(message)s')
    fh.setFormatter(fh_formatter)
    
    # Console Handler
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(getattr(logging, log_level.upper()))
    ch_formatter = logging.Formatter('%(asctime)s - [%(levelname)s] - %(message)s')
    ch.setFormatter(ch_formatter)
    
    logger.addHandler(fh)
    logger.addHandler(ch)
    
    return logger

logger = logging.getLogger("FusionSystem")

# ==========================================
# 1. 配置管理模块 (ConfigManager)
# ==========================================

class ConfigManager:
    """负责加载、验证和提供配置参数"""
    
    def __init__(self, config_path: str):
        self.config_path = config_path
        self.config = self._load_config()
        self._validate_config()

    def _load_config(self) -> Dict[str, Any]:
        if not os.path.exists(self.config_path):
            raise FileNotFoundError(f"Configuration file not found: {self.config_path}")
        try:
            with open(self.config_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except json.JSONDecodeError as e:
            raise ValueError(f"Invalid JSON format: {e}")

    def _validate_config(self):
        required_keys = [
            "data_paths", "direction_mappings", "preprocessing", 
            "synchronization", "filtering", "coordinate_mapping"
        ]
        for key in required_keys:
            if key not in self.config:
                raise KeyError(f"Missing required config section: '{key}'")
        if "output_dir" not in self.config["data_paths"]:
            raise KeyError("Missing 'output_dir' in 'data_paths'")

    def get(self, key: str, default: Any = None) -> Any:
        return self.config.get(key, default)

# ==========================================
# 2. 数据加载模块 (DataLoader)
# ==========================================

class DataLoader:
    """负责CSV文件的读取与基础清洗"""
    
    @staticmethod
    def load_csv(file_path: str) -> pd.DataFrame:
        if not file_path or not os.path.exists(file_path):
            logger.error(f"File path does not exist: {file_path}")
            return pd.DataFrame()
        
        try:
            logger.info(f"Loading data from: {file_path}")
            df = pd.read_csv(file_path)
            
            initial_len = len(df)
            df.dropna(how='all', inplace=True)
            
            if 'timestamp' in df.columns:
                df['timestamp'] = pd.to_numeric(df['timestamp'], errors='coerce')
                df.dropna(subset=['timestamp'], inplace=True)
                df.sort_values('timestamp', inplace=True)
            else:
                logger.error("Critical: 'timestamp' column missing.")
                return pd.DataFrame()
                
            logger.info(f"Loaded {len(df)} rows (dropped {initial_len - len(df)} rows).")
            return df
        except Exception as e:
            logger.error(f"Failed to load CSV: {e}")
            return pd.DataFrame()

# ==========================================
# 3. 激光雷达校验模块 (LidarValidator)
# ==========================================

class LidarValidator:
    """滑动窗口突变检测"""
    
    def __init__(self, config: Dict[str, Any], log_dir: str):
        self.cfg = config.get('preprocessing', {}).get('lidar_validation', {})
        self.enabled = self.cfg.get('enable', False)
        self.window_size = self.cfg.get('window_size', 15)
        self.threshold_mult = self.cfg.get('mutation_threshold_multiplier', 1.0)
        self.base_threshold = self.cfg.get('linear_error_threshold', 0.02)
        self.log_path = os.path.join(log_dir, "lidar_mutation_details.csv")
        
        if self.enabled:
            with open(self.log_path, 'w') as f:
                f.write("timestamp,channel,window_start,value_raw,value_fitted,residual,status\n")

    def validate(self, df: pd.DataFrame, target_cols: List[str]) -> pd.DataFrame:
        if not self.enabled: return df
        
        logger.info("Starting Lidar Validation (Sliding Window)...")
        df_copy = df.copy()
        total_mutations = 0
        
        for col in target_cols:
            if col not in df_copy.columns: continue
            mutations = self._scan_channel(df_copy, col)
            if mutations:
                total_mutations += len(mutations)
                df_copy.loc[mutations, col] = np.nan
                logger.warning(f"Channel {col}: {len(mutations)} mutations marked as NaN.")
        
        return df_copy

    def _scan_channel(self, df: pd.DataFrame, col: str) -> List[int]:
        data = df[col].values
        times = df['timestamp'].values
        n = len(data)
        step = max(1, self.window_size // 4)
        mutations = set()
        
        for i in range(0, n - self.window_size + 1, step):
            idx_range = range(i, i + self.window_size)
            y_win = data[idx_range]
            if np.any(np.isnan(y_win)): continue
            
            t_win = times[idx_range]
            t_norm = t_win - t_win[0]
            
            try:
                coeffs = np.polyfit(t_norm, y_win, 1)
                y_fit = np.polyval(coeffs, t_norm)
                res = np.abs(y_win - y_fit)
                
                max_idx = np.argmax(res)
                max_res = res[max_idx]
                global_idx = i + max_idx
                
                if max_res > (self.base_threshold * self.threshold_mult):
                    # 验证移除该点后是否显著改善
                    mask = np.ones(len(y_win), dtype=bool)
                    mask[max_idx] = False
                    coeffs_c = np.polyfit(t_norm[mask], y_win[mask], 1)
                    res_c = np.abs(y_win[mask] - np.polyval(coeffs_c, t_norm[mask]))
                    
                    if np.mean(res_c) < np.mean(res) * 0.6:
                        mutations.add(global_idx)
                        self._log(times[max_idx], col, i, y_win[max_idx], y_fit[max_idx], max_res)
            except:
                continue
        return list(mutations)

    def _log(self, ts, col, start, val, fit, res):
        with open(self.log_path, 'a') as f:
            f.write(f"{ts},{col},{start},{val:.4f},{fit:.4f},{res:.4f},DETECTED\n")

# ==========================================
# 4. 时间同步模块 (TimeSynchronizer)
# ==========================================

class TimeSynchronizer:
    """
    处理时间对齐。
    如果存在两个独立的数据流（例如 tracker_df 和 lidar_df），应使用 merge_asof。
    但在本例中，假设数据已在同一CSV中但存在空洞或不同频，主要进行插值和对齐。
    """
    
    def __init__(self, config: Dict[str, Any]):
        self.cfg = config.get('synchronization', {})
        self.outlier_detection = self.cfg.get('outlier_detection', False)
        self.sigma_thresh = self.cfg.get('outlier_threshold_sigma', 3.0)

    def sync_and_fill(self, df: pd.DataFrame) -> pd.DataFrame:
        logger.info("Synchronizing data (Interpolation & Filling)...")
        if df.empty: return df
        
        df = df.sort_values('timestamp')
        
        # 线性插值填补 LidarValidator 产生的空洞
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        df[numeric_cols] = df[numeric_cols].interpolate(method='linear', limit_direction='both')
        
        if self.outlier_detection:
            df = self._remove_global_outliers(df)
        return df

    def _remove_global_outliers(self, df: pd.DataFrame) -> pd.DataFrame:
        cols = [c for c in df.columns if 'timestamp' not in c and 'id' not in c]
        mask = np.ones(len(df), dtype=bool)
        for col in cols:
            if pd.api.types.is_numeric_dtype(df[col]):
                std = df[col].std()
                if std > 0:
                    z = np.abs((df[col] - df[col].mean()) / std)
                    mask &= (z < self.sigma_thresh)
        return df[mask]

# ==========================================
# 5. 信号处理模块 (SignalProcessor)
# ==========================================

class SignalProcessor:
    """SG滤波与姿态筛选"""
    
    def __init__(self, config: Dict[str, Any]):
        self.filter_cfg = config.get('filtering', {})
        self.pose_cfg = config.get('pose_filtering', {})

    def apply_filters(self, df: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
        win = self.filter_cfg.get('sg_window_length', 7)
        poly = self.filter_cfg.get('sg_polyorder', 2)
        if win % 2 == 0: win += 1
        if win <= poly: win = poly + 2
        
        logger.info(f"Applying SG Filter (win={win}, poly={poly})...")
        for col in cols:
            if col in df.columns:
                try:
                    df[col] = savgol_filter(df[col], win, poly)
                except Exception as e:
                    logger.error(f"SG Filter error on {col}: {e}")
        return df

    def filter_by_pose(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self.pose_cfg.get('enable_pose_stability_filter', False):
            return df
            
        logger.info("Applying Pose Stability Filter...")
        thresholds = {
            'roll': self.pose_cfg.get('roll_fluctuation_threshold', 1.0),
            'pitch': self.pose_cfg.get('pitch_fluctuation_threshold', 2.0),
            'yaw': self.pose_cfg.get('yaw_fluctuation_threshold', 5.0)
        }
        
        mask = pd.Series([True] * len(df), index=df.index)
        for axis, thresh in thresholds.items():
            col = next((c for c in df.columns if axis in c.lower()), None)
            if col:
                mask &= (np.abs(df[col] - df[col].mean()) < thresh)
        
        logger.info(f"Pose filter retained {mask.sum()}/{len(df)} rows.")
        return df[mask]

# ==========================================
# 6. 坐标变换模块 (CoordinateTransformer)
# ==========================================

class CoordinateTransformer:
    """坐标映射与物理校正"""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.phys_cfg = config.get('physical_correction', {})
        self.coord_cfg = config.get('coordinate_mapping', {})

    def map_columns(self, df: pd.DataFrame, direction: str) -> pd.DataFrame:
        mapping = self.config.get('direction_mappings', {}).get(direction)
        if not mapping: return df
        
        logger.info(f"Mapping columns for {direction}...")
        for src, tgt in mapping.items():
            tgt_col = f"standard_{tgt}"
            if src in df.columns:
                df[tgt_col] = df[src]
        
        # 符号修正
        trans = self.coord_cfg.get('coordinate_transform', {})
        if 'standard_laser_x' in df.columns:
            df['standard_laser_x'] *= trans.get('laser_x_sign', 1)
        if 'standard_laser_z' in df.columns:
            df['standard_laser_z'] *= trans.get('laser_z_sign', 1)
            
        return df

    def apply_physical_offset(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self.phys_cfg.get('enable_physical_correction', False):
            return df
            
        offset = self.phys_cfg.get('physical_offset', 0.0)
        logger.info(f"Applying physical offset: {offset}m (Z-axis)")
        if 'standard_laser_z' in df.columns:
            df['standard_laser_z'] += offset
        return df

# ==========================================
# 7. 核心配准算法 (RegistrationSolver)
# ==========================================

class RegistrationSolver:
    """
    RANSAC + SVD + RBF
    现在这个类将处理合并后的全量数据。
    """
    
    def __init__(self, config: Dict[str, Any]):
        self.ransac_n = 10
        self.ransac_iter = 3000 # 增加迭代次数以应对更多数据
        self.ransac_thresh = 0.05
        self.rbf_smoothing = 0.5

    def _compute_svd(self, A, B):
        centroid_A = np.mean(A, axis=0)
        centroid_B = np.mean(B, axis=0)
        AA = A - centroid_A
        BB = B - centroid_B
        H = np.dot(AA.T, BB)
        U, S, Vt = np.linalg.svd(H)
        R_mat = np.dot(Vt.T, U.T)
        if np.linalg.det(R_mat) < 0:
            Vt[-1, :] *= -1
            R_mat = np.dot(Vt.T, U.T)
        t_vec = centroid_B - np.dot(R_mat, centroid_A)
        return R_mat, t_vec

    def solve(self, df: pd.DataFrame) -> pd.DataFrame:
        req_cols = ['tracker_x', 'tracker_z', 'standard_laser_x', 'standard_laser_z']
        if not all(c in df.columns for c in req_cols):
            logger.error("Missing columns for registration.")
            return df
            
        valid_df = df.dropna(subset=req_cols).copy()
        if len(valid_df) < 50:
            logger.error("Insufficient points for registration.")
            return df
            
        src = valid_df[['tracker_x', 'tracker_z']].values
        dst = valid_df[['standard_laser_x', 'standard_laser_z']].values
        
        logger.info(f"Starting GLOBAL RANSAC Registration on {len(src)} points...")
        
        # --- RANSAC ---
        best_inliers = None
        best_count = -1
        best_R = np.eye(2)
        best_t = np.zeros(2)
        
        for _ in range(self.ransac_iter):
            idx = np.random.choice(len(src), self.ransac_n, replace=False)
            try:
                R_curr, t_curr = self._compute_svd(src[idx], dst[idx])
                err = np.linalg.norm((np.dot(src, R_curr.T) + t_curr) - dst, axis=1)
                inliers = err < self.ransac_thresh
                if np.sum(inliers) > best_count:
                    best_count = np.sum(inliers)
                    best_inliers = inliers
                    best_R = R_curr
                    best_t = t_curr
            except: continue
            
        logger.info(f"RANSAC Inliers: {best_count}/{len(src)}")
        
        if best_inliers is None:
            logger.error("RANSAC failed.")
            return df
            
        # --- Refined SVD ---
        R_final, t_final = self._compute_svd(src[best_inliers], dst[best_inliers])
        rigid_res = np.dot(src, R_final.T) + t_final
        
        # --- RBF Deformation ---
        logger.info("Calculating RBF Deformation Field...")
        try:
            # 仅使用内点训练 RBF
            train_src = rigid_res[best_inliers]
            train_resid = dst[best_inliers] - train_src
            
            # 为了防止内存溢出，如果点太多，进行下采样用于RBF训练
            if len(train_src) > 2000:
                sample_idx = np.random.choice(len(train_src), 2000, replace=False)
                train_src = train_src[sample_idx]
                train_resid = train_resid[sample_idx]
            
            rbf_x = RBFInterpolator(train_src, train_resid[:, 0], kernel='thin_plate_spline', smoothing=self.rbf_smoothing)
            rbf_z = RBFInterpolator(train_src, train_resid[:, 1], kernel='thin_plate_spline', smoothing=self.rbf_smoothing)
            
            deform_x = rbf_x(rigid_res)
            deform_z = rbf_z(rigid_res)
            
            final_x = rigid_res[:, 0] + deform_x
            final_z = rigid_res[:, 1] + deform_z
        except Exception as e:
            logger.warning(f"RBF failed ({e}), using rigid result.")
            final_x, final_z = rigid_res[:, 0], rigid_res[:, 1]
            
        # 将结果映射回原始 DataFrame (通过 index)
        df.loc[valid_df.index, 'processed_x'] = final_x
        df.loc[valid_df.index, 'processed_z'] = final_z
        
        # 计算误差
        err_final = np.sqrt((final_x - dst[:, 0])**2 + (final_z - dst[:, 1])**2)
        logger.info(f"Global RMSE: {np.sqrt(np.mean(err_final**2)):.4f} m")
        
        return df

# ==========================================
# 8. 可视化模块 (Visualizer)
# ==========================================

class Visualizer:
    """生成合并后的可视化报告"""
    
    def __init__(self, config: Dict[str, Any], output_dir: str):
        self.cfg = config.get('visualization', {})
        self.output_dir = output_dir
        
    def render(self, df: pd.DataFrame, suffix: str = "merged"):
        if not self.cfg.get('generate_static_plots', False): return
        
        logger.info(f"Generating visualization for: {suffix}")
        self._plot_trajectory(df, suffix)
        self._plot_residuals(df, suffix)

    def _plot_trajectory(self, df, suffix):
        plt.figure(figsize=(12, 10))
        
        # 分别绘制 Normal 和 Crossed 的原始点（如果有 source 标记）
        if 'source_direction' in df.columns:
            norm_mask = df['source_direction'] == 'normal'
            cross_mask = df['source_direction'] == 'crossed'
            plt.scatter(df.loc[norm_mask, 'standard_laser_x'], df.loc[norm_mask, 'standard_laser_z'], 
                        c='blue', s=5, alpha=0.3, label='Laser (Normal)')
            plt.scatter(df.loc[cross_mask, 'standard_laser_x'], df.loc[cross_mask, 'standard_laser_z'], 
                        c='cyan', s=5, alpha=0.3, label='Laser (Crossed)')
        else:
            plt.scatter(df['standard_laser_x'], df['standard_laser_z'], c='blue', s=1, alpha=0.3, label='Laser Raw')
            
        plt.scatter(df['tracker_x'], df['tracker_z'], c='gray', s=1, alpha=0.3, label='Tracker Raw')
        
        if 'processed_x' in df.columns:
            plt.scatter(df['processed_x'], df['processed_z'], c='red', s=2, alpha=0.6, label='Fused Result')
            
        plt.title(f"Global Trajectory Fusion - {suffix}")
        plt.xlabel("X (m)")
        plt.ylabel("Z (m)")
        plt.legend()
        plt.grid(True, linestyle='--', alpha=0.5)
        plt.axis('equal')
        plt.savefig(os.path.join(self.output_dir, f"global_traj_{suffix}.png"), dpi=150)
        plt.close()

    def _plot_residuals(self, df, suffix):
        if 'processed_x' not in df.columns: return
        
        dx = df['processed_x'] - df['standard_laser_x']
        dz = df['processed_z'] - df['standard_laser_z']
        err = np.sqrt(dx**2 + dz**2)
        
        plt.figure(figsize=(10, 6))
        plt.hist(err, bins=60, color='green', alpha=0.7, edgecolor='black')
        plt.title(f"Global Residual Distribution - {suffix}")
        plt.xlabel("Error (m)")
        plt.ylabel("Count")
        
        stats = f"Mean: {np.mean(err):.4f}\nRMSE: {np.sqrt(np.mean(err**2)):.4f}"
        plt.text(0.95, 0.95, stats, transform=plt.gca().transAxes, ha='right', va='top', 
                 bbox=dict(boxstyle='round', facecolor='white', alpha=0.9))
                 
        plt.savefig(os.path.join(self.output_dir, f"global_hist_{suffix}.png"), dpi=150)
        plt.close()

# ==========================================
# 9. 流程控制模块 (Pipeline - Revised)
# ==========================================

class ProcessingPipeline:
    """
    修正后的流程控制器：
    Preprocess(N) + Preprocess(C) -> Merge -> Register -> Visualize
    """
    
    def __init__(self, config_path: str):
        self.cfg_mgr = ConfigManager(config_path)
        self.config = self.cfg_mgr.config
        self.output_dir = self.config['data_paths']['output_dir']
        self.log_dir = os.path.join(self.output_dir, "logs")
        
        global logger
        logger = setup_logging(self.log_dir)
        logger.info("Pipeline Initialized (Revised Architecture).")

    def preprocess_direction(self, direction: str) -> pd.DataFrame:
        """
        执行单方向的预处理：加载 -> 映射 -> 校验 -> 同步 -> 滤波 -> 物理校正
        注意：这里不进行配准。
        """
        logger.info(f"--- Preprocessing Direction: {direction.upper()} ---")
        
        input_path = self.config['data_paths'].get(f"{direction}_input")
        df = DataLoader.load_csv(input_path)
        
        if df.empty:
            logger.warning(f"Data for {direction} is empty. Skipping.")
            return pd.DataFrame()
            
        # 1. 映射列名
        transformer = CoordinateTransformer(self.config)
        df = transformer.map_columns(df, direction)
        
        # 2. 标记数据来源 (用于后续合并时的溯源)
        df['source_direction'] = direction
        
        # 3. 异常突变检测
        validator = LidarValidator(self.config, self.log_dir)
        df = validator.validate(df, ['standard_laser_x', 'standard_laser_z'])
        
        # 4. 同步与插值
        syncer = TimeSynchronizer(self.config)
        df = syncer.sync_and_fill(df)
        
        # 5. 滤波 (SG + Pose)
        sig_proc = SignalProcessor(self.config)
        df = sig_proc.apply_filters(df, ['standard_laser_x', 'standard_laser_z', 'tracker_x', 'tracker_z'])
        df = sig_proc.filter_by_pose(df)
        
        # 6. 物理校正 (Physical Offset)
        # 这一步必须在合并前做，因为不同方向的物理安装误差可能不同(虽然这里用的是同一配置，但逻辑上属于传感器固有属性)
        df = transformer.apply_physical_offset(df)
        
        logger.info(f"Finished preprocessing {direction}. Rows: {len(df)}")
        return df

    def run(self):
        start_time = time.time()
        
        # 1. 分别预处理
        df_normal = self.preprocess_direction("normal")
        df_crossed = self.preprocess_direction("crossed")
        
        # 2. 合并数据 (Merge)
        logger.info("--- Merging Datasets ---")
        dfs_to_merge = []
        if not df_normal.empty: dfs_to_merge.append(df_normal)
        if not df_crossed.empty: dfs_to_merge.append(df_crossed)
        
        if not dfs_to_merge:
            logger.error("No valid data to process. Exiting.")
            return
            
        # 纵向合并
        df_merged = pd.concat(dfs_to_merge, ignore_index=True)
        
        # 按时间戳排序，保证时序性 (对于 RBF 和 可视化很重要)
        if 'timestamp' in df_merged.columns:
            df_merged = df_merged.sort_values('timestamp').reset_index(drop=True)
            
        logger.info(f"Merged dataset size: {len(df_merged)} rows.")
        
        # 3. 全局配准 (Registration)
        # 此时使用的是合并后的全量数据，RANSAC 能找到全局最优解
        solver = RegistrationSolver(self.config)
        df_result = solver.solve(df_merged)
        
        # 4. 全局可视化 (Visualization)
        viz = Visualizer(self.config, self.output_dir)
        viz.render(df_result, "global_combined")
        
        # 5. 保存最终结果
        final_path = os.path.join(self.output_dir, "final_fusion_result.csv")
        df_result.to_csv(final_path, index=False)
        
        logger.info(f"Pipeline completed in {time.time() - start_time:.2f}s.")
        logger.info(f"Result saved to: {final_path}")

# ==========================================
# Main Execution
# ==========================================

def main():
    parser = argparse.ArgumentParser(description="Lidar-Tracker Fusion (Revised)")
    parser.add_argument("--config", type=str, default="config.json")
    args = parser.parse_args()
    
    if not os.path.exists(args.config):
        print("Error: Config file not found.")
        sys.exit(1)
        
    try:
        pipeline = ProcessingPipeline(args.config)
        pipeline.run()
    except Exception as e:
        print(f"CRITICAL FAILURE: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()