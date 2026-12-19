#!/usr/bin/env python3

import rclpy  # 不使用ROS，仅保证环境一致；可删除
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import argparse
import os
import sys
from datetime import datetime
import json
import math

# 可选：如果你仍希望用配置管理器，可保持；否则可去掉
try:
    _tools_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..', 'tools'))
    if _tools_dir not in sys.path:
        sys.path.insert(0, _tools_dir)
    from config_manager import ConfigManager
    HAS_CFG = True
except Exception:
    HAS_CFG = False


class FSMFidelityAnalyzer:
    """
    Fidelity analyzer with:
      - GT vs Offline NDT alignment + errors (必选)
      - GT vs Online NDT alignment + errors (可选)
      - Path comparison plot: GT path vs Online vs Offline
      - Comprehensive benchmarking visualizations for algorithm evaluation
    """

    def __init__(self, ground_truth_csv, offline_ndt_csv, online_ndt_csv=None,
                 config_file="config.yaml", off_transform=None):
        self.ground_truth_csv = ground_truth_csv
        self.offline_ndt_csv = offline_ndt_csv
        self.online_ndt_csv = online_ndt_csv

        # 配置
        if HAS_CFG:
            self.cfg = ConfigManager(config_file)
            a2_cfg = self.cfg.get_a2_config()
            self.alignment_windows_ms = a2_cfg.get('parameters', {}).get('alignment_tolerance_windows_ms', [10, 50, 100, 200])
            self.min_alignment_rate = a2_cfg.get('parameters', {}).get('min_alignment_rate_percent', 50)
            self.outlier_removal_enabled = a2_cfg.get('parameters', {}).get('outlier_removal_enabled', True)
            self.outlier_iqr_factor = a2_cfg.get('parameters', {}).get('outlier_iqr_factor', 1.5)
            ts_fmt = self.cfg.get('file_management.file_naming.timestamp_format', '%Y%m%d_%H%M%S')
            self.dpi = self.cfg.get('visualization.dpi', 300)
        else:
            self.alignment_windows_ms = [10, 50, 100, 200]
            self.min_alignment_rate = 50
            self.outlier_removal_enabled = True
            self.outlier_iqr_factor = 1.5
            ts_fmt = '%Y%m%d_%H%M%S'
            self.dpi = 300

        self.off_transform = off_transform or {}

        self.analysis_timestamp = datetime.now().strftime(ts_fmt)
        self.setup_directories()

        plt.style.use('default')
        sns.set_palette("husl")
        plt.rcParams['figure.figsize'] = (16, 12)
        plt.rcParams['font.size'] = 12
        plt.rcParams['axes.grid'] = True
        plt.rcParams['grid.alpha'] = 0.3

        # 容器
        self.df_gt = None
        self.df_off = None
        self.df_on = None
        self.aligned_off = None
        self.aligned_on = None
        self.tol_off_ms = np.nan
        self.rate_off = 0.0
        self.tol_on_ms = np.nan
        self.rate_on = 0.0
        self.stats = {'offline': {}, 'online': {}}

    def setup_directories(self):
        self.base_dir = os.path.dirname(os.path.abspath(__file__))
        self.results_dir = os.path.join(self.base_dir, "results")
        self.analysis_dir = os.path.join(self.results_dir, f"fidelity_analysis_{self.analysis_timestamp}")
        os.makedirs(self.results_dir, exist_ok=True)
        os.makedirs(self.analysis_dir, exist_ok=True)
        print(f"Fidelity analysis output directory: {self.analysis_dir}")

    # ------------- 加载与校验 -------------
    def _load_pose_csv(self, path):
        df = pd.read_csv(path)
        needed = ['timestamp_ns','x','y','z','roll_rad','pitch_rad','yaw_rad','qw','qx','qy','qz']
        missing = [c for c in needed if c not in df.columns]
        if missing:
            raise ValueError(f"Missing columns in {os.path.basename(path)}: {missing}")
        df.sort_values('timestamp_ns', inplace=True)
        df.drop_duplicates('timestamp_ns', inplace=True)
        return df

    @staticmethod
    def _wrap_angle(a):
        return (a + np.pi) % (2*np.pi) - np.pi

    @staticmethod
    def _rpy_to_quat(roll, pitch, yaw):
        # 支持 numpy 向量
        roll = np.asarray(roll); pitch = np.asarray(pitch); yaw = np.asarray(yaw)
        cy = np.cos(yaw * 0.5); sy = np.sin(yaw * 0.5)
        cp = np.cos(pitch * 0.5); sp = np.sin(pitch * 0.5)
        cr = np.cos(roll * 0.5); sr = np.sin(roll * 0.5)
        qw = cr*cp*cy + sr*sp*sy
        qx = sr*cp*cy - cr*sp*sy
        qy = cr*sp*cy + sr*cp*sy
        qz = cr*cp*sy - sr*sp*cy
        return qw, qx, qy, qz

    def _apply_transform_inplace(self, df, t):
        """
        对 df 的 (x,y,z, roll,pitch,yaw, qw,qx,qy,qz) 做原地变换。
        仅做平面内（绕 z）的线性变换 + 平移；姿态按 yaw 修正。
        顺序：preset -> swap_xy -> flip -> rotate -> translate。
        注意：镜像不是旋转，四元数无法精确表示镜像，这里按 yaw 取反/变换近似处理即可。
        """
        if df is None or df.empty:
            return

        # 1) 预设：CARLA 左手 → ROS 右手（x->x, y->-y, z->z, yaw->-yaw）
        if t.get('preset') == 'carla_to_ros':
            df['y'] = -df['y']
            df['x'] = -df['x']

        # 2) 交换 x/y
        if t.get('swap_xy', False):
            x_old = df['x'].copy()
            df['x'] = df['y']
            df['y'] = x_old

        # 3) 轴翻转
        if t.get('flip_x', False):
            df['x'] = -df['x']
            df['yaw_rad'] = self._wrap_angle(np.pi - df['yaw_rad'])
        if t.get('flip_y', False):
            df['y'] = -df['y']
            df['yaw_rad'] = self._wrap_angle(-df['yaw_rad'])

        # 4) 平面旋转（逆时针为正）
        rot_deg = float(t.get('rotate_deg', 0.0) or 0.0)
        if abs(rot_deg) > 1e-9:
            th = math.radians(rot_deg)
            c, s = math.cos(th), math.sin(th)
            x = df['x'].values.copy()
            y = df['y'].values.copy()
            df['x'] = c*x - s*y
            df['y'] = s*x + c*y
            df['yaw_rad'] = self._wrap_angle(df['yaw_rad'] + th)

        # 5) 平移
        dx, dy, dz = t.get('translate', (0.0, 0.0, 0.0))
        if abs(dx) + abs(dy) + abs(dz) > 0:
            df['x'] = df['x'] + dx
            df['y'] = df['y'] + dy
            df['z'] = df['z'] + dz

        # 6) 根据更新后的 rpy 重算四元数（近似）
        qw, qx, qy, qz = self._rpy_to_quat(df['roll_rad'].values,
                                           df['pitch_rad'].values,
                                           df['yaw_rad'].values)
        df['qw'] = qw; df['qx'] = qx; df['qy'] = qy; df['qz'] = qz

    def load_data(self):
        print("Loading CSVs...")
        self.df_gt = self._load_pose_csv(self.ground_truth_csv)
        self.df_off = self._load_pose_csv(self.offline_ndt_csv)
        print(f"Loaded GT: {len(self.df_gt)}, Offline NDT: {len(self.df_off)}")
        if self.online_ndt_csv:
            self.df_on = self._load_pose_csv(self.online_ndt_csv)
            print(f"Loaded Online NDT: {len(self.df_on)}")

        # 可选：对某一侧应用坐标/手系变换（默认 offline）
        apply_on = (self.off_transform or {}).get('apply_on', 'offline')
        if apply_on in ('offline', 'online', 'gt'):
            target = {'offline': self.df_off, 'online': self.df_on, 'gt': self.df_gt}.get(apply_on)
            if target is not None:
                print(f"Applying transform on: {apply_on} -> {self.off_transform}")
                self._apply_transform_inplace(target, self.off_transform)

    # ------------- 对齐 -------------
    def _align_pair(self, df_a, df_b, label_a, label_b):
        if df_a is None or df_b is None or len(df_a) == 0 or len(df_b) == 0:
            return (pd.DataFrame(), np.nan, 0.0)
        wins_ns = [int(w*1e6) for w in self.alignment_windows_ms]
        best = None
        best_rate = -1.0
        for tol_ns in wins_ns:
            merged = pd.merge_asof(
                df_a, df_b, on='timestamp_ns',
                direction='nearest', tolerance=tol_ns,
                suffixes=(f'_{label_a}', f'_{label_b}')
            )
            merged.dropna(subset=[f'x_{label_b}', f'y_{label_b}'], inplace=True)
            rate = len(merged)/len(df_a)*100 if len(df_a) else 0.0
            print(f"Alignment {label_a}→{label_b} @ {tol_ns/1e6:.0f}ms: {len(merged)}/{len(df_a)} ({rate:.1f}%)")
            if rate > best_rate:
                best = (merged.copy(), tol_ns/1e6, rate)
                best_rate = rate
        if best is None:
            print(f"Warning: alignment failed for {label_a}→{label_b}")
            return (pd.DataFrame(), float(wins_ns[0]/1e6), 0.0)
        if best_rate < self.min_alignment_rate:
            print(f"Warning: low alignment rate for {label_a}→{label_b}: {best_rate:.1f}%")
        return best  # (df, tol_ms, rate)

    def align(self):
        self.aligned_off, self.tol_off_ms, self.rate_off = self._align_pair(self.df_off, self.df_gt, 'ndt', 'gt')
        if self.df_on is not None:
            self.aligned_on, self.tol_on_ms, self.rate_on = self._align_pair(self.df_on, self.df_gt, 'on', 'gt')
        else:
            self.aligned_on, self.tol_on_ms, self.rate_on = pd.DataFrame(), np.nan, 0.0

    # ------------- 误差计算与去极值 -------------
    @staticmethod
    def _norm_angle(a): return (a + np.pi) % (2*np.pi) - np.pi

    def _compute_errors(self, df, src_suf, ref_suf):
        if df is None or len(df) == 0:
            return pd.DataFrame()
        out = df.copy()
        # translation
        out['err_x'] = out[f'x_{src_suf}'] - out[f'x_{ref_suf}']
        out['err_y'] = out[f'y_{src_suf}'] - out[f'y_{ref_suf}']
        out['err_z'] = out[f'z_{src_suf}'] - out[f'z_{ref_suf}']
        out['trans_err_m'] = np.sqrt(out['err_x']**2 + out['err_y']**2 + out['err_z']**2)
        # rotation (deg)
        out['yaw_err_deg'] = np.degrees(self._norm_angle(out[f'yaw_rad_{src_suf}'] - out[f'yaw_rad_{ref_suf}']))
        out['pitch_err_deg'] = np.degrees(self._norm_angle(out[f'pitch_rad_{src_suf}'] - out[f'pitch_rad_{ref_suf}']))
        out['roll_err_deg'] = np.degrees(self._norm_angle(out[f'roll_rad_{src_suf}'] - out[f'roll_rad_{ref_suf}']))
        out['abs_yaw_err_deg'] = np.abs(out['yaw_err_deg'])
        out['abs_pitch_err_deg'] = np.abs(out['pitch_err_deg'])
        out['abs_roll_err_deg'] = np.abs(out['roll_err_deg'])
        out['rot_err_deg'] = np.sqrt(out['yaw_err_deg']**2 + out['pitch_err_deg']**2 + out['roll_err_deg']**2)
        return out

    def _remove_outliers_iqr(self, df, col):
        if df is None or len(df) == 0: return df
        if not self.outlier_removal_enabled or df.empty: return df
        Q1, Q3 = df[col].quantile(0.25), df[col].quantile(0.75)
        IQR = Q3 - Q1
        lo, hi = Q1 - self.outlier_iqr_factor*IQR, Q3 + self.outlier_iqr_factor*IQR
        keep = df[(df[col] >= lo) & (df[col] <= hi)]
        removed = len(df) - len(keep)
        if removed > 0:
            print(f"Outlier removal on {col}: removed {removed}/{len(df)} ({removed/len(df)*100:.1f}%)")
        return keep

    def compute_and_filter(self):
        self.aligned_off = self._compute_errors(self.aligned_off, 'ndt', 'gt')
        self.aligned_off = self._remove_outliers_iqr(self.aligned_off, 'trans_err_m')
        self.aligned_off = self._remove_outliers_iqr(self.aligned_off, 'abs_yaw_err_deg')
        if self.aligned_on is not None and len(self.aligned_on) > 0:
            self.aligned_on = self._compute_errors(self.aligned_on, 'on', 'gt')
            self.aligned_on = self._remove_outliers_iqr(self.aligned_on, 'trans_err_m')
            self.aligned_on = self._remove_outliers_iqr(self.aligned_on, 'abs_yaw_err_deg')

    # ------------- 统计与路径长度 -------------
    def _stats_block(self, df):
        if df is None or len(df) == 0:
            # 返回空统计，避免打印时报错
            empty = {'count': 0, 'mean': float('nan'), 'median': float('nan'),
                     'std': float('nan'), 'p95': float('nan'), 'p99': float('nan'), 'max': float('nan')}
            return {
                'translation_error_m': empty,
                'abs_yaw_error_deg': empty,
                'abs_pitch_error_deg': empty,
                'abs_roll_error_deg': empty,
                'rotation_error_deg': empty,
            }
        def stat(s):
            return {
                'count': int(s.count()),
                'mean': float(s.mean()),
                'median': float(s.median()),
                'std': float(s.std()),
                'p95': float(s.quantile(0.95)),
                'p99': float(s.quantile(0.99)),
                'max': float(s.max())
            }
        return {
            'translation_error_m': stat(df['trans_err_m']),
            'abs_yaw_error_deg': stat(df['abs_yaw_err_deg']),
            'abs_pitch_error_deg': stat(df['abs_pitch_error_deg']),
            'abs_roll_error_deg': stat(df['abs_roll_err_deg']),
            'rotation_error_deg': stat(df['rot_err_deg']),
        }

    @staticmethod
    def _path_length(df):
        if df is None or len(df) < 2: return 0.0
        dx = np.diff(df['x'].values)
        dy = np.diff(df['y'].values)
        dz = np.diff(df['z'].values)
        return float(np.sum(np.sqrt(dx*dx + dy*dy + dz*dz)))

    def summarize(self):
        self.stats['offline'] = self._stats_block(self.aligned_off)
        if self.aligned_on is not None:
            self.stats['online'] = self._stats_block(self.aligned_on)

        self.path_lengths = {
            'gt_m': self._path_length(self.df_gt),
            'offline_m': self._path_length(self.df_off),
            'online_m': self._path_length(self.df_on) if self.df_on is not None else None
        }

        out = {
            'metadata': {
                'analysis_timestamp': self.analysis_timestamp,
                'files': {
                    'ground_truth': os.path.basename(self.ground_truth_csv),
                    'offline_ndt': os.path.basename(self.offline_ndt_csv),
                    'online_ndt': os.path.basename(self.online_ndt_csv) if self.online_ndt_csv else None
                },
                'alignment': {
                    'offline': {'tolerance_ms': float(self.tol_off_ms) if not np.isnan(self.tol_off_ms) else None,
                                'rate_percent': float(self.rate_off)},
                    'online': {'tolerance_ms': float(self.tol_on_ms) if not np.isnan(self.tol_on_ms) else None,
                               'rate_percent': float(self.rate_on)} if self.df_on is not None else None
                },
                'outlier_removal': {
                    'enabled': self.outlier_removal_enabled,
                    'iqr_factor': self.outlier_iqr_factor
                },
                'transform': self.off_transform
            },
            'path_lengths_m': self.path_lengths,
            'error_statistics': self.stats
        }
        js = os.path.join(self.analysis_dir, f"fidelity_statistics_{self.analysis_timestamp}.json")
        with open(js, 'w') as f: json.dump(out, f, indent=2)
        print(f"Saved statistics to: {js}")

    # ------------- 输出报表与图 -------------
    def print_table(self):
        print("\n" + "="*90)
        print("FSM SANDBOX ALGORITHM BENCHMARKING ANALYSIS")
        print("="*90)
        print(f"\nAlignment:")
        off_tol = self.tol_off_ms if not np.isnan(self.tol_off_ms) else float('nan')
        print(f"  Offline NDT vs Ground Truth: tol={off_tol:.0f}ms, rate={self.rate_off:.1f}%")
        if self.df_on is not None:
            on_tol = self.tol_on_ms if not np.isnan(self.tol_on_ms) else float('nan')
            print(f"  Online  NDT vs Ground Truth: tol={on_tol:.0f}ms, rate={self.rate_on:.1f}%")

        def show(tag):
            st = self.stats[tag]
            N = st['translation_error_m']['count']
            print(f"\n[{tag.upper()} NDT ALGORITHM PERFORMANCE]  (N={N})")
            print(f"  Translation RMSE (mm): {st['translation_error_m']['mean']*1000 if N>0 else float('nan'):.2f}")
            print(f"  Translation P95 (mm):  {st['translation_error_m']['p95']*1000 if N>0 else float('nan'):.2f}")
            print(f"  Translation Max (mm):  {st['translation_error_m']['max']*1000 if N>0 else float('nan'):.2f}")
            print(f"  Yaw RMSE (deg):       {st['abs_yaw_error_deg']['mean'] if N>0 else float('nan'):.4f}")
            print(f"  Yaw P95 (deg):        {st['abs_yaw_error_deg']['p95'] if N>0 else float('nan'):.4f}")
            print(f"  Yaw Max (deg):        {st['abs_yaw_error_deg']['max'] if N>0 else float('nan'):.4f}")

        show('offline')
        if self.df_on is not None:
            show('online')

    def plot_comprehensive_analysis(self):
        """Generate comprehensive benchmarking analysis plots"""
        
        # Create figure with subplots
        fig = plt.figure(figsize=(20, 16))
        
        # 1. Path Comparison (Top)
        ax1 = plt.subplot(2, 3, (1, 2))
        
        # Calculate mean distances for display
        if len(self.aligned_off) > 0:
            mean_dist_off = self.aligned_off['trans_err_m'].mean()
            p95_dist_off = self.aligned_off['trans_err_m'].quantile(0.95)
        else:
            mean_dist_off = p95_dist_off = float('nan')
            
        if len(self.aligned_on) > 0:
            mean_dist_on = self.aligned_on['trans_err_m'].mean()
            p95_dist_on = self.aligned_on['trans_err_m'].quantile(0.95)
        else:
            mean_dist_on = p95_dist_on = float('nan')
        
        # Main paths
        ax1.plot(self.df_gt['x'], self.df_gt['y'], 'k-', linewidth=3, label='Ground Truth', alpha=0.8)
        ax1.plot(self.df_off['x'], self.df_off['y'], 'orange', linewidth=2, 
                label=f'Offline NDT (Mean: {mean_dist_off:.3f}m, P95: {p95_dist_off:.3f}m)', alpha=0.9)
        
        if self.df_on is not None:
            ax1.plot(self.df_on['x'], self.df_on['y'], 'blue', linewidth=2,
                    label=f'Online NDT (Mean: {mean_dist_on:.3f}m, P95: {p95_dist_on:.3f}m)', alpha=0.7)
        
        ax1.set_aspect('equal', adjustable='box')
        ax1.set_xlabel('X (m)', fontsize=12)
        ax1.set_ylabel('Y (m)', fontsize=12)
        ax1.set_title('Algorithm Benchmarking: NDT vs Ground Truth Trajectory', fontsize=14, fontweight='bold')
        ax1.legend(fontsize=10)
        ax1.grid(True, alpha=0.3)
        
        # 2. Detailed trajectory comparison (zoomed)
        ax2 = plt.subplot(2, 3, 3)
        
        # Show detailed comparison on aligned data
        if len(self.aligned_off) > 0:
            # Sample every 10th point for clarity
            step = max(1, len(self.aligned_off) // 100)
            gt_x = self.aligned_off['x_gt'][::step]
            gt_y = self.aligned_off['y_gt'][::step]
            ndt_x = self.aligned_off['x_ndt'][::step]
            ndt_y = self.aligned_off['y_ndt'][::step]
            
            ax2.plot(gt_x, gt_y, 'k-', linewidth=2, label='Ground Truth', alpha=0.8)
            ax2.plot(ndt_x, ndt_y, 'r-', linewidth=1.5, label='Offline NDT', alpha=0.9)
            
            # Add error vectors for some points
            for i in range(0, len(gt_x), max(1, len(gt_x)//10)):
                ax2.arrow(gt_x.iloc[i], gt_y.iloc[i], 
                         ndt_x.iloc[i] - gt_x.iloc[i], ndt_y.iloc[i] - gt_y.iloc[i],
                         head_width=0.5, head_length=0.3, fc='red', ec='red', alpha=0.6)
        
        ax2.set_aspect('equal', adjustable='box')
        ax2.set_xlabel('X (m)', fontsize=12)
        ax2.set_ylabel('Y (m)', fontsize=12)
        ax2.set_title('Detailed Error Visualization', fontsize=12, fontweight='bold')
        ax2.legend(fontsize=10)
        ax2.grid(True, alpha=0.3)
        
        # 3. Translation Error Distribution
        ax3 = plt.subplot(2, 3, 4)
        
        if len(self.aligned_off) > 0:
            errors_mm = self.aligned_off['trans_err_m'] * 1000  # Convert to mm
            ax3.hist(errors_mm, bins=50, alpha=0.7, color='orange', edgecolor='black', linewidth=0.5)
            ax3.axvline(errors_mm.mean(), color='red', linestyle='--', linewidth=2, 
                       label=f'Mean: {errors_mm.mean():.2f}mm')
            ax3.axvline(errors_mm.median(), color='green', linestyle='--', linewidth=2,
                       label=f'Median: {errors_mm.median():.2f}mm')
            ax3.axvline(errors_mm.quantile(0.95), color='purple', linestyle='--', linewidth=2,
                       label=f'P95: {errors_mm.quantile(0.95):.2f}mm')
        
        ax3.set_xlabel('Translation Error (mm)', fontsize=12)
        ax3.set_ylabel('Frequency', fontsize=12)
        ax3.set_title('Translation Error Distribution', fontsize=12, fontweight='bold')
        ax3.legend(fontsize=10)
        ax3.grid(True, alpha=0.3)
        
        # 4. Yaw Error Distribution
        ax4 = plt.subplot(2, 3, 5)
        
        if len(self.aligned_off) > 0:
            yaw_errors = self.aligned_off['abs_yaw_err_deg']
            ax4.hist(yaw_errors, bins=50, alpha=0.7, color='skyblue', edgecolor='black', linewidth=0.5)
            ax4.axvline(yaw_errors.mean(), color='red', linestyle='--', linewidth=2,
                       label=f'Mean: {yaw_errors.mean():.4f}°')
            ax4.axvline(yaw_errors.median(), color='green', linestyle='--', linewidth=2,
                       label=f'Median: {yaw_errors.median():.4f}°')
            ax4.axvline(yaw_errors.quantile(0.95), color='purple', linestyle='--', linewidth=2,
                       label=f'P95: {yaw_errors.quantile(0.95):.4f}°')
        
        ax4.set_xlabel('Absolute Yaw Error (degrees)', fontsize=12)
        ax4.set_ylabel('Frequency', fontsize=12)
        ax4.set_title('Yaw Error Distribution', fontsize=12, fontweight='bold')
        ax4.legend(fontsize=10)
        ax4.grid(True, alpha=0.3)
        
        # 5. Error Time Series
        ax5 = plt.subplot(2, 3, 6)
        
        if len(self.aligned_off) > 0:
            # Convert timestamp to relative time
            t_start = self.aligned_off['timestamp_ns'].min()
            time_rel = (self.aligned_off['timestamp_ns'] - t_start) / 1e9  # seconds
            
            ax5_twin = ax5.twinx()
            
            line1 = ax5.plot(time_rel, self.aligned_off['trans_err_m'] * 1000, 'orange', 
                           linewidth=1, alpha=0.8, label='Translation Error (mm)')
            line2 = ax5_twin.plot(time_rel, self.aligned_off['abs_yaw_err_deg'], 'blue', 
                                linewidth=1, alpha=0.8, label='Yaw Error (°)')
            
            ax5.set_xlabel('Time (seconds)', fontsize=12)
            ax5.set_ylabel('Translation Error (mm)', color='orange', fontsize=12)
            ax5_twin.set_ylabel('Yaw Error (degrees)', color='blue', fontsize=12)
            ax5.set_title('Error Time Series', fontsize=12, fontweight='bold')
            
            # Combine legends
            lines = line1 + line2
            labels = [l.get_label() for l in lines]
            ax5.legend(lines, labels, loc='upper right', fontsize=10)
            
            ax5.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # Save the comprehensive analysis
        out_path = os.path.join(self.analysis_dir, f'algorithm_benchmarking_analysis_{self.analysis_timestamp}.png')
        plt.savefig(out_path, dpi=self.dpi, bbox_inches='tight')
        print(f"Comprehensive benchmarking analysis saved: {out_path}")
        plt.close()
        
        return out_path

    def plot_error_summary_table(self):
        """Generate a summary table plot for algorithm performance"""
        
        fig, ax = plt.subplots(figsize=(12, 8))
        ax.axis('tight')
        ax.axis('off')
        
        # Prepare data for table
        if len(self.aligned_off) > 0:
            stats_off = self.stats['offline']
            
            table_data = [
                ['Metric', 'Mean', 'Median', 'P95', 'P99', 'Max', 'Std Dev'],
                ['Translation Error (mm)', 
                 f"{stats_off['translation_error_m']['mean']*1000:.2f}",
                 f"{stats_off['translation_error_m']['median']*1000:.2f}",
                 f"{stats_off['translation_error_m']['p95']*1000:.2f}",
                 f"{stats_off['translation_error_m']['p99']*1000:.2f}",
                 f"{stats_off['translation_error_m']['max']*1000:.2f}",
                 f"{stats_off['translation_error_m']['std']*1000:.2f}"],
                ['Yaw Error (degrees)',
                 f"{stats_off['abs_yaw_error_deg']['mean']:.4f}",
                 f"{stats_off['abs_yaw_error_deg']['median']:.4f}",
                 f"{stats_off['abs_yaw_error_deg']['p95']:.4f}",
                 f"{stats_off['abs_yaw_error_deg']['p99']:.4f}",
                 f"{stats_off['abs_yaw_error_deg']['max']:.4f}",
                 f"{stats_off['abs_yaw_error_deg']['std']:.4f}"],
                ['Pitch Error (degrees)',
                 f"{stats_off['abs_pitch_error_deg']['mean']:.4f}",
                 f"{stats_off['abs_pitch_error_deg']['median']:.4f}",
                 f"{stats_off['abs_pitch_error_deg']['p95']:.4f}",
                 f"{stats_off['abs_pitch_error_deg']['p99']:.4f}",
                 f"{stats_off['abs_pitch_error_deg']['max']:.4f}",
                 f"{stats_off['abs_pitch_error_deg']['std']:.4f}"],
                ['Roll Error (degrees)',
                 f"{stats_off['abs_roll_error_deg']['mean']:.4f}",
                 f"{stats_off['abs_roll_error_deg']['median']:.4f}",
                 f"{stats_off['abs_roll_error_deg']['p95']:.4f}",
                 f"{stats_off['abs_roll_error_deg']['p99']:.4f}",
                 f"{stats_off['abs_roll_error_deg']['max']:.4f}",
                 f"{stats_off['abs_roll_error_deg']['std']:.4f}"]
            ]
            
            table = ax.table(cellText=table_data[1:], colLabels=table_data[0],
                           cellLoc='center', loc='center', 
                           colColours=['lightblue']*7)
            
            table.auto_set_font_size(False)
            table.set_fontsize(11)
            table.scale(1.2, 2)
            
            # Style the header
            for i in range(len(table_data[0])):
                table[(0, i)].set_facecolor('#4472C4')
                table[(0, i)].set_text_props(weight='bold', color='white')
            
            # Style the data rows
            for i in range(1, len(table_data)):
                for j in range(len(table_data[0])):
                    if i % 2 == 0:
                        table[(i, j)].set_facecolor('#F2F2F2')
                    else:
                        table[(i, j)].set_facecolor('white')
        
        plt.title('NDT Algorithm Performance Statistics\n(Offline Benchmarking Results)', 
                 fontsize=16, fontweight='bold', pad=20)
        
        # Add metadata
        plt.figtext(0.5, 0.02, f'Analysis Timestamp: {self.analysis_timestamp} | '
                              f'Sample Count: {len(self.aligned_off)} | '
                              f'Alignment Rate: {self.rate_off:.1f}%',
                   ha='center', fontsize=10, style='italic')
        
        out_path = os.path.join(self.analysis_dir, f'algorithm_performance_table_{self.analysis_timestamp}.png')
        plt.savefig(out_path, dpi=self.dpi, bbox_inches='tight')
        print(f"Algorithm performance table saved: {out_path}")
        plt.close()
        
        return out_path

    def run(self):
        print("Starting Algorithm Benchmarking Analysis...")
        self.load_data()
        self.align()
        self.compute_and_filter()
        self.summarize()
        self.print_table()
        
        # Generate comprehensive plots
        self.plot_comprehensive_analysis()
        self.plot_error_summary_table()
        
        print("\nBenchmarking Analysis Complete!")
        print(f"All results saved to: {self.analysis_dir}")
        return True


def main():
    p = argparse.ArgumentParser(description='FSM Algorithm Benchmarking: Comprehensive Performance Analysis')
    p.add_argument('ground_truth_csv', help='Path to ground truth poses CSV')
    p.add_argument('offline_ndt_csv', help='Path to offline NDT poses CSV')
    p.add_argument('--online-ndt-csv', help='Path to online NDT poses CSV (optional)')
    p.add_argument('--config', default='config.yaml', help='Configuration file path (optional)')

    # Offline 坐标/手系变换（默认仅作用于 offline）
    p.add_argument('--off-cs', choices=['none', 'carla_to_ros'], default='none',
                   help='预设的离线坐标系变换：carla_to_ros 表示 y/yaw 取反（CARLA 左手→ROS 右手）')
    p.add_argument('--off-swap-xy', action='store_true', help='离线 x/y 交换')
    p.add_argument('--off-flip-x', action='store_true', help='离线 x 取反')
    p.add_argument('--off-flip-y', action='store_true', help='离线 y 取反（左/右手常用）')
    p.add_argument('--off-rotate-deg', type=float, default=0.0,
                   help='离线在平面上绕 z 轴旋转（度，逆时针为正）')
    p.add_argument('--off-translate', type=str, default='0,0,0',
                   help='离线平移 dx,dy,dz（米），逗号分隔')
    p.add_argument('--off-apply-on', choices=['offline','online','gt','none'], default='offline',
                   help='将上述变换应用到哪一侧（默认 offline），用于试验/排查')

    args = p.parse_args()

    for fp, name in [(args.ground_truth_csv,'ground truth'), (args.offline_ndt_csv,'offline ndt')]:
        if not os.path.exists(fp):
            print(f"Error: {name} file not found: {fp}"); sys.exit(1)
    if args.online_ndt_csv and not os.path.exists(args.online_ndt_csv):
        print(f"Warning: online NDT CSV not found: {args.online_ndt_csv} (analysis will focus on offline benchmarking)")
        args.online_ndt_csv = None

    # 解析平移
    try:
        dx, dy, dz = [float(v) for v in args.off_translate.split(',')]
    except Exception:
        print(f"Error: --off-translate 解析失败: {args.off_translate}，应为 'dx,dy,dz'")
        sys.exit(1)

    off_transform = dict(
        preset=(None if args.off_cs == 'none' else args.off_cs),
        swap_xy=args.off_swap_xy,
        flip_x=args.off_flip_x,
        flip_y=args.off_flip_y,
        rotate_deg=args.off_rotate_deg,
        translate=(dx, dy, dz),
        apply_on=args.off_apply_on,
    )

    analyzer = FSMFidelityAnalyzer(
        args.ground_truth_csv, args.offline_ndt_csv, args.online_ndt_csv,
        config_file=args.config, off_transform=off_transform
    )
    ok = analyzer.run()
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()