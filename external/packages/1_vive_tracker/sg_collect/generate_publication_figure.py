# -*- coding: utf-8 -*-
"""
Data Filtering Visualization Tool - Visualize data filtering process with pair-wise relations
Author: Visualization Team 🎨
Description:
- Supports raw and processed CSVs with specific paired columns:
  Raw:  (distance_2, distance_3) <-> (x, z)
  Proc: (laser_x, laser_z)       <-> (tracker_x, tracker_z)
- Generates publication-ready plots showing distributions, pair overlays, and filtering stats.
"""

import os
import argparse
from datetime import datetime
import logging

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


def _set_style():
    try:
        plt.style.use('seaborn-v0_8')
    except OSError:
        try:
            plt.style.use('seaborn')
        except OSError:
            plt.style.use('default')
            print("⚠️ Using default matplotlib style (seaborn not available)")
    sns.set_palette("husl")


_set_style()


RAW_TRACKER_X = "x"
RAW_TRACKER_Z = "z"
RAW_LIDAR_X = "distance_2"
RAW_LIDAR_Z = "distance_3"

PROC_TRACKER_X = "tracker_x"
PROC_TRACKER_Z = "tracker_z"
PROC_LIDAR_X = "laser_x"
PROC_LIDAR_Z = "laser_z"

# Optional world coordinates for global distribution plots (if present)
PROC_WORLD_X = "world_x"
PROC_WORLD_Z = "world_z"


class DataFilteringVisualizer:
    def __init__(self, raw_csv_path, processed_csv_path,
                 x_col=None, z_col=None, overlay_raw=False, pair_samples=5000):
        """
        Args:
            raw_csv_path: Path to raw CSV data
            processed_csv_path: Path to processed CSV data
            x_col, z_col: Optional explicit coordinate columns for global spatial plots
                          If None, will auto-pick from processed: prefer world_x/world_z
            overlay_raw: Overlay raw full set as background in overlay plot
            pair_samples: Max number of pair lines to draw to avoid overplot
        """
        self.raw_csv_path = raw_csv_path
        self.processed_csv_path = processed_csv_path
        self.overlay_raw = overlay_raw
        self.explicit_x_col = x_col
        self.explicit_z_col = z_col
        self.pair_samples = int(pair_samples)

        self.setup_logging()
        self.setup_color_scheme()
        self.load_data()

    def setup_logging(self):
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s'
        )
        self.logger = logging.getLogger(__name__)

    def setup_color_scheme(self):
        self.colors = {
            'raw_bg': '#BDBDBD',            # Grey background
            'raw_tracker': '#1f77b4',       # Blue for tracker (raw)
            'raw_lidar': '#ff7f0e',         # Orange for lidar (raw)
            'proc_tracker': '#2ca02c',      # Green for tracker (proc)
            'proc_lidar': '#d62728',        # Red for lidar (proc)
            'filtered_data': '#A23B72',
            'removed_data': '#F18F01',
            'training': '#C73E1D',
            'testing': '#6A994E',
            'background': '#F5F5F5',
            'grid': '#CCCCCC',
            'pair_line': '#6c6c6c'
        }

    def load_data(self):
        self.logger.info(f"Loading raw data from: {self.raw_csv_path} 🔄")
        self.raw = pd.read_csv(self.raw_csv_path)
        self.logger.info(f"Loading processed data from: {self.processed_csv_path} 🔄")
        self.proc = pd.read_csv(self.processed_csv_path)

        self.logger.info("✅ Data loaded successfully!")
        self.logger.info(f"   📊 Raw shape: {self.raw.shape}")
        self.logger.info(f"   📊 Proc shape: {self.proc.shape}")

        raw_len = len(self.raw)
        proc_len = len(self.proc)
        removed = max(0, raw_len - proc_len)
        retention = (proc_len / raw_len * 100) if raw_len > 0 else 0.0
        removal_rate = (removed / raw_len * 100) if raw_len > 0 else 0.0

        self.stats = {
            'raw_count': raw_len,
            'proc_count': proc_len,
            'removed_count': removed,
            'retention_rate': retention,
            'removal_rate': removal_rate
        }

        self.logger.info("📈 Filtering Statistics:")
        self.logger.info(f"   🔢 Raw: {raw_len:,}")
        self.logger.info(f"   ✅ Proc: {proc_len:,}")
        self.logger.info(f"   🗑️ Removed: {removed:,}")
        self.logger.info(f"   📊 Retention: {retention:.1f}%")

    # ---------- Utility ----------
    def _safe_rng(self, s):
        if len(s) == 0:
            return 1e-9
        return max(float(s.max() - s.min()), 1e-9)

    def get_global_plot_columns(self):
        """
        Columns for 'global' spatial plots (single coordinate system).
        Priority:
          1) CLI explicit
          2) processed.world_x/world_z
          3) processed.laser_x/laser_z
          4) processed.x/z
          5) processed.tracker_x/tracker_z
        """
        if self.explicit_x_col and self.explicit_z_col:
            if self.explicit_x_col in self.proc.columns and self.explicit_z_col in self.proc.columns:
                self.logger.info(f"📐 Using explicit columns for global plots: X='{self.explicit_x_col}', Z='{self.explicit_z_col}'")
                return self.explicit_x_col, self.explicit_z_col
            self.logger.warning("⚠️ Explicit columns not found in processed; falling back to auto.")

        pairs = [
            (PROC_WORLD_X, PROC_WORLD_Z),
            (PROC_LIDAR_X, PROC_LIDAR_Z),
            ("x", "z"),
            (PROC_TRACKER_X, PROC_TRACKER_Z),
        ]
        for xc, zc in pairs:
            if xc in self.proc.columns and zc in self.proc.columns:
                self.logger.info(f"📐 Auto-selected global plot cols: X='{xc}', Z='{zc}'")
                return xc, zc
        self.logger.warning("⚠️ No suitable global coordinate pair found in processed.")
        return None, None

    def find_removed_rows(self):
        """Return subset of raw that are not in proc by timestamp"""
        if 'timestamp' in self.raw.columns and 'timestamp' in self.proc.columns:
            proc_ts = set(self.proc['timestamp'].astype(str))
            mask = ~self.raw['timestamp'].astype(str).isin(proc_ts)
            return self.raw[mask]
        return pd.DataFrame()

    # ---------- Pair-wise helpers ----------
    def has_raw_pairs(self):
        return all(c in self.raw.columns for c in [RAW_TRACKER_X, RAW_TRACKER_Z, RAW_LIDAR_X, RAW_LIDAR_Z])

    def has_proc_pairs(self):
        return all(c in self.proc.columns for c in [PROC_TRACKER_X, PROC_TRACKER_Z, PROC_LIDAR_X, PROC_LIDAR_Z])

    def sample_indices(self, n):
        if n <= 0:
            return np.array([], dtype=int)
        return np.random.permutation(n)[:min(n, self.pair_samples)]

    # ---------- Plots ----------
    def plot_pairs_scatter_with_lines(self, ax, df, tracker_x, tracker_z, lidar_x, lidar_z,
                                      title, col_tracker, col_lidar, show_lines=True):
        """
        Scatter the two sets and draw connection lines between each row's pair.
        """
        if not all(c in df.columns for c in [tracker_x, tracker_z, lidar_x, lidar_z]) or len(df) == 0:
            ax.text(0.5, 0.5, 'Pair columns missing or empty',
                    ha='center', va='center', transform=ax.transAxes)
            ax.set_title(title, fontsize=12, fontweight='bold')
            ax.grid(True, alpha=0.3)
            ax.set_aspect('equal', adjustable='box')
            return

        # Downsample for lines to avoid overplot
        idx = self.sample_indices(len(df))
        df_s = df.iloc[idx] if len(idx) > 0 else df.iloc[[]]

        # Points
        ax.scatter(df[tracker_x], df[tracker_z], s=8, c=col_tracker, alpha=0.7, edgecolors='none', label='Tracker')
        ax.scatter(df[lidar_x], df[lidar_z], s=8, c=col_lidar, alpha=0.7, edgecolors='none', label='Lidar/Measurement')

        # Lines
        if show_lines and len(df_s) > 0:
            for _, r in df_s.iterrows():
                ax.plot([r[tracker_x], r[lidar_x]], [r[tracker_z], r[lidar_z]],
                        color=self.colors['pair_line'], alpha=0.25, linewidth=0.6)

        # Stats: mean/median offset
        dx = (df[lidar_x] - df[tracker_x]).to_numpy()
        dz = (df[lidar_z] - df[tracker_z]).to_numpy()
        d = np.hypot(dx, dz)
        stats_text = (
            f'Pairs: {len(df):,}\n'
            f'Δx mean/med: {np.mean(dx):.3f}/{np.median(dx):.3f}\n'
            f'Δz mean/med: {np.mean(dz):.3f}/{np.median(dz):.3f}\n'
            f'RMSE: {np.sqrt(np.mean(d**2)):.3f}'
        )
        ax.text(0.02, 0.98, stats_text, transform=ax.transAxes, fontsize=9,
                va='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.85))

        ax.set_title(title, fontsize=12, fontweight='bold')
        ax.set_xlabel('X [m]', fontsize=10)
        ax.set_ylabel('Z [m]', fontsize=10)
        ax.legend(loc='upper right', fontsize=9)
        ax.grid(True, alpha=0.3)
        ax.set_aspect('equal', adjustable='box')

    def plot_pairs_error_hist(self, ax, df, tracker_x, tracker_z, lidar_x, lidar_z, title):
        if not all(c in df.columns for c in [tracker_x, tracker_z, lidar_x, lidar_z]) or len(df) == 0:
            ax.text(0.5, 0.5, 'Pair columns missing or empty',
                    ha='center', va='center', transform=ax.transAxes)
            ax.set_title(title, fontsize=12, fontweight='bold')
            ax.grid(True, alpha=0.3)
            return

        dx = (df[lidar_x] - df[tracker_x]).to_numpy()
        dz = (df[lidar_z] - df[tracker_z]).to_numpy()
        d = np.hypot(dx, dz)

        ax.hist(d, bins=50, color=self.colors['filtered_data'], alpha=0.8, edgecolor='black')
        ax.set_title(title, fontsize=12, fontweight='bold')
        ax.set_xlabel('Pair distance error [m]', fontsize=10)
        ax.set_ylabel('Count', fontsize=10)
        ax.grid(True, alpha=0.3)

        ax.text(0.98, 0.95,
                f'n={len(d):,}\nmean={np.mean(d):.3f}\nmed={np.median(d):.3f}\n95%={np.percentile(d,95):.3f}',
                ha='right', va='top', transform=ax.transAxes,
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.85), fontsize=9)

    def create_pairwise_visualizations(self, output_dir):
        """
        Make pair-wise plots:
        - Raw: (x,z) vs (distance_2,distance_3)
        - Proc: (tracker_x,tracker_z) vs (laser_x,laser_z)
        """
        os.makedirs(output_dir, exist_ok=True)
        np.random.seed(42)

        # Figure 1: Raw pair overlay + error histogram
        fig1, axes1 = plt.subplots(1, 2, figsize=(16, 7))
        self.plot_pairs_scatter_with_lines(
            axes1[0], self.raw,
            RAW_TRACKER_X, RAW_TRACKER_Z, RAW_LIDAR_X, RAW_LIDAR_Z,
            title='RAW pairs: Tracker (x,z) vs Lidar (distance_2,distance_3)',
            col_tracker=self.colors['raw_tracker'],
            col_lidar=self.colors['raw_lidar'],
            show_lines=True
        )
        self.plot_pairs_error_hist(
            axes1[1], self.raw,
            RAW_TRACKER_X, RAW_TRACKER_Z, RAW_LIDAR_X, RAW_LIDAR_Z,
            title='RAW pair distance error'
        )
        plt.tight_layout()
        out1 = os.path.join(output_dir, "raw_pairwise_overlay.png")
        fig1.savefig(out1, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close(fig1)

        # Figure 2: Processed pair overlay + error histogram
        fig2, axes2 = plt.subplots(1, 2, figsize=(16, 7))
        self.plot_pairs_scatter_with_lines(
            axes2[0], self.proc,
            PROC_TRACKER_X, PROC_TRACKER_Z, PROC_LIDAR_X, PROC_LIDAR_Z,
            title='PROCESSED pairs: Tracker (tracker_x,tracker_z) vs Lidar (laser_x,laser_z)',
            col_tracker=self.colors['proc_tracker'],
            col_lidar=self.colors['proc_lidar'],
            show_lines=True
        )
        self.plot_pairs_error_hist(
            axes2[1], self.proc,
            PROC_TRACKER_X, PROC_TRACKER_Z, PROC_LIDAR_X, PROC_LIDAR_Z,
            title='PROCESSED pair distance error'
        )
        plt.tight_layout()
        out2 = os.path.join(output_dir, "processed_pairwise_overlay.png")
        fig2.savefig(out2, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close(fig2)

        return {'raw_pairwise': out1, 'processed_pairwise': out2}

    def create_global_and_overlay_plots(self, output_dir):
        """
        - Global processed distribution using chosen single coordinate system
        - Overlay removed vs retained (based on timestamp) in that same system
        """
        os.makedirs(output_dir, exist_ok=True)
        x_col, z_col = self.get_global_plot_columns()
        if not x_col or not z_col:
            self.logger.warning("⚠️ Skipping global/overlay plots: no global coordinate columns found.")
            return {}

        # Train/test split plot (reused logic)
        plots = {}
        path_tt = self._train_test_split(self.proc, x_col, z_col, output_dir)
        if path_tt:
            plots['train_test_split'] = path_tt

        # Overlay removed vs retained
        fig, ax = plt.subplots(1, 1, figsize=(8, 7))

        if self.overlay_raw and x_col in self.raw.columns and z_col in self.raw.columns and len(self.raw) > 0:
            ax.scatter(self.raw[x_col], self.raw[z_col], s=4, c=self.colors['raw_bg'], alpha=0.25, edgecolors='none',
                       label=f'Raw background ({len(self.raw):,})')

        removed = self.find_removed_rows()
        if len(removed) > 0 and x_col in removed.columns and z_col in removed.columns:
            ax.scatter(removed[x_col], removed[z_col], s=6, c=self.colors['removed_data'], alpha=0.6, edgecolors='none',
                       label=f'Removed ({len(removed):,})')

        if len(self.proc) > 0:
            ax.scatter(self.proc[x_col], self.proc[z_col], s=6, c=self.colors['filtered_data'], alpha=0.8, edgecolors='none',
                       label=f'Retained ({len(self.proc):,})')

        ax.set_title('Removed vs Retained (in selected coordinate system)', fontsize=12, fontweight='bold')
        ax.set_xlabel('X [m]', fontsize=10)
        ax.set_ylabel('Z [m]', fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.set_aspect('equal', adjustable='box')
        ax.legend(fontsize=9, loc='upper right')

        plt.tight_layout()
        out_overlay = os.path.join(output_dir, "removed_vs_retained_overlay.png")
        plt.savefig(out_overlay, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        plots['removed_vs_retained'] = out_overlay
        return plots

    def _train_test_split(self, df, x_col, z_col, output_dir):
        if len(df) == 0:
            return None
        np.random.seed(42)
        n = len(df)
        idx = np.random.permutation(n)
        n_train = int(0.8 * n)
        train = df.iloc[idx[:n_train]]
        test = df.iloc[idx[n_train:]]

        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('Data Distribution and Train/Test Split Analysis',
                     fontsize=20, fontweight='bold', y=0.95)

        # All
        axes[0, 0].scatter(df[x_col], df[z_col], s=8, c='#2E86AB', alpha=0.6, edgecolors='none')
        axes[0, 0].set_title(f'All ({len(df):,})', fontsize=14, fontweight='bold', color='#2E86AB')

        # Train
        axes[0, 1].scatter(train[x_col], train[z_col], s=8, c=self.colors['training'], alpha=0.6, edgecolors='none')
        axes[0, 1].set_title(f'Training ({len(train):,})', fontsize=14, fontweight='bold', color=self.colors['training'])

        # Test
        axes[1, 0].scatter(test[x_col], test[z_col], s=8, c=self.colors['testing'], alpha=0.6, edgecolors='none')
        axes[1, 0].set_title(f'Test ({len(test):,})', fontsize=14, fontweight='bold', color=self.colors['testing'])

        # Combined
        axes[1, 1].scatter(train[x_col], train[z_col], s=8, c=self.colors['training'], alpha=0.6, edgecolors='none', label='Train')
        axes[1, 1].scatter(test[x_col], test[z_col], s=8, c=self.colors['testing'], alpha=0.6, edgecolors='none', label='Test')
        axes[1, 1].legend(loc='upper right', fontsize=10)
        axes[1, 1].set_title('Train/Test Split', fontsize=14, fontweight='bold')

        # Axis labels, grids, aspect
        for ax in axes.flat:
            ax.set_xlabel('X [m]', fontsize=12)
            ax.set_ylabel('Z [m]', fontsize=12)
            ax.grid(True, alpha=0.3, color=self.colors['grid'])
            ax.set_aspect('equal', adjustable='box')

        # Unified limits
        all_x, all_z = df[x_col], df[z_col]
        xm = max((all_x.max() - all_x.min()) * 0.05, 1e-9)
        zm = max((all_z.max() - all_z.min()) * 0.05, 1e-9)
        xmin, xmax = all_x.min() - xm, all_x.max() + xm
        zmin, zmax = all_z.min() - zm, all_z.max() + zm
        for ax in axes.flat:
            ax.set_xlim(xmin, xmax)
            ax.set_ylim(zmin, zmax)

        plt.tight_layout()
        out = os.path.join(output_dir, "train_test_split_distribution.png")
        plt.savefig(out, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        return out

    def create_density_heatmap(self, output_dir):
        x_col, z_col = self.get_global_plot_columns()
        if not x_col or not z_col or len(self.proc) == 0:
            return None
        fig, ax = plt.subplots(1, 1, figsize=(8, 7))
        x_data = self.proc[x_col]
        z_data = self.proc[z_col]
        x_range = float(x_data.max() - x_data.min())
        z_range = float(z_data.max() - z_data.min())
        x_bins = int(np.clip(max(10, x_range * 100), 10, 80))
        z_bins = int(np.clip(max(10, z_range * 100), 10, 80))
        heatmap, xedges, yedges = np.histogram2d(x_data, z_data, bins=[x_bins, z_bins])
        extent = [xedges[0], xedges[-1], yedges[0], yedges[-1]]
        im = ax.imshow(heatmap.T, extent=extent, origin='lower',
                       cmap='viridis', alpha=0.9, aspect='equal')
        cbar = plt.colorbar(im, ax=ax, shrink=0.8)
        cbar.set_label('Point Density', fontsize=9)
        ax.set_title('Spatial Density Heatmap (Processed)', fontsize=12, fontweight='bold')
        ax.set_xlabel('X [m]')
        ax.set_ylabel('Z [m]')
        ax.grid(True, alpha=0.3)
        out = os.path.join(output_dir, "processed_density_heatmap.png")
        plt.tight_layout()
        plt.savefig(out, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        return out

    def create_temporal_hist(self, output_dir):
        fig, ax = plt.subplots(1, 1, figsize=(10, 4))
        ok = 'timestamp' in self.raw.columns and 'timestamp' in self.proc.columns \
             and len(self.raw) > 0 and len(self.proc) > 0
        if not ok:
            ax.text(0.5, 0.5, 'No timestamp data available',
                    ha='center', va='center', transform=ax.transAxes)
            ax.set_title('Temporal Filtering Analysis', fontsize=12, fontweight='bold')
            ax.grid(True, alpha=0.3)
        else:
            raw_times = self.raw['timestamp'] - self.raw['timestamp'].min()
            proc_times = self.proc['timestamp'] - self.proc['timestamp'].min()
            max_time = float(max(raw_times.max(), proc_times.max()))
            if max_time <= 0:
                max_time = 1.0
            bins = np.linspace(0, max_time, 50)
            raw_counts, _ = np.histogram(raw_times, bins)
            proc_counts, _ = np.histogram(proc_times, bins)
            centers = (bins[:-1] + bins[1:]) / 2
            width = bins[1] - bins[0]
            ax.bar(centers, raw_counts, width=width * 0.8, alpha=0.6,
                   color=self.colors['raw_tracker'], label='Raw')
            ax.bar(centers, proc_counts, width=width * 0.6, alpha=0.8,
                   color=self.colors['filtered_data'], label='Processed')
            ax.set_title('Temporal Filtering Analysis', fontsize=12, fontweight='bold')
            ax.set_xlabel('Time [s]')
            ax.set_ylabel('Count')
            ax.legend()
            ax.grid(True, alpha=0.3)
        out = os.path.join(output_dir, "temporal_histogram.png")
        plt.tight_layout()
        plt.savefig(out, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        return out

    def create_summary_txt(self, output_dir, artifacts):
        path = os.path.join(output_dir, "analysis_summary.txt")
        with open(path, 'w', encoding='utf-8') as f:
            f.write("📊 DATA FILTERING VISUALIZATION SUMMARY\n")
            f.write("=" * 60 + "\n\n")
            f.write(f"🕒 Analysis Time: {datetime.now().isoformat()}\n")
            f.write(f"📁 Raw: {self.raw_csv_path}\n")
            f.write(f"📁 Processed: {self.processed_csv_path}\n")
            f.write(f"📂 Output: {output_dir}\n\n")
            f.write("📈 Filtering Statistics:\n")
            f.write("-" * 30 + "\n")
            f.write(f"🔢 Raw Points: {self.stats['raw_count']:,}\n")
            f.write(f"✅ Proc Points: {self.stats['proc_count']:,}\n")
            f.write(f"🗑️ Removed: {self.stats['removed_count']:,}\n")
            f.write(f"📊 Retention: {self.stats['retention_rate']:.1f}%\n")
            f.write(f"📊 Removal: {self.stats['removal_rate']:.1f}%\n\n")

            def rng(df, cols):
                if all(c in df.columns for c in cols) and len(df) > 0:
                    x, z = df[cols[0]], df[cols[1]]
                    return float(x.max() - x.min()), float(z.max() - z.min())
                return (float('nan'), float('nan'))

            # Ranges for pair systems
            rx_rng = rng(self.raw, [RAW_TRACKER_X, RAW_TRACKER_Z])
            rl_rng = rng(self.raw, [RAW_LIDAR_X, RAW_LIDAR_Z])
            px_rng = rng(self.proc, [PROC_TRACKER_X, PROC_TRACKER_Z])
            pl_rng = rng(self.proc, [PROC_LIDAR_X, PROC_LIDAR_Z])

            f.write("Coordinate Ranges (X/Z):\n")
            f.write(f"  RAW Tracker (x,z): Δx={rx_rng[0]:.3f}, Δz={rx_rng[1]:.3f}\n")
            f.write(f"  RAW Lidar (distance_2, distance_3): Δx={rl_rng[0]:.3f}, Δz={rl_rng[1]:.3f}\n")
            f.write(f"  PROC Tracker (tracker_x, tracker_z): Δx={px_rng[0]:.3f}, Δz={px_rng[1]:.3f}\n")
            f.write(f"  PROC Lidar (laser_x, laser_z): Δx={pl_rng[0]:.3f}, Δz={pl_rng[1]:.3f}\n\n")

            f.write("Generated Artifacts:\n")
            for k, v in artifacts.items():
                f.write(f"  - {k}: {os.path.basename(v)}\n")

        return path

    def generate_all_visualizations(self, output_dir="visualization_output"):
        self.logger.info("🚀 Generating visualizations...")
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir = os.path.join(output_dir, f"filtering_analysis_{ts}")
        os.makedirs(out_dir, exist_ok=True)

        artifacts = {}

        # Pair-wise plots for raw and processed
        pair_artifacts = self.create_pairwise_visualizations(out_dir)
        artifacts.update(pair_artifacts)

        # Global distributions and removed/retained overlay
        overlay_artifacts = self.create_global_and_overlay_plots(out_dir)
        artifacts.update(overlay_artifacts)

        # Density heatmap on selected system
        heat = self.create_density_heatmap(out_dir)
        if heat:
            artifacts['density_heatmap'] = heat

        # Temporal histogram
        temp = self.create_temporal_hist(out_dir)
        if temp:
            artifacts['temporal_histogram'] = temp

        # Summary
        summary = self.create_summary_txt(out_dir, artifacts)
        artifacts['summary'] = summary

        self.logger.info("🎉 All visualizations generated!")
        self.logger.info(f"📂 Output directory: {out_dir}")
        return artifacts


def main():
    parser = argparse.ArgumentParser(description="Data Filtering Visualization Tool (pair-wise aware) 📈")
    parser.add_argument("raw_csv", help="Path to raw CSV (has: timestamp,distance_2,distance_3,x,y,z,...)")
    parser.add_argument("processed_csv", help="Path to processed CSV (has: timestamp,laser_x,laser_z,tracker_x,tracker_z,...)")
    parser.add_argument("-o", "--output", default="visualization_output", help="Output directory")
    parser.add_argument("--x-col", default=None, help="Global plot X (default: prefer world_x, else laser_x)")
    parser.add_argument("--z-col", default=None, help="Global plot Z (default: prefer world_z, else laser_z)")
    parser.add_argument("--overlay-raw", action="store_true", help="Overlay raw points in removed/retained plot")
    parser.add_argument("--pair-samples", type=int, default=5000, help="Max number of pair lines drawn")
    args = parser.parse_args()

    if not os.path.exists(args.raw_csv):
        print(f"❌ Error: Raw CSV file not found: {args.raw_csv}")
        return 1
    if not os.path.exists(args.processed_csv):
        print(f"❌ Error: Processed CSV file not found: {args.processed_csv}")
        return 1

    try:
        viz = DataFilteringVisualizer(
            args.raw_csv, args.processed_csv,
            x_col=args.x_col, z_col=args.z_col,
            overlay_raw=args.overlay_raw,
            pair_samples=args.pair_samples
        )
        arts = viz.generate_all_visualizations(args.output)
        print("\n🎊 Visualization Summary:")
        out_dir = os.path.dirname(list(arts.values())[0]) if arts else args.output
        print(f"📂 Output Directory: {out_dir}")
        for k, v in arts.items():
            if k != 'summary':
                print(f"🎨 {k}: {os.path.basename(v)}")
        print("✨ Ready for publication!")
        return 0
    except Exception as e:
        print(f"❌ Visualization failed: {e}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())