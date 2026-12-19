#!/usr/bin/env python3

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import argparse
import os
import sys
from datetime import datetime
import json

PROFILES = {
    # 传统口径：LiDAR 20 Hz，NDT 10 Hz（纯 ndt_scan_matcher 输出）
    'ndt_20_10': {
        'title_suffix': 'NDT (10 Hz) on LiDAR 20 Hz',
        't4_label': 'NDT',
        'thresholds': {
            'total_p99': 100.0,
            'render_mean': 50.0,
            'pipeline_std': 30.0,
            'ndt_p95': 20.0,
        }
    },
    # 你的当前口径：LiDAR 20 Hz，EKF/VKS 40 Hz（测量更新多为 20 Hz）
    'ekf_20_40': {
        'title_suffix': 'EKF/VKS (40 Hz) on LiDAR 20 Hz',
        't4_label': 'EKF/VKS',
        'thresholds': {
            'total_p99': 120.0,
            'render_mean': 40.0,
            'pipeline_std': 40.0,
            'ndt_p95': 60.0,  # 允许落在下一个 20 Hz 测量更新点
        }
    }
}


class FSMTimingAnalyzer:
    """
    Analyzer for CARLA→LiDAR→T4 causal timing (T2→T3→T4).
    Supports:
      - Causal CSV (T2_mono_ns/T3_mono_ns/T4_mono_ns)
      - Legacy CSV (T2_ns..T4_ns or precomputed *_Latency_ms)
    Unified metrics:
      - Render_Latency_ms (T2→T3)
      - NDT_Processing_Latency_ms (T3→T4)
      - Total_Pipeline_Latency_ms (T2→T4)
    """

    def __init__(self, csv_file_path, profile='auto',
                 total_p99_threshold=100.0, render_mean_threshold=50.0,
                 pipeline_std_threshold=30.0, ndt_p95_threshold=20.0):
        self.csv_file = csv_file_path
        self.df = None
        self.stats_results = {}
        self.schema = "unknown"  # 'causal' or 'legacy'

        # Profile & thresholds
        self.profile = profile.lower().strip()
        self.t4_label = 'NDT/EKF'  # updated later by profile
        self.thresholds = {
            'total_p99': total_p99_threshold,
            'render_mean': render_mean_threshold,
            'pipeline_std': pipeline_std_threshold,
            'ndt_p95': ndt_p95_threshold
        }

        # Frequency estimation
        self.freq_info = {
            'T3_period_median_ms': None,
            'T3_period_p95_ms': None,
            'T3_est_hz': None,
            'T4_period_median_ms': None,
            'T4_period_p95_ms': None,
            'T4_est_hz': None
        }

        # Create analysis timestamp
        self.analysis_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        # Setup directory structure
        self.setup_directories()

        # Plotting style
        plt.style.use('default')
        sns.set_palette("husl")
        plt.rcParams['figure.figsize'] = (12, 8)
        plt.rcParams['font.size'] = 12
        plt.rcParams['axes.grid'] = True
        plt.rcParams['grid.alpha'] = 0.3
        plt.rcParams['font.family'] = 'sans-serif'

    def setup_directories(self):
        """Setup directory structure for organized output"""
        self.base_dir = os.path.dirname(os.path.abspath(__file__))
        self.results_dir = os.path.join(self.base_dir, "results")
        self.logs_dir = os.path.join(self.base_dir, "logs")
        self.analysis_dir = os.path.join(self.results_dir, f"analysis_{self.analysis_timestamp}")
        for directory in [self.results_dir, self.logs_dir, self.analysis_dir]:
            os.makedirs(directory, exist_ok=True)
        print(f"Analysis output directory: {self.analysis_dir}")

    def _detect_schema(self, cols):
        cols = set(cols)
        if {'T2_mono_ns', 'T3_mono_ns', 'T4_mono_ns'}.issubset(cols):
            return 'causal'
        if {'T2_ns', 'T3_ns', 'T4_ns'}.issubset(cols) or \
           {'Render_Latency_ms', 'NDT_Processing_Latency_ms', 'Total_Pipeline_Latency_ms'}.issubset(cols):
            return 'legacy'
        return 'unknown'

    def _ensure_metrics_from_causal(self):
        # Compute ms if needed
        if 'T2_to_T3_ms' not in self.df.columns and {'T2_mono_ns', 'T3_mono_ns'}.issubset(self.df.columns):
            self.df['T2_to_T3_ms'] = (self.df['T3_mono_ns'] - self.df['T2_mono_ns']) / 1e6
        if 'T3_to_T4_ms' not in self.df.columns and {'T3_mono_ns', 'T4_mono_ns'}.issubset(self.df.columns):
            self.df['T3_to_T4_ms'] = (self.df['T4_mono_ns'] - self.df['T3_mono_ns']) / 1e6
        if 'T2_to_T4_ms' not in self.df.columns and {'T2_mono_ns', 'T4_mono_ns'}.issubset(self.df.columns):
            self.df['T2_to_T4_ms'] = (self.df['T4_mono_ns'] - self.df['T2_mono_ns']) / 1e6

        # Standard metric names
        self.df['Render_Latency_ms'] = self.df['T2_to_T3_ms']
        self.df['NDT_Processing_Latency_ms'] = self.df['T3_to_T4_ms']
        self.df['Total_Pipeline_Latency_ms'] = self.df['T2_to_T4_ms']

        # Strictly monotonic causal chain
        self.df['Sequence_Valid'] = (self.df['T2_mono_ns'] < self.df['T3_mono_ns']) & (self.df['T3_mono_ns'] < self.df['T4_mono_ns'])

    def _ensure_metrics_from_legacy(self):
        have_ms = {'Render_Latency_ms', 'NDT_Processing_Latency_ms', 'Total_Pipeline_Latency_ms'}.issubset(set(self.df.columns))
        if not have_ms and {'T2_ns', 'T3_ns', 'T4_ns'}.issubset(set(self.df.columns)):
            self.df['Render_Latency_ms'] = (self.df['T3_ns'] - self.df['T2_ns']) / 1e6
            self.df['NDT_Processing_Latency_ms'] = (self.df['T4_ns'] - self.df['T3_ns']) / 1e6
            self.df['Total_Pipeline_Latency_ms'] = (self.df['T4_ns'] - self.df['T2_ns']) / 1e6

        if 'Sequence_Valid' not in self.df.columns:
            if {'T2_ns', 'T3_ns', 'T4_ns'}.issubset(set(self.df.columns)):
                self.df['Sequence_Valid'] = (self.df['T2_ns'] < self.df['T3_ns']) & (self.df['T3_ns'] < self.df['T4_ns'])
            else:
                self.df['Sequence_Valid'] = True  # fallback

    def load_and_validate_data(self):
        """Load CSV data, detect schema, derive metrics, and basic validation"""
        try:
            self.df = pd.read_csv(self.csv_file)
            print(f"Loaded {len(self.df)} records from {self.csv_file}")
        except Exception as e:
            print(f"Error loading CSV file: {e}")
            return False

        self.schema = self._detect_schema(self.df.columns)
        if self.schema == 'unknown':
            print("Error: CSV schema not recognized. Expected either causal (T2_mono_ns/T3_mono_ns/T4_mono_ns) "
                  "or legacy (T2_ns/T3_ns/T4_ns or precomputed *_Latency_ms).")
            return False

        if self.schema == 'causal':
            required_cols = ['T2_mono_ns', 'T3_mono_ns', 'T4_mono_ns']
            if not set(required_cols).issubset(set(self.df.columns)):
                print(f"Error: Missing required causal columns: {required_cols}")
                return False
            self._ensure_metrics_from_causal()
        elif self.schema == 'legacy':
            have_ms = {'Render_Latency_ms', 'NDT_Processing_Latency_ms', 'Total_Pipeline_Latency_ms'}.issubset(set(self.df.columns))
            have_ns = {'T2_ns', 'T3_ns', 'T4_ns'}.issubset(set(self.df.columns))
            if not (have_ms or have_ns):
                print("Error: Legacy CSV must contain either *_Latency_ms metrics or T2_ns/T3_ns/T4_ns columns.")
                return False
            self._ensure_metrics_from_legacy()

        # Session ID (optional)
        if 'Session_ID' in self.df.columns and len(self.df) > 0 and not pd.isna(self.df['Session_ID'].iloc[0]):
            self.session_id = str(self.df['Session_ID'].iloc[0])
        else:
            self.session_id = "unknown"

        # Filter invalid sequences
        initial_count = len(self.df)
        self.df = self.df[self.df['Sequence_Valid'] == True].copy()  # noqa: E712
        valid_count = len(self.df)
        print(f"Data validation: {valid_count}/{initial_count} records have valid causal sequence (T2<T3<T4)")

        if valid_count == 0:
            print("Error: No valid records found after sequence filtering")
            return False

        # Sort by time for plotting
        sort_key = 'T2_mono_ns' if 'T2_mono_ns' in self.df.columns else ('T2_ns' if 'T2_ns' in self.df.columns else None)
        if sort_key:
            self.df.sort_values(by=sort_key, inplace=True)
            self.df.reset_index(drop=True, inplace=True)

        return True

    # -----------------------------
    # Frequency estimation and profile
    # -----------------------------
    def _estimate_frequency(self, col_name):
        try:
            vals = self.df[col_name].dropna().values.astype(np.int64)
            vals = np.sort(vals)
            diffs = np.diff(vals)
            diffs_ms = diffs / 1e6
            med = float(np.median(diffs_ms)) if len(diffs_ms) > 0 else None
            p95 = float(np.percentile(diffs_ms, 95)) if len(diffs_ms) > 0 else None
            hz = (1000.0 / med) if (med and med > 0) else None
            return med, p95, hz
        except Exception:
            return None, None, None

    def estimate_frequencies(self):
        t3_med, t3_p95, t3_hz = self._estimate_frequency('T3_mono_ns' if 'T3_mono_ns' in self.df.columns else 'T3_ns')
        t4_med, t4_p95, t4_hz = self._estimate_frequency('T4_mono_ns' if 'T4_mono_ns' in self.df.columns else 'T4_ns')
        self.freq_info.update({
            'T3_period_median_ms': t3_med,
            'T3_period_p95_ms': t3_p95,
            'T3_est_hz': t3_hz,
            'T4_period_median_ms': t4_med,
            'T4_period_p95_ms': t4_p95,
            'T4_est_hz': t4_hz
        })
        print(f"Estimated T3: median≈{t3_med:.2f}ms, p95≈{t3_p95:.2f}ms, ~{t3_hz:.2f} Hz" if t3_med else "Estimated T3: n/a")
        print(f"Estimated T4: median≈{t4_med:.2f}ms, p95≈{t4_p95:.2f}ms, ~{t4_hz:.2f} Hz" if t4_med else "Estimated T4: n/a")

    def _apply_profile(self):
        # If user chose custom, keep thresholds as provided
        if self.profile == 'custom':
            self.t4_label = 'NDT/EKF'
            return

        # If explicit known profile
        if self.profile in PROFILES:
            prof = PROFILES[self.profile]
            self.t4_label = prof['t4_label']
            self.thresholds.update(prof['thresholds'])
            self.profile_title_suffix = prof['title_suffix']
            print(f"Using profile: {self.profile} ({self.profile_title_suffix}) with thresholds: {self.thresholds}")
            return

        # Auto-detect by estimated frequencies
        # Simple rules:
        # - T3 around 50ms (15..70ms) => ~20 Hz
        # - T4 around 25ms (15..40ms) => ~40 Hz -> ekf_20_40
        # - T4 around 100ms (70..140ms) => ~10 Hz -> ndt_20_10
        t3_med = self.freq_info['T3_period_median_ms'] or 0
        t4_med = self.freq_info['T4_period_median_ms'] or 0

        def in_range(v, lo, hi):
            return (v >= lo) and (v <= hi)

        if in_range(t3_med, 15, 70) and in_range(t4_med, 15, 40):
            chosen = 'ekf_20_40'
        elif in_range(t3_med, 15, 70) and in_range(t4_med, 70, 140):
            chosen = 'ndt_20_10'
        else:
            chosen = 'ekf_20_40'  # fallback to your common case

        prof = PROFILES[chosen]
        self.t4_label = prof['t4_label']
        self.thresholds.update(prof['thresholds'])
        self.profile = chosen
        self.profile_title_suffix = prof['title_suffix']
        print(f"Auto-selected profile: {chosen} ({self.profile_title_suffix}) with thresholds: {self.thresholds}")

    # -----------------------------
    # Stats, reporting, plots
    # -----------------------------
    def calculate_statistics(self):
        metrics = ['Render_Latency_ms', 'NDT_Processing_Latency_ms', 'Total_Pipeline_Latency_ms']
        for metric in metrics:
            data = self.df[metric].dropna()
            self.stats_results[metric] = {
                'count': int(len(data)),
                'mean': float(data.mean()),
                'median': float(data.median()),
                'std': float(data.std(ddof=1)) if len(data) > 1 else 0.0,
                'min': float(data.min()),
                'max': float(data.max()),
                'p50': float(data.quantile(0.50)),
                'p90': float(data.quantile(0.90)),
                'p95': float(data.quantile(0.95)),
                'p99': float(data.quantile(0.99)),
                'p99_9': float(data.quantile(0.999))
            }

        # Save statistics to JSON file (with frequency info and profile)
        stats_file = os.path.join(self.analysis_dir, f"statistics_{self.analysis_timestamp}.json")
        with open(stats_file, 'w') as f:
            analysis_metadata = {
                'analysis_timestamp': self.analysis_timestamp,
                'session_id': getattr(self, 'session_id', 'unknown'),
                'source_file': os.path.basename(self.csv_file),
                'total_records': int(len(self.df)),
                'schema': self.schema,
                'analysis_date': datetime.now().isoformat(),
                't4_label': self.t4_label,
                'profile': self.profile,
                'thresholds': self.thresholds,
                'frequency_estimation': self.freq_info
            }
            output = {'metadata': analysis_metadata, 'statistics': self.stats_results}
            json.dump(output, f, indent=2)
        print(f"Statistics saved to: {stats_file}")
        return self.stats_results

    def print_statistics_table(self):
        output_lines = []
        header = "=" * 90
        title_suffix = f" [{self.profile_title_suffix}]" if hasattr(self, 'profile_title_suffix') else ""
        title = f"CAUSAL T2→T3→T4 TIMING ANALYSIS{title_suffix}"
        output_lines.extend(["\n" + header, title, header])

        info_section = [
            f"\nDataset Information:",
            f"  Session ID: {getattr(self, 'session_id', 'unknown')}",
            f"  Analysis Timestamp: {self.analysis_timestamp}",
            f"  Total valid records: {len(self.df)}",
            f"  Source file: {os.path.basename(self.csv_file)}",
            f"  CSV Schema: {self.schema}",
        ]

        # Frequency info
        if self.freq_info['T3_est_hz'] and self.freq_info['T4_est_hz']:
            info_section += [
                f"  Estimated T3: median period {self.freq_info['T3_period_median_ms']:.2f} ms (≈{self.freq_info['T3_est_hz']:.2f} Hz), p95 {self.freq_info['T3_period_p95_ms']:.2f} ms",
                f"  Estimated T4: median period {self.freq_info['T4_period_median_ms']:.2f} ms (≈{self.freq_info['T4_est_hz']:.2f} Hz), p95 {self.freq_info['T4_period_p95_ms']:.2f} ms",
            ]

        output_lines.extend(info_section)

        stats_header = [
            f"\nLatency Statistics (milliseconds):",
            "-" * 90,
            f"{'Metric':<32} {'Mean':>8} {'Median':>8} {'Std':>8} {'P90':>8} {'P95':>8} {'P99':>8} {'Max':>8}",
            "-" * 90
        ]
        output_lines.extend(stats_header)

        pretty_names = {
            'Render_Latency_ms': 'T2→T3 (Render)',
            'NDT_Processing_Latency_ms': f'T3→T4 ({self.t4_label})',
            'Total_Pipeline_Latency_ms': 'T2→T4 (Total)'
        }

        for metric, stats in self.stats_results.items():
            metric_name = pretty_names.get(metric, metric)
            stats_line = (f"{metric_name:<32} "
                          f"{stats['mean']:>8.2f} {stats['median']:>8.2f} {stats['std']:>8.2f} "
                          f"{stats['p90']:>8.2f} {stats['p95']:>8.2f} {stats['p99']:>8.2f} {stats['max']:>8.2f}")
            output_lines.append(stats_line)

        output_lines.append("-" * 90)

        # Print and save
        for line in output_lines:
            print(line)

        report_file = os.path.join(self.analysis_dir, f"analysis_report_{self.analysis_timestamp}.txt")
        with open(report_file, 'w') as f:
            f.write('\n'.join(output_lines))
        print(f"\nAnalysis report saved to: {report_file}")

    def assess_performance_criteria(self):
        s = self.stats_results
        t = self.thresholds
        criteria_lines = [f"\nPerformance Assessment ({self.profile}):", "-" * 60]

        checks = [
            (f"Total Pipeline P99 < {t['total_p99']:.0f}ms", s['Total_Pipeline_Latency_ms']['p99'] < t['total_p99']),
            (f"Render Mean < {t['render_mean']:.0f}ms", s['Render_Latency_ms']['mean'] < t['render_mean']),
            (f"Pipeline Std < {t['pipeline_std']:.0f}ms", s['Total_Pipeline_Latency_ms']['std'] < t['pipeline_std']),
            (f"{self.t4_label} P95 < {t['ndt_p95']:.0f}ms", s['NDT_Processing_Latency_ms']['p95'] < t['ndt_p95']),
        ]

        passed_criteria = sum(1 for _, passed in checks if passed)
        for criterion, passed in checks:
            status = "PASS" if passed else "FAIL"
            criteria_lines.append(f"  {criterion:<40}: {status}")

        overall_line = f"\nOverall Performance: {passed_criteria}/{len(checks)} criteria passed"
        criteria_lines.append(overall_line)

        if passed_criteria == len(checks):
            result = "Result: EXCELLENT - All performance criteria met"
        elif passed_criteria >= len(checks) * 0.75:
            result = "Result: GOOD - Most performance criteria met"
        elif passed_criteria >= len(checks) * 0.5:
            result = "Result: ACCEPTABLE - Some performance issues detected"
        else:
            result = "Result: POOR - Significant performance issues detected"
        criteria_lines.append(result)

        for line in criteria_lines:
            print(line)

        assessment_file = os.path.join(self.analysis_dir, f"performance_assessment_{self.analysis_timestamp}.txt")
        with open(assessment_file, 'w') as f:
            f.write('\n'.join(criteria_lines))
        print(f"Performance assessment saved to: {assessment_file}")

    def create_latency_distribution_plot(self):
        """Create comprehensive latency distribution visualization"""
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        title_suffix = f' [{self.profile_title_suffix}]' if hasattr(self, 'profile_title_suffix') else ''
        fig.suptitle(f'Causal T2→T3→T4 Latency Distribution{title_suffix}', fontsize=16, fontweight='bold')

        metrics = ['Render_Latency_ms', 'NDT_Processing_Latency_ms', 'Total_Pipeline_Latency_ms']
        labels = ['T2→T3 (Render)', f'T3→T4 ({self.t4_label})', 'T2→T4 (Total)']

        # Histogram of Total Pipeline Latency
        ax1 = axes[0, 0]
        data_total = self.df['Total_Pipeline_Latency_ms'].dropna()
        ax1.hist(data_total, bins=50, alpha=0.7, color='skyblue', edgecolor='black')
        ax1.axvline(data_total.mean(), color='red', linestyle='--', linewidth=2, label=f'Mean: {data_total.mean():.2f}ms')
        ax1.axvline(data_total.quantile(0.99), color='orange', linestyle='--', linewidth=2, label=f'P99: {data_total.quantile(0.99):.2f}ms')
        ax1.set_xlabel('Total Pipeline Latency (ms)')
        ax1.set_ylabel('Frequency')
        ax1.set_title('Total Pipeline Latency Distribution')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # Box plot comparing all metrics
        ax2 = axes[0, 1]
        data_for_box = [self.df[metric].dropna() for metric in metrics]
        bp = ax2.boxplot(data_for_box, labels=labels, patch_artist=True)
        colors = ['lightcoral', 'lightblue', 'lightgreen']
        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)
        ax2.set_ylabel('Latency (ms)')
        ax2.set_title('Latency Comparison (Box Plot)')
        ax2.grid(True, alpha=0.3)

        # Time series plot (Total)
        ax3 = axes[1, 0]
        self.df['Record_Index'] = range(len(self.df))
        ax3.plot(self.df['Record_Index'], self.df['Total_Pipeline_Latency_ms'], alpha=0.6, linewidth=1, color='blue', label='Total')
        window_size = max(10, len(self.df) // 50)
        rolling_avg = self.df['Total_Pipeline_Latency_ms'].rolling(window=window_size).mean()
        ax3.plot(self.df['Record_Index'], rolling_avg, color='red', linewidth=2, label=f'Rolling Avg (w={window_size})')
        ax3.set_xlabel('Record Index')
        ax3.set_ylabel('Total Pipeline Latency (ms)')
        ax3.set_title('Latency Over Time (Total)')
        ax3.legend()
        ax3.grid(True, alpha=0.3)

        # Cumulative distribution (Total)
        ax4 = axes[1, 1]
        sorted_data = np.sort(data_total)
        cumulative = np.arange(1, len(sorted_data) + 1) / len(sorted_data) * 100
        ax4.plot(sorted_data, cumulative, linewidth=2, color='green')
        ax4.axvline(self.stats_results['Total_Pipeline_Latency_ms']['p95'], color='orange', linestyle='--', label='P95')
        ax4.axvline(self.stats_results['Total_Pipeline_Latency_ms']['p99'], color='red', linestyle='--', label='P99')
        ax4.set_xlabel('Total Pipeline Latency (ms)')
        ax4.set_ylabel('Cumulative Percentage (%)')
        ax4.set_title('Cumulative Distribution Function (Total)')
        ax4.legend()
        ax4.grid(True, alpha=0.3)

        plt.tight_layout()
        plot_filename = os.path.join(self.analysis_dir, f'latency_distribution_{self.analysis_timestamp}.png')
        plt.savefig(plot_filename, dpi=300, bbox_inches='tight')
        print(f"Latency distribution plot saved: {plot_filename}")
        return fig

    def create_performance_summary_table_plot(self):
        """Create a visual summary table of key performance metrics"""
        fig, ax = plt.subplots(figsize=(14, 8))
        ax.axis('tight')
        ax.axis('off')

        table_data = []
        headers = ['Metric', 'Mean (ms)', 'P50 (ms)', 'P90 (ms)', 'P95 (ms)', 'P99 (ms)', 'Max (ms)', 'Assessment']

        def assess(metric_name, stats):
            # simple rubric aligned with profile thresholds
            if 'Total' in metric_name:
                return 'Excellent' if stats['p99'] < self.thresholds['total_p99'] * 0.7 else \
                       'Good' if stats['p99'] < self.thresholds['total_p99'] else 'Needs Improvement'
            if 'Render' in metric_name:
                return 'Excellent' if stats['mean'] < self.thresholds['render_mean'] * 0.6 else \
                       'Good' if stats['mean'] < self.thresholds['render_mean'] else 'Needs Improvement'
            # T3→T4
            return 'Excellent' if stats['p95'] < self.thresholds['ndt_p95'] * 0.7 else \
                   'Good' if stats['p95'] < self.thresholds['ndt_p95'] else 'Needs Improvement'

        pretty_names = {
            'Render_Latency_ms': 'T2→T3 (Render)',
            'NDT_Processing_Latency_ms': f'T3→T4 ({self.t4_label})',
            'Total_Pipeline_Latency_ms': 'T2→T4 (Total)'
        }

        for metric, stats in self.stats_results.items():
            metric_name = pretty_names.get(metric, metric)
            table_data.append([
                metric_name,
                f"{stats['mean']:.2f}",
                f"{stats['p50']:.2f}",
                f"{stats['p90']:.2f}",
                f"{stats['p95']:.2f}",
                f"{stats['p99']:.2f}",
                f"{stats['max']:.2f}",
                assess(metric_name, stats)
            ])

        table = ax.table(cellText=table_data, colLabels=headers, cellLoc='center', loc='center', bbox=[0, 0, 1, 1])
        table.auto_set_font_size(False)
        table.set_fontsize(11)
        table.scale(1, 2.5)

        # Color code assessment column
        for i in range(len(table_data)):
            assessment = table_data[i][-1]
            if assessment == 'Excellent':
                table[(i + 1, 7)].set_facecolor('#90EE90')
            elif assessment == 'Good':
                table[(i + 1, 7)].set_facecolor('#FFE4B5')
            else:
                table[(i + 1, 7)].set_facecolor('#FFB6C1')

        # Header styling
        for j in range(len(headers)):
            table[(0, j)].set_facecolor('#4CAF50')
            table[(0, j)].set_text_props(weight='bold', color='white')

        subtitle = f'Session: {getattr(self, "session_id", "unknown")} | Analysis: {self.analysis_timestamp} | Records: {len(self.df)} | Schema: {self.schema} | Profile: {self.profile}'
        plt.figtext(0.5, 0.02, subtitle, ha='center', fontsize=10, style='italic')
        plt.title(f'Causal Timing Performance Summary (T2→T3→T4) [{self.t4_label}]', fontsize=16, fontweight='bold', pad=20)

        table_filename = os.path.join(self.analysis_dir, f'performance_summary_{self.analysis_timestamp}.png')
        plt.savefig(table_filename, dpi=300, bbox_inches='tight')
        print(f"Performance summary table saved: {table_filename}")
        return fig
    # 在类 FSMTimingAnalyzer 内新增
    def export_r2v_csv(self, filename=None):
        """
        导出供 B 分析器使用的 R2V CSV，只有一列：
        - r2v_total_latency_ms
        数据来源：已验证且排序后的 self.df['Total_Pipeline_Latency_ms']
        """
        if 'Total_Pipeline_Latency_ms' not in self.df.columns:
            print("Error: Total_Pipeline_Latency_ms not found; cannot export R2V CSV.")
            return None
        if filename is None:
            filename = os.path.join(self.analysis_dir, f"r2v_latency_{self.analysis_timestamp}.csv")

        out = pd.DataFrame({
            'r2v_total_latency_ms': self.df['Total_Pipeline_Latency_ms'].astype(float).values
        })
        out.to_csv(filename, index=False)
        print(f"R2V CSV exported: {filename}")
        return filename
    def create_analysis_index(self):
        """Create an index file listing all generated outputs"""
        index_content = f"""# Causal T2→T3→T4 Timing Analysis Results

## Analysis Information
- Analysis Timestamp: {self.analysis_timestamp}
- Session ID: {getattr(self, 'session_id', 'unknown')}
- Source Data File: {os.path.basename(self.csv_file)}
- CSV Schema: {self.schema}
- Profile: {self.profile}
- T4 Label: {self.t4_label}
- Total Records Analyzed: {len(self.df)}
- Analysis Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

## Estimated Frequencies
- T3 median period: {self.freq_info['T3_period_median_ms']:.2f} ms (≈{self.freq_info['T3_est_hz']:.2f} Hz), p95: {self.freq_info['T3_period_p95_ms']:.2f} ms
- T4 median period: {self.freq_info['T4_period_median_ms']:.2f} ms (≈{self.freq_info['T4_est_hz']:.2f} Hz), p95: {self.freq_info['T4_period_p95_ms']:.2f} ms

## Generated Files

### Statistical Analysis
- statistics_{self.analysis_timestamp}.json
- analysis_report_{self.analysis_timestamp}.txt
- performance_assessment_{self.analysis_timestamp}.txt

### Visualizations
- latency_distribution_{self.analysis_timestamp}.png
- performance_summary_{self.analysis_timestamp}.png

### Key Performance Indicators
- Total Pipeline Latency P99: {self.stats_results['Total_Pipeline_Latency_ms']['p99']:.2f} ms
- Render Latency Mean: {self.stats_results['Render_Latency_ms']['mean']:.2f} ms
- {self.t4_label} Latency P95: {self.stats_results['NDT_Processing_Latency_ms']['p95']:.2f} ms
- Pipeline Latency Std: {self.stats_results['Total_Pipeline_Latency_ms']['std']:.2f} ms
"""
        index_file = os.path.join(self.analysis_dir, "README.md")
        with open(index_file, 'w') as f:
            f.write(index_content)
        print(f"Analysis index created: {index_file}")

    def run_complete_analysis(self):
        print("Starting Causal T2→T3→T4 Timing Analysis...")
        print(f"Output directory: {self.analysis_dir}")

        if not self.load_and_validate_data():
            return False

        # Estimate frequencies and choose profile/thresholds
        self.estimate_frequencies()
        self._apply_profile()

        self.calculate_statistics()
        self.print_statistics_table()
        self.assess_performance_criteria()

        print(f"\nGenerating visualizations...")
        self.create_latency_distribution_plot()
        self.create_performance_summary_table_plot()

        print(f"\nCreating analysis index...")
        self.create_analysis_index()

        print(f"\nAnalysis complete!")
        print(f"All results saved to: {self.analysis_dir}")
        self.export_r2v_csv()
        return True


def main():
    parser = argparse.ArgumentParser(description='Analyze causal timing data (CARLA set_transform → LiDAR → T4)')
    parser.add_argument('csv_file', help='Path to the timing log CSV file')
    parser.add_argument('--show-plots', action='store_true', help='Display plots after generation')

    # Profiles
    parser.add_argument('--profile', type=str, default='auto',
                        choices=['auto', 'ekf_20_40', 'ndt_20_10', 'custom'],
                        help='Select assessment profile (auto-detect by default)')

    # Custom thresholds (only used when --profile custom, or to override after auto/explicit profile if desired)
    parser.add_argument('--total-p99', type=float, default=100.0, help='Threshold for Total Pipeline P99 (ms)')
    parser.add_argument('--render-mean', type=float, default=50.0, help='Threshold for Render Mean (ms)')
    parser.add_argument('--pipeline-std', type=float, default=30.0, help='Threshold for Total Pipeline Std (ms)')
    parser.add_argument('--ndt-p95', type=float, default=20.0, help=f"Threshold for T3→T4 P95 (label depends on profile)")

    args = parser.parse_args()

    if not os.path.exists(args.csv_file):
        print(f"Error: File {args.csv_file} not found")
        sys.exit(1)

    analyzer = FSMTimingAnalyzer(
        args.csv_file,
        profile=args.profile,
        total_p99_threshold=args.total_p99,
        render_mean_threshold=args.render_mean,
        pipeline_std_threshold=args.pipeline_std,
        ndt_p95_threshold=args.ndt_p95
    )

    success = analyzer.run_complete_analysis()

    if success and args.show_plots:
        plt.show()

    sys.exit(0 if success else 1)


if __name__ == '__main__':
    main()