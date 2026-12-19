#!/usr/bin/env python3
# latency_log_recorder_node.py (enhanced for R2V three-part latency)

import rclpy
from rclpy.node import Node
import time
import csv
import os
import datetime
import yaml
import threading
from collections import deque

from builtin_interfaces.msg import Time as RosTime
from std_msgs.msg import Header
from sensor_msgs.msg import TimeReference, PointCloud2
from geometry_msgs.msg import PoseWithCovarianceStamped, PoseStamped
from nav_msgs.msg import Odometry
from rclpy.qos import qos_profile_sensor_data

# 可选：Autoware.Auto 车辆状态（作为 T4）
try:
    from autoware_auto_vehicle_msgs.msg import VehicleKinematicState
    HAS_VKS = True
except Exception:
    HAS_VKS = False


def to_ns(stamp: RosTime) -> int:
    return int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)


def normalize_msg_type(name: str) -> str:
    if not name:
        return ''
    s = name.strip().lower()
    for ch in ['/', '\\', ' ']:
        s = s.replace(ch, '')
    s = s.replace('_', '')
    aliases = {
        'odometry': 'odometry',
        'navmsgodometry': 'odometry',
        'posewithcovariancestamped': 'posewithcovariancestamped',
        'geometrymsgsposewithcovariancestamped': 'posewithcovariancestamped',
        'posestamped': 'posestamped',
        'geometrymsgsposestamped': 'posestamped',
        'vehiclekinematicstate': 'vehiclekinematicstate',
        'autowareautovehiclemsgsvehiclekinematicstate': 'vehiclekinematicstate',
    }
    return aliases.get(s, s)


class LatencyLogRecorderNode(Node):
    """
    记录并配对 R2V 三段式延迟：
      - τ_G:   /fsm_sandbox/timing/r2v_ingest            (corr:<id>)
      - τ_wt:  /fsm_sandbox/timing/r2v_write_tail        (corr:<id>;target_frame:<f>?)
      - τ_fs:  /fsm_sandbox/timing/carla_frame_start     (carla_frame:<f>)
      - τ_SENSE: LiDAR PointCloud2 回调到达的单调时间
    计算并输出：
      ΔT_ingest = τ_wt − τ_G
      ΔT_adv    = τ_fs − τ_wt
      ΔT_sense  = τ_SENSE − τ_fs
      ΔT_R2V    = τ_SENSE − τ_G（闭合检查）
    """

    def __init__(self, config_file: str = "config.yaml"):
        super().__init__('latency_log_recorder_node')

        self.data_lock = threading.Lock()
        self.load_config(config_file)

        # 队列/索引
        self.ingest_q = deque(maxlen=self.queue_max_len)      # {corr, tau_g}
        self.write_tail_q = deque(maxlen=self.queue_max_len)  # {corr, tau_wt, target_frame_hint?}
        self.frame_start_q = deque(maxlen=self.queue_max_len) # {frame, tau_fs}

        # 为了快速查找，也维护按时间有序的deque即可
        self.lidar_arrivals = deque(maxlen=self.queue_max_len)  # 可选保留

        # 计数
        self.seq_counter = 0
        self.counts = {
            'ingest': 0,
            'write_tail': 0,
            'frame_start': 0,
            'lidar': 0,
            'paired': 0
        }

        self.setup_csv_logging()
        self.create_subscriptions()

        self.stats_timer = self.create_timer(self.stats_report_interval_s, self.report_statistics)
        self.cleanup_timer = self.create_timer(5.0, self.cleanup_old_entries)

        self.get_logger().info("R2V three-part latency recorder started (monotonic clock).")
        self.get_logger().info(f"配置文件: {os.path.abspath(config_file)}")

    def load_config(self, config_file: str):
        # 默认
        self.timing_ingest_topic = "/fsm_sandbox/timing/r2v_ingest"
        self.timing_write_tail_topic = "/fsm_sandbox/timing/r2v_write_tail"
        self.frame_start_topic = "/fsm_sandbox/timing/carla_frame_start"
        self.lidar_topic = "/sensing/lidar/concatenated/pointcloud"
        self.ndt_topic = "/localization/pose_estimator/pose_with_covariance"
        self.ndt_msg_type = "PoseWithCovarianceStamped"

        self.render_max_ns = 200_000_000    # T2->T3窗口（保留）
        self.ndt_max_ns = 200_000_000       # T3->T4窗口（保留）
        self.fs_match_window_ns = 500_000_000   # fs匹配窗口（wt之后0.5s内）
        self.sense_match_window_ns = 200_000_000 # sense匹配窗口（fs之后0.2s内）
        self.cleanup_threshold_ns = 60_000_000_000
        self.stats_report_interval_s = 5.0
        self.queue_max_len = 4000

        try:
            with open(config_file, 'r') as f:
                cfg = yaml.safe_load(f) or {}
            exp = cfg.get('experiment', {})
            topics = exp.get('topics', {})
            params = exp.get('parameters', {})

            self.timing_ingest_topic = topics.get('timing_ingest', self.timing_ingest_topic)
            self.timing_write_tail_topic = topics.get('timing_write_tail', self.timing_write_tail_topic)
            self.frame_start_topic = topics.get('frame_start', self.frame_start_topic)
            self.lidar_topic = topics.get('lidar_input', self.lidar_topic)
            self.ndt_topic = topics.get('ndt_output', self.ndt_topic)
            self.ndt_msg_type = topics.get('ndt_msg_type', self.ndt_msg_type)

            self.render_max_ns = int(params.get('render_max_ns', self.render_max_ns))
            self.ndt_max_ns = int(params.get('ndt_max_ns', self.ndt_max_ns))
            self.fs_match_window_ns = int(params.get('fs_match_window_ns', self.fs_match_window_ns))
            self.sense_match_window_ns = int(params.get('sense_match_window_ns', self.sense_match_window_ns))
            self.cleanup_threshold_ns = int(params.get('cleanup_threshold_ns', self.cleanup_threshold_ns))
            self.stats_report_interval_s = float(params.get('stats_report_interval_s', self.stats_report_interval_s))
            self.queue_max_len = int(params.get('queue_max_len', self.queue_max_len))
        except Exception as e:
            self.get_logger().warn(f"加载配置失败，使用默认配置: {e}")

        self.ndt_msg_type_norm = normalize_msg_type(self.ndt_msg_type)

    def create_subscriptions(self):
        # 写入侧两类事件
        self.sub_ingest = self.create_subscription(TimeReference, self.timing_ingest_topic, self.cb_ingest, 50)
        self.sub_write_tail = self.create_subscription(TimeReference, self.timing_write_tail_topic, self.cb_write_tail, 50)

        # 帧边界
        self.sub_frame_start = self.create_subscription(TimeReference, self.frame_start_topic, self.cb_frame_start, 200)

        # LiDAR
        self.lidar_sub = self.create_subscription(PointCloud2, self.lidar_topic, self.lidar_callback, qos_profile_sensor_data)

        # T4（保留原有，可继续记录端到端指标）
        t = self.ndt_msg_type_norm
        if t == 'odometry':
            self.t4_sub = self.create_subscription(Odometry, self.ndt_topic, self.t4_callback_odometry, 10)
        elif t == 'posewithcovariancestamped':
            self.t4_sub = self.create_subscription(PoseWithCovarianceStamped, self.ndt_topic, self.t4_callback_pwcs, 10)
        elif t == 'posestamped':
            self.t4_sub = self.create_subscription(PoseStamped, self.ndt_topic, self.t4_callback_ps, 10)
        elif t == 'vehiclekinematicstate':
            if not HAS_VKS:
                self.get_logger().error("缺少 autoware_auto_vehicle_msgs 包，无法订阅 VehicleKinematicState")
            else:
                self.t4_sub = self.create_subscription(VehicleKinematicState, self.ndt_topic, self.t4_callback_vks, 10)

        self.get_logger().info(f"订阅: ingest={self.timing_ingest_topic}, write_tail={self.timing_write_tail_topic}, frame_start={self.frame_start_topic}, lidar={self.lidar_topic}")

    def setup_csv_logging(self):
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        data_dir = "data"
        os.makedirs(data_dir, exist_ok=True)
        self.csv_filename = os.path.join(data_dir, f'r2v_latency_{timestamp}.csv')
        self.csv_file = open(self.csv_filename, 'w', newline='')
        self.csv_writer = csv.writer(self.csv_file)
        self.csv_writer.writerow([
            'Timestamp_ISO', 'Correlation_ID', 'Carla_Frame_ID',
            'Tau_G_ns', 'Tau_WriteTail_ns', 'Tau_FrameStart_ns', 'Tau_SENSE_ns',
            'DeltaT_ingest_ms', 'DeltaT_adv_ms', 'DeltaT_sense_ms', 'DeltaT_R2V_ms', 'Closure_Error_ms',
            'Match_Quality', 'Notes'
        ])
        self.csv_file.flush()
        self.get_logger().info(f"数据保存至: {os.path.abspath(self.csv_filename)}")

    # -----------------------
    # 事件回调
    # -----------------------

    def _parse_corr(self, frame_id_str: str) -> int:
        # 形如 "corr:123" 或 "corr:123;target_frame:456"
        if not frame_id_str:
            return -1
        try:
            parts = frame_id_str.split(';')
            for p in parts:
                if p.startswith('corr:'):
                    return int(p.split(':')[1])
        except Exception:
            pass
        return -1

    def _parse_target_frame_hint(self, frame_id_str: str):
        # 形如 "corr:123;target_frame:456"
        if not frame_id_str:
            return None
        try:
            parts = frame_id_str.split(';')
            for p in parts:
                if p.startswith('target_frame:'):
                    return int(p.split(':')[1])
        except Exception:
            pass
        return None

    def cb_ingest(self, msg: TimeReference):
        with self.data_lock:
            tau_g = to_ns(msg.time_ref)
            corr = self._parse_corr(msg.header.frame_id)
            self.ingest_q.append({'corr': corr, 'tau_g': tau_g})
            self.counts['ingest'] += 1

    def cb_write_tail(self, msg: TimeReference):
        with self.data_lock:
            tau_wt = to_ns(msg.time_ref)
            corr = self._parse_corr(msg.header.frame_id)
            hint = self._parse_target_frame_hint(msg.header.frame_id)
            self.write_tail_q.append({'corr': corr, 'tau_wt': tau_wt, 'hint': hint})
            self.counts['write_tail'] += 1

    def cb_frame_start(self, msg: TimeReference):
        with self.data_lock:
            tau_fs = to_ns(msg.time_ref)
            frame_id = -1
            try:
                frame_id = int(msg.header.frame_id.split(':')[1])
            except Exception:
                pass
            self.frame_start_q.append({'frame': frame_id, 'tau_fs': tau_fs})
            self.counts['frame_start'] += 1

    def lidar_callback(self, msg: PointCloud2):
        with self.data_lock:
            tau_sense = time.monotonic_ns()
            self.counts['lidar'] += 1

            # 匹配最近的帧起（τ_fs <= τ_sense）
            fs = self._find_latest_fs_before(tau_sense)
            if fs is None:
                return  # 没有帧边界，无法继续

            # 找到最接近该帧起之前的 write_tail（以及其 corr）
            wt = self._find_latest_wt_before(fs['tau_fs'])
            if wt is None:
                return

            # 通过 corr 找到 τ_G
            G = self._find_ingest_by_corr(wt['corr'])
            if G is None:
                return

            # 窗口校验
            notes = []
            match_quality = []
            if fs['tau_fs'] - wt['tau_wt'] > self.fs_match_window_ns:
                notes.append('fs_late')
            if tau_sense - fs['tau_fs'] > self.sense_match_window_ns:
                notes.append('sense_late')
            if wt.get('hint') is not None and fs.get('frame') is not None:
                if wt['hint'] != fs['frame']:
                    notes.append(f'frame_hint_mismatch:{wt["hint"]}!={fs["frame"]}')
                else:
                    match_quality.append('frame_hint_ok')

            # 计算三段
            d_ingest_ms = (wt['tau_wt'] - G['tau_g']) / 1e6
            d_adv_ms = (fs['tau_fs'] - wt['tau_wt']) / 1e6
            d_sense_ms = (tau_sense - fs['tau_fs']) / 1e6
            d_r2v_ms = (tau_sense - G['tau_g']) / 1e6
            closure_err_ms = d_r2v_ms - (d_ingest_ms + d_adv_ms + d_sense_ms)

            # 写CSV
            timestamp_iso = datetime.datetime.now().isoformat()
            corr_id = wt['corr']
            carla_frame = fs.get('frame', -1)

            self.csv_writer.writerow([
                timestamp_iso, corr_id, carla_frame,
                G['tau_g'], wt['tau_wt'], fs['tau_fs'], tau_sense,
                f"{d_ingest_ms:.3f}", f"{d_adv_ms:.3f}", f"{d_sense_ms:.3f}", f"{d_r2v_ms:.3f}", f"{closure_err_ms:.3f}",
                '|'.join(match_quality) if match_quality else '',
                '|'.join(notes) if notes else ''
            ])
            self.csv_file.flush()
            self.counts['paired'] += 1

    # 保留T4的回调（如需端到端）
    def t4_callback_odometry(self, msg: Odometry):
        pass

    def t4_callback_pwcs(self, msg: PoseWithCovarianceStamped):
        pass

    def t4_callback_ps(self, msg: PoseStamped):
        pass

    def t4_callback_vks(self, msg):
        pass

    # -----------------------
    # 查找与清理
    # -----------------------

    def _find_latest_fs_before(self, tau_ns: int):
        # 在 frame_start_q 中找 tau_fs<=tau_ns 的最后一个
        best = None
        for e in reversed(self.frame_start_q):
            if e['tau_fs'] <= tau_ns:
                best = e
                break
        return best

    def _find_latest_wt_before(self, tau_ns: int):
        best = None
        for e in reversed(self.write_tail_q):
            if e['tau_wt'] <= tau_ns:
                best = e
                break
        return best

    def _find_ingest_by_corr(self, corr_id: int):
        # 从队尾向前找最近匹配corr
        for e in reversed(self.ingest_q):
            if e['corr'] == corr_id:
                return e
        return None

    def cleanup_old_entries(self):
        with self.data_lock:
            now_ns = time.monotonic_ns()
            # 过期窗口
            th = self.cleanup_threshold_ns

            def _clean_deque(dq, key):
                while dq and (now_ns - dq[0][key] > th):
                    dq.popleft()

            _clean_deque(self.ingest_q, 'tau_g')
            _clean_deque(self.write_tail_q, 'tau_wt')
            _clean_deque(self.frame_start_q, 'tau_fs')

    def report_statistics(self):
        with self.data_lock:
            msg = (f"统计: ingest={self.counts['ingest']}, write_tail={self.counts['write_tail']}, "
                   f"frame_start={self.counts['frame_start']}, lidar={self.counts['lidar']}, paired={self.counts['paired']} | "
                   f"窗口: fs_match={self.fs_match_window_ns/1e6:.1f}ms, sense_match={self.sense_match_window_ns/1e6:.1f}ms")
            self.get_logger().info(msg)

    def destroy_node(self):
        try:
            if hasattr(self, 'csv_file') and self.csv_file:
                self.csv_file.close()
        except Exception:
            pass
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    import argparse
    parser = argparse.ArgumentParser(description="R2V Three-part Latency Recorder")
    parser.add_argument('--config', default='config.yaml', help='配置文件路径（topics/parameters）')
    parsed_args = parser.parse_args()
    node = LatencyLogRecorderNode(parsed_args.config)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info("数据收集停止")
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()