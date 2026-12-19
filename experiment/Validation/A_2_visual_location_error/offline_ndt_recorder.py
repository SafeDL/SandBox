#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
import csv
import os
import datetime
import numpy as np
from transforms3d.euler import quat2euler

from geometry_msgs.msg import PoseWithCovarianceStamped, PoseStamped
from nav_msgs.msg import Odometry


class OfflineNdtRecorder(Node):
    """
    Records localization output (T4) during offline bag playback for fidelity analysis.
    Supports:
      - nav_msgs/Odometry (默认，/localization/kinematic_state)
      - geometry_msgs/PoseWithCovarianceStamped
      - geometry_msgs/PoseStamped
    """

    def __init__(self):
        super().__init__('offline_ndt_recorder')

        # 时间戳用于区分本次离线分析
        self.analysis_timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

        # 目录
        self.setup_directories()

        # 可配置（环境变量或直接改这里）
        self.ndt_output_topic = os.getenv('T4_TOPIC', '/localization/kinematic_state')
        # 类型：Odometry | PoseWithCovarianceStamped | PoseStamped
        self.message_type = os.getenv('T4_TYPE', 'Odometry').strip()

        # 根据类型创建订阅
        self.create_subscription_for_t4()

        # CSV
        self.setup_csv_logging()

        # 统计
        self.total_t4_recorded = 0
        self.last_timestamp_ns = 0
        self.first_pose_time = None
        self.last_pose_time = None

        # 周期统计
        self.stats_timer = self.create_timer(5.0, self.report_statistics)

        self.get_logger().info("Offline T4 recorder started")
        self.get_logger().info(f"Analysis timestamp: {self.analysis_timestamp}")
        self.get_logger().info(f"T4 topic: {self.ndt_output_topic}")
        self.get_logger().info(f"T4 message type: {self.message_type}")
        self.get_logger().info(f"Data directory: {self.data_dir}")

    def setup_directories(self):
        self.base_dir = os.path.dirname(os.path.abspath(__file__))
        self.data_dir = os.path.join(self.base_dir, "data")
        self.logs_dir = os.path.join(self.base_dir, "logs")
        os.makedirs(self.data_dir, exist_ok=True)
        os.makedirs(self.logs_dir, exist_ok=True)

    def setup_csv_logging(self):
        self.csv_filename = os.path.join(
            self.data_dir,
            f'offline_ndt_poses_{self.analysis_timestamp}.csv'
        )
        self.csv_file = open(self.csv_filename, 'w', newline='')
        self.csv_writer = csv.writer(self.csv_file)
        self.csv_writer.writerow([
            'timestamp_ns', 'analysis_id', 'x', 'y', 'z',
            'roll_rad', 'pitch_rad', 'yaw_rad', 'qw', 'qx', 'qy', 'qz'
        ])
        self.csv_file.flush()
        self.get_logger().info(f"CSV logging to: {self.csv_filename}")

    def create_subscription_for_t4(self):
        mt = self.message_type.lower()
        if mt in ['odometry', 'odom']:
            self.subscription = self.create_subscription(
                Odometry, self.ndt_output_topic, self.cb_odom, 10
            )
        elif mt in ['posewithcovariancestamped', 'pwcs']:
            self.subscription = self.create_subscription(
                PoseWithCovarianceStamped, self.ndt_output_topic, self.cb_pwcs, 10
            )
        elif mt in ['posestamped', 'ps']:
            self.subscription = self.create_subscription(
                PoseStamped, self.ndt_output_topic, self.cb_ps, 10
            )
        else:
            self.get_logger().warn(f"Unknown T4_TYPE={self.message_type}, fallback to Odometry")
            self.subscription = self.create_subscription(
                Odometry, self.ndt_output_topic, self.cb_odom, 10
            )

    # 各类型回调，统一落到 _write_pose
    def cb_pwcs(self, msg: PoseWithCovarianceStamped):
        self._handle_pose_msg(msg.header.stamp.sec, msg.header.stamp.nanosec, msg.pose.pose)

    def cb_ps(self, msg: PoseStamped):
        self._handle_pose_msg(msg.header.stamp.sec, msg.header.stamp.nanosec, msg.pose)

    def cb_odom(self, msg: Odometry):
        self._handle_pose_msg(msg.header.stamp.sec, msg.header.stamp.nanosec, msg.pose.pose)

    def _handle_pose_msg(self, sec: int, nsec: int, pose):
        try:
            timestamp_ns = int(sec) * 1_000_000_000 + int(nsec)

            if self.first_pose_time is None:
                self.first_pose_time = timestamp_ns
            self.last_pose_time = timestamp_ns

            if timestamp_ns < self.last_timestamp_ns - 1_000_000:  # 允许 1ms 回退
                self.get_logger().warn(f"Timestamp ordering issue: {timestamp_ns} < {self.last_timestamp_ns}")
            self.last_timestamp_ns = timestamp_ns

            pos = pose.position
            q = pose.orientation

            try:
                # transforms3d 需要 [w, x, y, z]
                roll, pitch, yaw = quat2euler([q.w, q.x, q.y, q.z])
            except Exception as e:
                self.get_logger().error(f"Quaternion conversion failed: {e}")
                return

            self.csv_writer.writerow([
                timestamp_ns, self.analysis_timestamp,
                pos.x, pos.y, pos.z,
                roll, pitch, yaw,
                q.w, q.x, q.y, q.z
            ])
            self.csv_file.flush()
            self.total_t4_recorded += 1
        except Exception as e:
            self.get_logger().error(f"Error processing T4 pose: {e}")

    def report_statistics(self):
        duration_s = 0.0
        if self.first_pose_time and self.last_pose_time:
            duration_s = (self.last_pose_time - self.first_pose_time) / 1e9
        self.get_logger().info(
            f"T4 poses recorded: {self.total_t4_recorded}, Duration: {duration_s:.1f}s"
        )

    def destroy_node(self):
        try:
            if hasattr(self, 'csv_file') and self.csv_file:
                self.csv_file.close()
        except Exception:
            pass

        duration_s = 0.0
        if self.first_pose_time and self.last_pose_time:
            duration_s = (self.last_pose_time - self.first_pose_time) / 1e9

        self.get_logger().info("Offline T4 recorder stopped")
        self.get_logger().info(f"Total T4 poses recorded: {self.total_t4_recorded}")
        self.get_logger().info(f"Recording duration: {duration_s:.1f}s")
        self.get_logger().info(f"Data saved to: {self.csv_filename}")
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = OfflineNdtRecorder()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info("Shutting down offline T4 recorder...")
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()