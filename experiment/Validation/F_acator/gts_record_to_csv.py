#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseWithCovarianceStamped
from rosgraph_msgs.msg import Clock
import os
import csv
import math
import argparse
import time

def quat_to_yaw(qx, qy, qz, qw):
    # yaw = atan2(2*(w*z + x*y), 1 - 2*(y*y + z*z))
    t0 = 2.0 * (qw*qz + qx*qy)
    t1 = 1.0 - 2.0 * (qy*qy + qz*qz)
    return math.atan2(t0, t1)

class GTSRecorder(Node):
    def __init__(self, topic, out_csv, flush_every=20, add_wall_time=True):
        super().__init__('gts_recorder_to_csv')
        self.topic = topic
        self.out_csv = out_csv
        self.flush_every = max(1, int(flush_every))
        self.add_wall_time = bool(add_wall_time)

        out_dir = os.path.dirname(out_csv)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)

        # 记录 ROS 时钟接收情况
        self.has_clock = False
        self.latest_clock_sec = 0.0

        # 订阅 /clock（如果存在）
        self.clock_sub = self.create_subscription(Clock, '/clock', self._clock_cb, 20)

        # 打开 CSV
        self.csv_file = open(out_csv, 'w', newline='', encoding='utf-8')
        self.writer = csv.writer(self.csv_file)
        header = [
            'ros_time',             # 统一采用 ROS 时间（秒）
            'frame_id',
            'x','y','z','qx','qy','qz','qw','yaw'
        ]
        if self.add_wall_time:
            header.insert(1, 'wall_time')  # 可选写入墙钟做比对
        header += [f'cov_{i}' for i in range(36)]
        self.writer.writerow(header)
        self.counter = 0

        # 订阅位姿
        self.sub = self.create_subscription(
            PoseWithCovarianceStamped,
            topic,
            self.cb,
            50
        )
        self.get_logger().info(f"Recording topic '{topic}' to '{out_csv}' (ros_time primary; wall_time column: {self.add_wall_time})")

    def _clock_cb(self, msg: Clock):
        self.latest_clock_sec = float(msg.clock.sec) + float(msg.clock.nanosec) * 1e-9
        if not self.has_clock:
            self.has_clock = True
            self.get_logger().info(f"/clock received. ros_time now aligned. t={self.latest_clock_sec:.9f}")

    def _stamp_to_seconds(self, stamp):
        return float(stamp.sec) + float(stamp.nanosec) * 1e-9

    def cb(self, msg: PoseWithCovarianceStamped):
        # 始终以消息头部 ROS 时间为主（即 pipeline 内部的 ROS 时间），不再用 wall/perf 映射兜底
        t_ros = self._stamp_to_seconds(msg.header.stamp)

        frame_id = msg.header.frame_id
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        yaw = quat_to_yaw(q.x, q.y, q.z, q.w)

        row = [
            f"{t_ros:.9f}",
            frame_id,
            f"{p.x:.6f}", f"{p.y:.6f}", f"{p.z:.6f}",
            f"{q.x:.9f}", f"{q.y:.9f}", f"{q.z:.9f}", f"{q.w:.9f}",
            f"{yaw:.9f}"
        ]
        if self.add_wall_time:
            row.insert(1, f"{time.time():.9f}")

        cov = list(msg.pose.covariance)
        row += [f"{c:.9f}" for c in cov]
        self.writer.writerow(row)
        self.counter += 1
        if (self.counter % self.flush_every) == 0:
            self.csv_file.flush()

    def destroy_node(self):
        try:
            self.csv_file.flush()
            self.csv_file.close()
        except Exception:
            pass
        super().destroy_node()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--topic', default='/real_world/follow_adtruck/transformed_with_covariance')
    parser.add_argument('--out', default='logs/gts_pose.csv', help='output CSV path')
    parser.add_argument('--flush_every', type=int, default=20)
    parser.add_argument('--no_wall_time', action='store_true', help='do not write wall_time column')
    args = parser.parse_args()

    rclpy.init()
    node = None
    try:
        node = GTSRecorder(args.topic, args.out, args.flush_every, add_wall_time=(not args.no_wall_time))
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

if __name__ == '__main__':
    main()