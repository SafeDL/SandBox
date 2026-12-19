#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import argparse
from datetime import datetime

import rclpy
from rclpy.node import Node
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.qos import QoSProfile, QoSReliabilityPolicy, QoSHistoryPolicy

from autoware_auto_planning_msgs.msg import Path, Trajectory
from geometry_msgs.msg import PoseWithCovarianceStamped

import yaml


class TopicLoggerYAML(Node):
    """
    记录 Path / Trajectory / PoseWithCovarianceStamped 到 YAML 多文档文件，
    文件命名与离线 CTE 分析脚本保持一致：
      - path_{stamp}.log
      - trajectory_{stamp}.log
      - transformed_pose_{stamp}.log
    数据结构对齐离线脚本期望的访问方式：
      - Path/Trajectory: doc['header']['stamp'], doc['points'][i]['pose']['position']...
      - PoseWithCovarianceStamped: doc['header']['stamp'], doc['pose']['pose']['position']...
    """

    def __init__(self, out_dir: str, stamp: str, include_start_planner: bool = False):
        super().__init__('topic_logger_yaml')

        self.out_dir = os.path.abspath(out_dir)
        os.makedirs(self.out_dir, exist_ok=True)
        self.stamp = stamp

        # 输出文件（YAML 多文档流）
        self.files = {
            'path': open(os.path.join(self.out_dir, f'path_{self.stamp}.log'), 'w', encoding='utf-8'),
            'trajectory': open(os.path.join(self.out_dir, f'trajectory_{self.stamp}.log'), 'w', encoding='utf-8'),
            'pose': open(os.path.join(self.out_dir, f'transformed_pose_{self.stamp}.log'), 'w', encoding='utf-8'),
        }
        # 可选：记录 start_planner 的 Path（若你想保留）
        self.include_start_planner = include_start_planner
        if self.include_start_planner:
            self.files['start_planner'] = open(os.path.join(self.out_dir, f'start_planner_{self.stamp}.log'), 'w', encoding='utf-8')

        qos = QoSProfile(
            reliability=QoSReliabilityPolicy.RELIABLE,
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=50
        )

        # 为每个订阅创建不同的回调组，避免互相阻塞
        cg1 = MutuallyExclusiveCallbackGroup()
        cg2 = MutuallyExclusiveCallbackGroup()
        cg3 = MutuallyExclusiveCallbackGroup()
        cg4 = MutuallyExclusiveCallbackGroup()

        # 订阅主题（与 Autoware 默认一致）
        self.sub_path = self.create_subscription(
            Path,
            '/planning/scenario_planning/lane_driving/behavior_planning/path',
            self.cb_path,
            qos,
            callback_group=cg1
        )
        self.sub_traj = self.create_subscription(
            Trajectory,
            '/planning/scenario_planning/trajectory',
            self.cb_traj,
            qos,
            callback_group=cg2
        )
        if self.include_start_planner:
            self.sub_start_planner = self.create_subscription(
                Path,
                '/planning/path_candidate/start_planner',
                self.cb_start_planner,
                qos,
                callback_group=cg3
            )
        self.sub_pose = self.create_subscription(
            PoseWithCovarianceStamped,
            '/real_world/follow_adtruck/transformed_with_covariance',
            self.cb_pose,
            qos,
            callback_group=cg4
        )

        self.get_logger().info(f'YAML Topic Logger initialized → {self.out_dir}')
        self.get_logger().info(f'Files: path_{self.stamp}.log, trajectory_{self.stamp}.log, transformed_pose_{self.stamp}.log'
                               + (', start_planner_{stamp}.log' if self.include_start_planner else ''))

    # --------------------------
    # 回调：写入 YAML 文档
    # --------------------------

    def cb_path(self, msg: Path):
        doc = self._pack_path_like(msg)
        self._dump_yaml(self.files['path'], doc)

    def cb_traj(self, msg: Trajectory):
        doc = self._pack_trajectory(msg)
        self._dump_yaml(self.files['trajectory'], doc)

    def cb_start_planner(self, msg: Path):
        if not self.include_start_planner:
            return
        doc = self._pack_path_like(msg)
        self._dump_yaml(self.files['start_planner'], doc)

    def cb_pose(self, msg: PoseWithCovarianceStamped):
        doc = {
            'header': {
                'stamp': {
                    'sec': int(msg.header.stamp.sec),
                    'nanosec': int(msg.header.stamp.nanosec)
                },
                'frame_id': msg.header.frame_id
            },
            'pose': {
                'pose': {
                    'position': {
                        'x': float(msg.pose.pose.position.x),
                        'y': float(msg.pose.pose.position.y),
                        'z': float(msg.pose.pose.position.z),
                    },
                    'orientation': {
                        'x': float(msg.pose.pose.orientation.x),
                        'y': float(msg.pose.pose.orientation.y),
                        'z': float(msg.pose.pose.orientation.z),
                        'w': float(msg.pose.pose.orientation.w),
                    }
                },
                'covariance': [float(c) for c in msg.pose.covariance]
            }
        }
        self._dump_yaml(self.files['pose'], doc)

    # --------------------------
    # 打包工具
    # --------------------------

    def _pack_path_like(self, msg: Path) -> dict:
        points = []
        for p in msg.points:
            points.append({
                'pose': {
                    'position': {
                        'x': float(p.pose.position.x),
                        'y': float(p.pose.position.y),
                        'z': float(p.pose.position.z),
                    },
                    'orientation': {
                        'x': float(p.pose.orientation.x),
                        'y': float(p.pose.orientation.y),
                        'z': float(p.pose.orientation.z),
                        'w': float(p.pose.orientation.w),
                    }
                },
                'longitudinal_velocity_mps': float(p.longitudinal_velocity_mps),
                'lateral_velocity_mps': float(p.lateral_velocity_mps),
                'heading_rate_rps': float(p.heading_rate_rps),
            })
        return {
            'header': {
                'stamp': {
                    'sec': int(msg.header.stamp.sec),
                    'nanosec': int(msg.header.stamp.nanosec)
                },
                'frame_id': msg.header.frame_id
            },
            'points': points
        }

    def _pack_trajectory(self, msg: Trajectory) -> dict:
        points = []
        for p in msg.points:
            points.append({
                'time_from_start': {
                    'sec': int(p.time_from_start.sec),
                    'nanosec': int(p.time_from_start.nanosec)
                },
                'pose': {
                    'position': {
                        'x': float(p.pose.position.x),
                        'y': float(p.pose.position.y),
                        'z': float(p.pose.position.z),
                    },
                    'orientation': {
                        'x': float(p.pose.orientation.x),
                        'y': float(p.pose.orientation.y),
                        'z': float(p.pose.orientation.z),
                        'w': float(p.pose.orientation.w),
                    }
                },
                'longitudinal_velocity_mps': float(p.longitudinal_velocity_mps),
                'lateral_velocity_mps': float(p.lateral_velocity_mps),
                'acceleration_mps2': float(p.acceleration_mps2),
                'heading_rate_rps': float(p.heading_rate_rps),
            })
        return {
            'header': {
                'stamp': {
                    'sec': int(msg.header.stamp.sec),
                    'nanosec': int(msg.header.stamp.nanosec)
                },
                'frame_id': msg.header.frame_id
            },
            'points': points
        }

    def _dump_yaml(self, f, doc: dict):
        # 每条消息写一个 YAML 文档，带 '---' 分隔
        yaml.safe_dump(
            doc,
            f,
            explicit_start=True,     # 写入 '---'
            default_flow_style=False,
            allow_unicode=True,
            sort_keys=False
        )
        f.flush()

    # --------------------------
    # 关闭文件
    # --------------------------

    def close(self):
        for k, fh in self.files.items():
            try:
                fh.close()
            except Exception:
                pass


def parse_args():
    ap = argparse.ArgumentParser(description="YAML topic logger for Path/Trajectory/Pose")
    ap.add_argument("--out-dir", default=".", help="输出目录（默认当前目录）")
    ap.add_argument("--stamp", default=None, help="时间戳（默认当前时间 YYYYmmdd_HHMMSS）")
    ap.add_argument("--with-start-planner", action="store_true", help="同时记录 /planning/path_candidate/start_planner")
    return ap.parse_args()


def main():
    args = parse_args()
    stamp = args.stamp or datetime.now().strftime("%Y%m%d_%H%M%S")

    rclpy.init()
    node = TopicLoggerYAML(out_dir=args.out_dir, stamp=stamp, include_start_planner=args.with_start_planner)

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.close()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()