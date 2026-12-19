#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Planner latency analyzer (ROS-time unified, Scheme A)
# License: MIT

import rclpy
from rclpy.node import Node
from rclpy.exceptions import ParameterAlreadyDeclaredException
from rclpy.parameter import Parameter
import time, csv, os
from datetime import datetime
from collections import deque
import threading

from nav_msgs.msg import Odometry
from geometry_msgs.msg import PoseWithCovarianceStamped
from autoware_auto_planning_msgs.msg import Trajectory
from rosgraph_msgs.msg import Clock  # 用于可选的 /clock 监控（不强制使用）

# 若希望无论如何都把 use_sim_time 置为 False，可改为 True
FORCE_SET_USE_SIM_TIME = False

class PlannerLatencyAnalyzer(Node):
  """
  Planner 延迟分析器（黑盒）：输入消息到输出消息发布的单调时钟差值（毫秒）。
  - 默认输入: /localization/kinematic_state (nav_msgs/Odometry)
  - 输出: /planning/scenario_planning/trajectory (Autoware Trajectory)
  - 统一导出：ros_time（输出消息 header.stamp 的 ROS 时间，秒）与 delta_planner_ms（毫秒）
  """

  def __init__(self):
    super().__init__("planner_latency_analyzer")
    # 健壮设置 use_sim_time，避免重复声明异常
    self._ensure_use_sim_time()

    # 参数
    self.declare_parameter("planning_input_topic", "/localization/kinematic_state")
    self.declare_parameter("planning_input_type", "Odometry")  # "Odometry" 或 "PoseWithCovarianceStamped"
    self.declare_parameter("planning_output_topic", "/planning/scenario_planning/trajectory")
    self.declare_parameter("correlation_window_ms", 200.0)
    self.declare_parameter("cleanup_threshold_s", 60.0)
    self.declare_parameter("output_dir", "")  # 可选外部输出目录；为空则写入本脚本 data/

    self.input_topic = self.get_parameter("planning_input_topic").value
    self.input_type = self.get_parameter("planning_input_type").value
    self.output_topic = self.get_parameter("planning_output_topic").value
    self.window_ns = int(self.get_parameter("correlation_window_ms").value * 1e6)
    self.cleanup_ns = int(self.get_parameter("cleanup_threshold_s").value * 1e9)
    self._outdir_arg = self.get_parameter("output_dir").value or ""

    self.data_lock = threading.Lock()
    self.in_buf = deque(maxlen=800)  # 适度增大缓冲，容错
    self.ok_count = 0
    self.in_count = 0
    self.out_count = 0

    self._setup_csv()
    self._create_subs()
    self.create_timer(10.0, self._report)
    self.create_timer(30.0, self._cleanup)
    self.get_logger().info(
      f"PlannerLatencyAnalyzer started. in=({self.input_type}) {self.input_topic}, out={self.output_topic}, "
      f"window={self.window_ns/1e6:.1f}ms, csv={os.path.basename(self.csv_path)}"
    )

  def _ensure_use_sim_time(self):
    try:
      if not self.has_parameter('use_sim_time'):
        self.declare_parameter('use_sim_time', False)
        self.get_logger().info('Declared parameter use_sim_time=False (default)')
      else:
        current = self.get_parameter('use_sim_time').get_parameter_value().bool_value
        self.get_logger().info(f'use_sim_time already declared: {current}')
      if FORCE_SET_USE_SIM_TIME:
        self.set_parameters([Parameter('use_sim_time', Parameter.Type.BOOL, False)])
        self.get_logger().warn('FORCE_SET_USE_SIM_TIME=True -> set use_sim_time=False')
    except ParameterAlreadyDeclaredException:
      if FORCE_SET_USE_SIM_TIME:
        self.set_parameters([Parameter('use_sim_time', Parameter.Type.BOOL, False)])
        self.get_logger().warn('use_sim_time already declared; forced to False')
      else:
        val = self.get_parameter('use_sim_time').get_parameter_value().bool_value \
              if self.has_parameter('use_sim_time') else None
        self.get_logger().info(f'use_sim_time already declared; keep current ({val})')

  def _setup_csv(self):
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    base_dir = self._outdir_arg.strip() if self._outdir_arg.strip() else os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
    os.makedirs(base_dir, exist_ok=True)
    self.csv_path = os.path.join(base_dir, f"planner_timing_{ts}.csv")
    # 统一口径：必须包含 ros_time 与 delta_planner_ms，同时保留原始明细便于审计
    self.csv_f = open(self.csv_path, "w", newline="")
    self.w = csv.writer(self.csv_f)
    self.w.writerow([
      # 统一融合所需最小字段
      "ros_time","delta_planner_ms",
      # 追踪/审计字段（可选但推荐）
      "correlation_id","session",
      "t_in_mono_ns","t_out_mono_ns",
      "in_header_ns","out_header_ns",
      "valid"
    ])
    self.csv_f.flush()

  def _create_subs(self):
    # 输入
    if self.input_type.lower().startswith("odom"):
      self.sub_in = self.create_subscription(Odometry, self.input_topic, self._cb_in_odom, 50)
    else:
      self.sub_in = self.create_subscription(PoseWithCovarianceStamped, self.input_topic, self._cb_in_pwcs, 50)
    # 输出
    self.sub_out = self.create_subscription(Trajectory, self.output_topic, self._cb_out_traj, 50)
    # 可选：/clock 监控（不直接用于计算，仅便于调试）
    try:
      self.sub_clock = self.create_subscription(Clock, '/clock', lambda msg: None, 10)
    except Exception:
      pass

  @staticmethod
  def _stamp_ns(stamp):
    return int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)

  @staticmethod
  def _stamp_sec(stamp) -> float:
    return float(stamp.sec) + float(stamp.nanosec) * 1e-9

  @staticmethod
  def _mono_ns():
    return time.monotonic_ns()

  def _on_input(self, header_ns: int):
    with self.data_lock:
      self.in_buf.append(dict(t_in=self._mono_ns(), in_hdr=header_ns))
      self.in_count += 1

  def _cb_in_odom(self, msg: Odometry):
    self._on_input(self._stamp_ns(msg.header.stamp))

  def _cb_in_pwcs(self, msg: PoseWithCovarianceStamped):
    self._on_input(self._stamp_ns(msg.header.stamp))

  def _cb_out_traj(self, msg: Trajectory):
    t_out = self._mono_ns()
    out_hdr_ns = self._stamp_ns(msg.header.stamp)
    out_hdr_sec = self._stamp_sec(msg.header.stamp)  # 统一对齐主轴（ros_time）
    match = None
    best = None
    with self.data_lock:
      for i, entry in enumerate(self.in_buf):
        if entry["t_in"] <= t_out:
          dt = t_out - entry["t_in"]
          if dt <= self.window_ns and (best is None or dt < best):
            best = dt
            match = (i, entry)

      self.out_count += 1
      if match is None:
        # 找不到匹配项时不写行（可根据需要追加“未匹配”统计）
        return

      idx, ent = match
      # 弹出匹配项，避免重复匹配
      try:
        del self.in_buf[idx]
      except Exception:
        pass

    delay_ms = (t_out - ent["t_in"]) / 1e6
    valid = 0.0 <= delay_ms <= (self.window_ns / 1e6)
    if valid:
      self.ok_count += 1
      corr_id = f"planner_{self.ok_count:06d}"
      # 统一导出行：ros_time（输出消息时间）与 delta_planner_ms（单调域延迟）
      self.w.writerow([
        f"{out_hdr_sec:.9f}", f"{delay_ms:.4f}",
        corr_id, datetime.now().strftime("%Y%m%d"),
        ent["t_in"], t_out,
        ent["in_hdr"], out_hdr_ns,
        True
      ])
      self.csv_f.flush()

  def _cleanup(self):
    now = self._mono_ns()
    with self.data_lock:
      while self.in_buf and (now - self.in_buf[0]["t_in"]) > self.cleanup_ns:
        self.in_buf.popleft()

  def _report(self):
    rate = (self.ok_count / max(self.out_count, 1)) * 100.0
    self.get_logger().info(
      f"Planner stats: in={self.in_count}, out={self.out_count}, ok={self.ok_count} ({rate:.1f}%). CSV={os.path.basename(self.csv_path)}"
    )

  def destroy_node(self):
    try:
      if hasattr(self, "csv_f") and self.csv_f:
        self.csv_f.close()
    finally:
      super().destroy_node()

def main(args=None):
  rclpy.init(args=args)
  node = PlannerLatencyAnalyzer()
  try:
    rclpy.spin(node)
  except KeyboardInterrupt:
    pass
  finally:
    node.destroy_node()
    rclpy.shutdown()

if __name__ == "__main__":
  main()