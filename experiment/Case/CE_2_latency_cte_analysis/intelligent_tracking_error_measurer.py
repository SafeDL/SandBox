#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Intelligent tracking error measurer (near-constant-speed criterion + rich logging)
# License: MIT

import rclpy
from rclpy.node import Node
from rclpy.exceptions import ParameterAlreadyDeclaredException
from rclpy.parameter import Parameter
import time, csv, os, math
from datetime import datetime
from collections import deque
import numpy as np

from nav_msgs.msg import Odometry
from geometry_msgs.msg import PoseWithCovarianceStamped
from autoware_auto_planning_msgs.msg import Trajectory

# 若希望无论如何都把 use_sim_time 置为 False，可改为 True
FORCE_SET_USE_SIM_TIME = False

class IntelligentTrackingErrorMeasurer(Node):
  """
  智能跟踪误差测量器（B4）：
  - 单调时钟起点 → elapsed_time_s
  - Frenet 线段投影计算车辆 s 坐标
  - 理论参考 s_ref_theory = target_v * t
  - 输出 longitudinal_error_m = s_vehicle - s_ref_theory
  - 激活条件：直线性成立 且 匀速性成立（不再使用固定速度区间）
  """

  def __init__(self):
    super().__init__("intelligent_tracking_error_measurer")
    # 健壮设置 use_sim_time，避免重复声明异常
    self._ensure_use_sim_time()

    # 话题与基本参数
    self.declare_parameter("pose_topic", "/localization/kinematic_state")
    self.declare_parameter("pose_type", "Odometry")  # "Odometry" 或 "PoseWithCovarianceStamped"
    self.declare_parameter("trajectory_topic", "/planning/scenario_planning/trajectory")

    # 理论基线目标速度（用于 s_ref 计算，不参与激活判据）
    self.declare_parameter("target_velocity_ms", 2.3)

    # 旧参数保留但不再用于激活（向后兼容）
    self.declare_parameter("min_velocity_ms", 1.5)
    self.declare_parameter("max_velocity_ms", 3.0)

    # 直线性阈值
    self.declare_parameter("direction_var_deg_max", 10.0)

    # 新增：匀速性判据参数
    self.declare_parameter("uniform_window_sec", 3.0)            # 近3秒窗口
    self.declare_parameter("uniform_cv_max", 0.10)                # 速度变异系数上限（10%）
    self.declare_parameter("uniform_accel_abs_max_ms2", 0.20)     # 绝对加速度中位数上限（m/s^2）

    # 日志周期
    self.declare_parameter("report_period_s", 2.0)

    # 读取参数
    self.pose_topic = self.get_parameter("pose_topic").value
    self.pose_type = self.get_parameter("pose_type").value
    self.trajectory_topic = self.get_parameter("trajectory_topic").value
    self.target_v = float(self.get_parameter("target_velocity_ms").value)
    self.dir_var_max = float(self.get_parameter("direction_var_deg_max").value)
    self.uniform_window_sec = float(self.get_parameter("uniform_window_sec").value)
    self.uniform_cv_max = float(self.get_parameter("uniform_cv_max").value)
    self.uniform_accel_abs_max = float(self.get_parameter("uniform_accel_abs_max_ms2").value)
    self.report_period_s = float(self.get_parameter("report_period_s").value)

    self.session = datetime.now().strftime("%Y%m%d_%H%M%S")
    self._setup_dirs_and_csv()

    self.pos_hist = deque(maxlen=300)   # 位置历史（增大容量，以便时间裁剪）
    self.vel_hist = deque(maxlen=300)   # 速度历史（存 t 与 v）
    self.ref_traj = None
    self.t0_mono = None
    self.test_active = False

    # 最近一次计算得到的判据指标（用于日志与 CSV）
    self.last_dir_var_deg = 0.0
    self.last_uniform_ok = False
    self.last_v_med = 0.0
    self.last_v_std = 0.0
    self.last_cv = 0.0
    self.last_acc_abs_med = 0.0
    self.last_acc_inst_abs = 0.0  # 当下瞬时绝对加速度

    # 订阅
    if self.pose_type.lower().startswith("odom"):
      self.sub_pose = self.create_subscription(Odometry, self.pose_topic, self._cb_odom, 10)
    else:
      self.sub_pose = self.create_subscription(PoseWithCovarianceStamped, self.pose_topic, self._cb_pwcs, 10)
    self.sub_traj = self.create_subscription(Trajectory, self.trajectory_topic, self._cb_traj, 10)

    # 周期日志
    self.create_timer(self.report_period_s, self._report)

    self.get_logger().info(
      f"TrackingError measurer started. pose=({self.pose_type}) {self.pose_topic}, traj={self.trajectory_topic}, "
      f"v_theory={self.target_v} m/s, window={self.uniform_window_sec}s, cv<= {self.uniform_cv_max*100:.1f}%, "
      f"|a|_med<= {self.uniform_accel_abs_max:.3f} m/s^2, dir_var_deg_max={self.dir_var_max}"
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

  def _setup_dirs_and_csv(self):
    base = os.path.dirname(os.path.abspath(__file__))
    self.data_dir = os.path.join(base, "data")
    os.makedirs(self.data_dir, exist_ok=True)
    self.csv_path = os.path.join(self.data_dir, f"tracking_error_{self.session}.csv")
    self.f = open(self.csv_path, "w", newline="")
    self.w = csv.writer(self.f)
    self.w.writerow([
      "sample_id","timestamp_monotonic_ns","timestamp_header_ns","session_id",
      "vehicle_x","vehicle_y","vehicle_z","vehicle_yaw_rad",
      "velocity_ms","acceleration_ms2","acc_abs_ms2",
      "speed_std_ms","speed_cv","direction_var_deg","is_uniform_speed","in_straight_line",
      "longitudinal_error_m","elapsed_time_s","test_active",
      "target_velocity_ms","s_vehicle_proj","s_ref_theory","clock_type"
    ])
    self.f.flush()

  @staticmethod
  def _mono_ns(): return time.monotonic_ns()

  @staticmethod
  def _stamp_ns(stamp): return int(stamp.sec)*1_000_000_000 + int(stamp.nanosec)

  @staticmethod
  def _yaw_from_quat(q):
    siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
    cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    return math.atan2(siny_cosp, cosy_cosp)

  def _cb_traj(self, msg: Trajectory):
    if len(msg.points) < 2:
      return
    arr = []
    cumul = 0.0
    for i, pt in enumerate(msg.points):
      pos = pt.pose.position
      tfs = pt.time_from_start.sec + pt.time_from_start.nanosec*1e-9
      if i > 0:
        prev = msg.points[i-1].pose.position
        seg = math.hypot(pos.x - prev.x, pos.y - prev.y)
        cumul += seg
      arr.append(dict(x=pos.x, y=pos.y, cumulative_s=cumul, t=tfs))
    self.ref_traj = arr

  def _calc_vel_acc(self, t_ns):
    """根据最近位置计算平滑速度，并更新速度历史；返回 v, a（有符号加速度）, a_abs_inst（瞬时绝对加速度）"""
    if len(self.pos_hist) < 2:
      return 0.0, 0.0, 0.0
    recent = list(self.pos_hist)[-5:]
    v_list = []
    for i in range(1, len(recent)):
      p0, p1 = recent[i-1], recent[i]
      dt = (p1["t"] - p0["t"]) / 1e9
      if dt > 1e-6:
        d = math.hypot(p1["x"] - p0["x"], p1["y"] - p0["y"])
        v_list.append(d/dt)
    v = float(np.mean(v_list)) if v_list else 0.0
    # 更新速度历史
    self.vel_hist.append(dict(t=t_ns, v=v))
    # 瞬时加速度（最近两帧）
    a = 0.0
    a_abs_inst = 0.0
    if len(self.vel_hist) >= 2:
      v0, v1 = self.vel_hist[-2], self.vel_hist[-1]
      dt = (v1["t"] - v0["t"]) / 1e9
      if dt > 1e-6:
        a = (v1["v"] - v0["v"]) / dt
        a_abs_inst = abs(a)
    return v, a, a_abs_inst

  def _detect_straight(self):
    """返回 (is_straight, direction_var_deg)"""
    if len(self.pos_hist) < 10:
      return False, 0.0
    recent = list(self.pos_hist)[-20:]
    headings = []
    for i in range(1, len(recent)):
      dx = recent[i]["x"] - recent[i-1]["x"]
      dy = recent[i]["y"] - recent[i-1]["y"]
      if abs(dx) + abs(dy) < 1e-3:
        continue
      headings.append(math.degrees(math.atan2(dy, dx)))
    if len(headings) < 5:
      return False, 0.0
    h = np.radians(np.array(headings))
    x = np.cos(h); y = np.sin(h)
    dir_var_deg = float(np.sqrt(np.var(x) + np.var(y)) * 180.0 / math.pi)
    is_st = (dir_var_deg < self.dir_var_max)
    return is_st, dir_var_deg

  def _uniform_speed_metrics(self, t_now_ns):
    """
    在最近 uniform_window_sec 秒内评估匀速性：
    返回 dict：{v_med, v_mean, v_std, cv, acc_abs_med, acc_abs_mean, n, uniform_ok}
    """
    # 基于时间窗口裁剪速度样本
    if not self.vel_hist:
      return dict(v_med=0.0, v_mean=0.0, v_std=0.0, cv=0.0, acc_abs_med=0.0, acc_abs_mean=0.0, n=0, uniform_ok=False)
    t_now = t_now_ns
    win_ns = int(self.uniform_window_sec * 1e9)
    vs = []
    ats = []
    # 收集窗口内速度与绝对加速度
    # 先复制到列表，便于遍历
    vv = list(self.vel_hist)
    # 速度
    for item in reversed(vv):
      if t_now - item["t"] > win_ns:
        break
      vs.append(item["v"])
    vs = list(reversed(vs))
    # 绝对加速度（用相邻速度差/时间差的绝对值）
    for i in range(len(vv)-1, 0, -1):
      t1, v1 = vv[i]["t"], vv[i]["v"]
      t0, v0 = vv[i-1]["t"], vv[i-1]["v"]
      if t_now - t1 > win_ns:
        break
      dt = (t1 - t0) / 1e9
      if dt > 1e-6:
        ats.append(abs((v1 - v0)/dt))
    ats = list(reversed(ats))

    if len(vs) == 0:
      return dict(v_med=0.0, v_mean=0.0, v_std=0.0, cv=0.0, acc_abs_med=0.0, acc_abs_mean=0.0, n=0, uniform_ok=False)

    v_arr = np.asarray(vs, dtype=float)
    v_med = float(np.median(v_arr))
    v_mean = float(np.mean(v_arr))
    v_std = float(np.std(v_arr))
    cv = float(v_std / max(v_med, 1e-6))
    acc_abs_med = float(np.median(ats)) if len(ats) > 0 else 0.0
    acc_abs_mean = float(np.mean(ats)) if len(ats) > 0 else 0.0

    uniform_ok = (cv <= self.uniform_cv_max) or (acc_abs_med <= self.uniform_accel_abs_max)

    return dict(
      v_med=v_med, v_mean=v_mean, v_std=v_std, cv=cv,
      acc_abs_med=acc_abs_med, acc_abs_mean=acc_abs_mean,
      n=len(vs), uniform_ok=uniform_ok
    )

  def _frenet_longitudinal_error(self, px, py, elapsed_s):
    if self.ref_traj is None or len(self.ref_traj) < 2:
      return 0.0, 0.0, 0.0
    best_d = float("inf"); best_idx = 0; best_u = 0.0
    for i in range(len(self.ref_traj)-1):
      p1 = self.ref_traj[i]; p2 = self.ref_traj[i+1]
      vx = p2["x"] - p1["x"]; vy = p2["y"] - p1["y"]
      seg_len2 = vx*vx + vy*vy
      if seg_len2 < 1e-10:
        continue
      ux = px - p1["x"]; uy = py - p1["y"]
      u = max(0.0, min(1.0, (ux*vx + uy*vy) / seg_len2))
      projx = p1["x"] + u*vx; projy = p1["y"] + u*vy
      d = math.hypot(px - projx, py - projy)
      if d < best_d:
        best_d = d; best_idx = i; best_u = u
    s_vehicle = self.ref_traj[best_idx]["cumulative_s"] + best_u * (
      self.ref_traj[best_idx+1]["cumulative_s"] - self.ref_traj[best_idx]["cumulative_s"]
    )
    s_ref = self.target_v * elapsed_s
    return (s_vehicle - s_ref), s_vehicle, s_ref

  def _handle_pose(self, header_ns, x, y, z, yaw):
    t_mono = self._mono_ns()
    if self.t0_mono is None:
      self.t0_mono = t_mono
    elapsed_s = (t_mono - self.t0_mono) / 1e9

    # 位置历史
    self.pos_hist.append(dict(t=t_mono, x=x, y=y, z=z))

    # 平滑速度与瞬时加速度
    v, a, a_abs_inst = self._calc_vel_acc(t_mono)
    self.last_acc_inst_abs = a_abs_inst

    # 判定直线性
    is_straight, dir_var_deg = self._detect_straight()
    self.last_dir_var_deg = dir_var_deg

    # 判定匀速性（时间窗口）
    uni = self._uniform_speed_metrics(t_mono)
    self.last_v_med = uni["v_med"]
    self.last_v_std = uni["v_std"]
    self.last_cv = uni["cv"]
    self.last_acc_abs_med = uni["acc_abs_med"]
    self.last_uniform_ok = uni["uniform_ok"]

    # 总激活条件
    self.test_active = bool(is_straight and self.last_uniform_ok)

    # 误差
    err_long, s_vehicle, s_ref = self._frenet_longitudinal_error(x, y, elapsed_s)

    # 写 CSV
    sid = f"tracking_{self.session}_{len(self.pos_hist):06d}"
    self.w.writerow([
      sid, t_mono, header_ns, self.session,
      x, y, z, yaw,
      v, a, a_abs_inst,
      self.last_v_std, self.last_cv, self.last_dir_var_deg, self.last_uniform_ok, is_straight,
      err_long, elapsed_s, self.test_active,
      self.target_v, s_vehicle, s_ref, "MONOTONIC"
    ])
    self.f.flush()

  def _cb_odom(self, msg: Odometry):
    p = msg.pose.pose.position
    yaw = self._yaw_from_quat(msg.pose.pose.orientation)
    self._handle_pose(self._stamp_ns(msg.header.stamp), p.x, p.y, p.z, yaw)

  def _cb_pwcs(self, msg: PoseWithCovarianceStamped):
    p = msg.pose.pose.position
    yaw = self._yaw_from_quat(msg.pose.pose.orientation)
    self._handle_pose(self._stamp_ns(msg.header.stamp), p.x, p.y, p.z, yaw)

  def _report(self):
    # 代表速度取窗口内 v_med
    v_med = self.last_v_med
    self.get_logger().info(
      "CSV=%s | active=%s | straight=%s (dir_var_deg=%.2f <= %.2f) | uniform=%s "
      "(cv=%.2f%% <= %.2f%% or |a|_med=%.3f <= %.3f) | v~%.3f m/s (std=%.3f) | a_inst=%.3f"
      % (
        os.path.basename(self.csv_path),
        self.test_active,
        self.last_dir_var_deg < self.dir_var_max, self.last_dir_var_deg, self.dir_var_max,
        self.last_uniform_ok,
        self.last_cv*100.0, self.uniform_cv_max*100.0, self.last_acc_abs_med, self.uniform_accel_abs_max,
        v_med, self.last_v_std, self.last_acc_inst_abs
      )
    )

  def destroy_node(self):
    try:
      if hasattr(self, "f") and self.f:
        self.f.close()
    finally:
      super().destroy_node()

def main(args=None):
  rclpy.init(args=args)
  node = IntelligentTrackingErrorMeasurer()
  try:
    rclpy.spin(node)
  except KeyboardInterrupt:
    pass
  finally:
    node.destroy_node()
    rclpy.shutdown()

if __name__ == "__main__":
  main()