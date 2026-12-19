#!/usr/bin/env python3
# carla_update_vehicle_handler.py (modified)

import os
import time
import math
import traceback

import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.exceptions import ParameterAlreadyDeclaredException

from builtin_interfaces.msg import Time as RosTime
from std_msgs.msg import Header
from sensor_msgs.msg import TimeReference
from geometry_msgs.msg import PoseWithCovarianceStamped
from transforms3d.euler import quat2euler

import carla
import setproctitle


setproctitle.setproctitle('python_update_vehicle')


def to_ros_time_from_ns(ns: int) -> RosTime:
    t = RosTime()
    t.sec = int(ns // 1_000_000_000)
    t.nanosec = int(ns % 1_000_000_000)
    return t


class BridgeHelpers(object):
    @staticmethod
    def get_agent_actor(world, role_name: str):
        actors = world.get_actors().filter("vehicle.*")
        if actors is not None:
            for car in actors:
                role = car.attributes.get('role_name', '')
                if role == role_name:
                    return car
        return None


class CarlaUpdateVehicleHandler(Node):
    """
    订阅真实车辆位姿，强制刷新 CARLA 车辆位姿。
    发布两类时间事件（均在本机单调时钟域）：
      - /fsm_sandbox/timing/r2v_ingest:  τ_G（采纳外部真值）
      - /fsm_sandbox/timing/r2v_write_tail: τ_write_tail（set_transform 写入完成），带 corr_id 和可选 target_frame_hint
    注意：不发布“帧边界”事件，帧边界由独立监听节点给出。
    """

    def __init__(self, role_name: str = "pygame_adtruck"):
        super().__init__('CarlaUpdateVehicleHandler_Node')

        try:
            self.declare_parameter('use_sim_time', False)
        except ParameterAlreadyDeclaredException:
            pass
        self.set_parameters([Parameter('use_sim_time', Parameter.Type.BOOL, False)])

        # 连接 CARLA
        self.client = carla.Client('localhost', 2000)
        self.client.set_timeout(10.0)
        self.world = self.client.get_world()

        self.agent_role_name = role_name
        self.ego_vehicle = BridgeHelpers.get_agent_actor(self.world, self.agent_role_name)
        if self.ego_vehicle is None:
            raise RuntimeError(f"Ego vehicle with role_name='{self.agent_role_name}' not found. Make sure it is spawned!")

        # 闭环联调模式：保留 CARLA 物理以维持现有车辆速度反馈，同时由
        # R2V 按外部位姿持续校正 actor。仅在诊断时显式设置
        # MMRHP_R2V_FORCE_EXTERNAL_POSE=0 才关闭位姿校正定时器。
        self.force_external_pose = os.environ.get(
            "MMRHP_R2V_FORCE_EXTERNAL_POSE", "1"
        ).strip().lower() in {"1", "true", "yes", "on"}
        if self.force_external_pose:
            try:
                self.ego_vehicle.set_autopilot(False)
                self.ego_vehicle.set_simulate_physics(True)
                self.get_logger().warning(
                    "[VehicleFollower] FORCE_EXTERNAL_POSE enabled: "
                    "CARLA physics enabled with continuous R2V pose correction"
                )
            except Exception as e:
                raise RuntimeError(f"failed to configure CARLA actor pose correction: {e}") from e

        # 输入位姿话题（来自真实车/外部系统）
        self.topic_name = "/real_world/follow_adtruck/transformed_with_covariance"
        self.subscription = self.create_subscription(
            PoseWithCovarianceStamped,
            self.topic_name,
            self.update_vehicle_handler_callback,
            10
        )
        self.get_logger().info(f"[VehicleFollower] Subscribed to topic: {self.topic_name}")

        # 发布时间事件
        self.ingest_pub = self.create_publisher(TimeReference, '/fsm_sandbox/timing/r2v_ingest', 10)
        self.write_tail_pub = self.create_publisher(TimeReference, '/fsm_sandbox/timing/r2v_write_tail', 10)

        # 控制频度
        self.force_refresh = True
        self.position_threshold_m = 0.005
        self.yaw_threshold_deg = 0.5
        self.min_update_interval_s = 0.0
        self._last_update_monotonic = 0.0
        self._last_applied_pose = None
        self._last_external_pose_monotonic = None
        self.force_refresh_rate_hz = 50.0
        self.force_refresh_count = 0

        # 序列号（corr_id）
        self.corr_seq = 0
        self.write_count = 0
        self.log_interval = 100

        # 强制模式下独立于输入回调重复写入最后一帧。外部位姿短时断流时，
        # CARLA 保持在最后一帧真实位置，不再继续执行仿真控制向前运动。
        self.force_refresh_timer = None
        if self.force_external_pose:
            self.force_refresh_timer = self.create_timer(
                1.0 / self.force_refresh_rate_hz,
                self.force_refresh_last_pose,
            )

    def force_refresh_last_pose(self):
        if self._last_applied_pose is None:
            return
        now = time.monotonic()
        if (
            self._last_external_pose_monotonic is not None
            and now - self._last_external_pose_monotonic
            <= 1.5 / self.force_refresh_rate_hz
        ):
            return
        try:
            self.ego_vehicle.set_transform(self._last_applied_pose)
            self.force_refresh_count += 1
            if self.force_refresh_count == 1 or self.force_refresh_count % 250 == 0:
                self.get_logger().info(
                    "[VehicleFollower] forced last-pose refresh #%d at %.1f Hz"
                    % (self.force_refresh_count, self.force_refresh_rate_hz)
                )
        except Exception as e:
            self.get_logger().warn(f"forced set_transform failed: {e}")

    def apply_control_50hz(self):
        try:
            if self.ego_vehicle is not None:
                self.ego_vehicle.apply_control(
                    carla.VehicleControl(throttle=0.0, brake=1.0, steer=0.0)
                )
        except Exception as e:
            self.get_logger().warn(f"apply_control failed: {e}")

    def update_vehicle_handler_callback(self, msg: PoseWithCovarianceStamped):
        # τ_G：采纳外部姿态（单调时钟）
        tau_g_ns = time.monotonic_ns()
        self._last_external_pose_monotonic = tau_g_ns / 1_000_000_000.0
        self.corr_seq += 1
        corr_id = self.corr_seq

        # 发布 ingest 事件
        ingest_evt = TimeReference()
        ingest_evt.header = Header()
        ingest_evt.header.stamp = msg.header.stamp  # 诊断用途
        ingest_evt.header.frame_id = f"corr:{corr_id}"
        ingest_evt.time_ref = to_ros_time_from_ns(tau_g_ns)
        ingest_evt.source = "r2v_ingest;clock=MONOTONIC;v=1"
        self.ingest_pub.publish(ingest_evt)

        # 组装CARLA姿态
        new_pose = carla.Transform()
        new_pose.location.x = msg.pose.pose.position.x
        new_pose.location.y = -msg.pose.pose.position.y
        new_pose.location.z = msg.pose.pose.position.z
        q = msg.pose.pose.orientation
        roll, pitch, yaw = quat2euler([q.w, q.x, q.y, q.z])
        new_pose.rotation.roll = math.degrees(roll)
        new_pose.rotation.pitch = math.degrees(pitch)
        new_pose.rotation.yaw = -math.degrees(yaw)

        # 变化阈值+限速（默认 force_refresh=True：每条消息都强制 set_transform）
        if not self.force_refresh:
            if (self._last_applied_pose is not None) and (not self._is_pose_changed(new_pose, self._last_applied_pose)):
                return
            now_mono = time.monotonic()
            if self.min_update_interval_s > 0.0 and (now_mono - self._last_update_monotonic) < self.min_update_interval_s:
                return
            self._last_update_monotonic = now_mono

        # 写入（set_transform）
        try:
            self.ego_vehicle.set_transform(new_pose)
            self._last_applied_pose = new_pose
            self.write_count += 1
            if self.write_count == 1 or self.write_count % self.log_interval == 0:
                self.get_logger().info(
                    "[VehicleFollower] set_transform #%d role=%s x=%.3f y=%.3f z=%.3f yaw=%.2f"
                    % (
                        self.write_count,
                        self.agent_role_name,
                        new_pose.location.x,
                        new_pose.location.y,
                        new_pose.location.z,
                        new_pose.rotation.yaw,
                    )
                )
        except Exception as e:
            self.get_logger().warn(f"set_transform failed: {e}")
            return

        # τ_write_tail：写入完成（单调时钟）
        tau_wt_ns = time.monotonic_ns()

        # 可选：给出 target_frame 的提示（不作为帧边界时间戳）
        target_frame_hint = None
        try:
            snap = self.world.get_snapshot()
            # 写入在帧k尾部执行，通常生效在下一帧k+1
            target_frame_hint = snap.frame + 1
        except Exception:
            pass

        wt_evt = TimeReference()
        wt_evt.header = Header()
        # header.stamp 用输入消息时间作诊断；frame_id 放 corr 与 frame hint
        if target_frame_hint is not None:
            wt_evt.header.frame_id = f"corr:{corr_id};target_frame:{target_frame_hint}"
        else:
            wt_evt.header.frame_id = f"corr:{corr_id}"
        wt_evt.header.stamp = msg.header.stamp
        wt_evt.time_ref = to_ros_time_from_ns(tau_wt_ns)
        wt_evt.source = "r2v_write_tail;clock=MONOTONIC;v=1"
        self.write_tail_pub.publish(wt_evt)

    def _is_pose_changed(self, new_pose: carla.Transform, old_pose: carla.Transform) -> bool:
        dx = new_pose.location.x - old_pose.location.x
        dy = new_pose.location.y - old_pose.location.y
        dz = new_pose.location.z - old_pose.location.z
        position_diff = math.sqrt(dx*dx + dy*dy + dz*dz)
        yaw_diff = abs(new_pose.rotation.yaw - old_pose.rotation.yaw)
        while yaw_diff > 180.0:
            yaw_diff -= 360.0
        return (position_diff > self.position_threshold_m) or (abs(yaw_diff) > self.yaw_threshold_deg)

    def run(self):
        rclpy.spin(self)

    def stop(self):
        try:
            self.destroy_node()
        except Exception:
            pass
        try:
            rclpy.shutdown()
        except Exception:
            pass


def main():
    rclpy.init(args=None)
    role_name = os.environ.get('VEHICLE_ROLE_NAME', 'pygame_adtruck')
    node = None
    try:
        node = CarlaUpdateVehicleHandler(role_name)
        node.run()
    except KeyboardInterrupt:
        if node is not None:
            node.get_logger().info("KeyboardInterrupt: stopping")
    except Exception as e:
        if node is not None:
            node.get_logger().fatal(f"Exception: {e}")
        traceback.print_exc()
    finally:
        if node is not None:
            node.stop()


if __name__ == "__main__":
    main()
