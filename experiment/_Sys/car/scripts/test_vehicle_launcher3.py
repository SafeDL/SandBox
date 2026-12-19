import os
import cv2
import sys
import time
import signal
import pygame
import random
import importlib
import traceback
import threading
import math
import bisect
from collections import deque

import carla
import rclpy
from cv_bridge import CvBridge
from sensor_msgs.msg import Image
from leaderboard.envs.sensor_interface import SensorReceivedNoData
from leaderboard.autoagents.agent_wrapper import AgentWrapper, AgentError
from srunner.scenariomanager.timer import GameTime
from srunner.scenariomanager.watchdog import Watchdog
from srunner.scenariomanager.carla_data_provider import CarlaDataProvider
from geometry_msgs.msg import PoseWithCovarianceStamped, TwistStamped
from transforms3d.euler import quat2euler
from rclpy.node import Node 
from std_msgs.msg import Header
from rosgraph_msgs.msg import Clock
from rclpy.parameter import Parameter
import numpy as np


class BridgeHelpers(object):
    @staticmethod
    def get_agent_actor(world, role_name):
        actors = world.get_actors().filter("vehicle.*")
        for car in actors:
            if car.attributes["role_name"] == role_name:
                return car
        return None


def wrap_angle(angle):
    """将角度规范化到[-π, π]区间"""
    while angle > math.pi:
        angle -= 2 * math.pi
    while angle < -math.pi:
        angle += 2 * math.pi
    return angle


class HILKinematicsCalculator:
    """HIL运动学计算器：基于真实位姿计算速度和加速度"""
    
    def __init__(self, history_size=10):
        self.pose_history = deque(maxlen=history_size)
        self.velocity_history = deque(maxlen=history_size-1)
        
    def add_pose(self, wall_time_ns, transform):
        """添加新的位姿数据"""
        self.pose_history.append((wall_time_ns, transform))
        
        # 计算速度（需要至少2个位姿点）
        if len(self.pose_history) >= 2:
            self._calculate_velocity()
            
    def _calculate_velocity(self):
        """计算线性和角速度"""
        if len(self.pose_history) < 2:
            return
            
        t1, pose1 = self.pose_history[-2]
        t2, pose2 = self.pose_history[-1]
        
        dt = (t2 - t1) / 1e9  # 转换为秒
        if dt <= 0:
            return
            
        # 线性速度计算（CARLA坐标系）
        dx = pose2.location.x - pose1.location.x
        dy = pose2.location.y - pose1.location.y
        dz = pose2.location.z - pose1.location.z
        
        linear_vel = carla.Vector3D(dx/dt, dy/dt, dz/dt)
        
        # 角速度计算（处理角度跳跃）
        dyaw = wrap_angle(math.radians(pose2.rotation.yaw - pose1.rotation.yaw))
        angular_vel = dyaw / dt
        
        self.velocity_history.append((t2, linear_vel, angular_vel))
        
    def get_current_velocity(self):
        """获取当前速度（CARLA坐标系）"""
        if not self.velocity_history:
            return carla.Vector3D(0, 0, 0), 0.0
        return self.velocity_history[-1][1], self.velocity_history[-1][2]
        
    def get_current_acceleration(self):
        """获取当前加速度（CARLA坐标系）"""
        if len(self.velocity_history) < 2:
            return carla.Vector3D(0, 0, 0), 0.0
            
        t1, vel1, avel1 = self.velocity_history[-2]
        t2, vel2, avel2 = self.velocity_history[-1]
        
        dt = (t2 - t1) / 1e9
        if dt <= 0:
            return carla.Vector3D(0, 0, 0), 0.0
            
        # 线性加速度
        linear_acc = carla.Vector3D(
            (vel2.x - vel1.x) / dt,
            (vel2.y - vel1.y) / dt,
            (vel2.z - vel1.z) / dt
        )
        
        # 角加速度
        angular_acc = wrap_angle(avel2 - avel1) / dt
        
        return linear_acc, angular_acc


class CausalPoseSelector:
    """因果约束的位姿选择器"""
    
    def __init__(self, dt=0.033, max_extrapolation_frames=2):
        self.dt = dt
        self.max_extrapolation_ns = int(max_extrapolation_frames * dt * 1e9)
        
    def select_pose(self, pose_buffer, target_time_ns):
        """
        选择位姿，遵循因果约束：
        1. 优先选择不晚于target_time的最新样本
        2. 如果有前后样本，进行插值
        3. 限制外推范围
        """
        if not pose_buffer:
            return None
            
        # 按时间排序
        sorted_poses = sorted(pose_buffer, key=lambda x: x[0])
        times = [p[0] for p in sorted_poses]
        
        # 使用二分查找
        idx = bisect.bisect_right(times, target_time_ns)
        
        if idx == 0:
            # 所有样本都在未来
            earliest_time, earliest_pose = sorted_poses[0]
            time_diff_ns = earliest_time - target_time_ns
            
            if time_diff_ns <= self.max_extrapolation_ns:
                # 外推到过去（有限范围内）
                return self._extrapolate_pose(sorted_poses[0], sorted_poses[1] if len(sorted_poses) > 1 else None, 
                                            target_time_ns, backward=True)
            else:
                # 超出外推范围，使用最早样本
                return earliest_pose
                
        elif idx == len(times):
            # 所有样本都在过去
            latest_time, latest_pose = sorted_poses[-1]
            time_diff_ns = target_time_ns - latest_time
            
            if time_diff_ns <= self.max_extrapolation_ns:
                # 外推到未来（有限范围内）
                return self._extrapolate_pose(sorted_poses[-1], sorted_poses[-2] if len(sorted_poses) > 1 else None,
                                            target_time_ns, backward=False)
            else:
                # 超出外推范围，使用最新样本（ZOH）
                return latest_pose
        else:
            # 有前后样本，进行插值
            before = sorted_poses[idx-1]
            after = sorted_poses[idx]
            return self._interpolate_pose(before, after, target_time_ns)
    
    def _interpolate_pose(self, before, after, target_time_ns):
        """线性插值位姿"""
        t1, pose1 = before
        t2, pose2 = after
        
        if t2 == t1:
            return pose1
            
        alpha = (target_time_ns - t1) / (t2 - t1)
        alpha = max(0, min(1, alpha))  # 限制在[0,1]
        
        # 插值位置
        x = pose1.location.x + alpha * (pose2.location.x - pose1.location.x)
        y = pose1.location.y + alpha * (pose2.location.y - pose1.location.y)
        z = pose1.location.z + alpha * (pose2.location.z - pose1.location.z)
        
        # 插值角度（处理wrap）
        yaw1 = math.radians(pose1.rotation.yaw)
        yaw2 = math.radians(pose2.rotation.yaw)
        dyaw = wrap_angle(yaw2 - yaw1)
        yaw = yaw1 + alpha * dyaw
        
        # 创建插值后的Transform
        result = carla.Transform()
        result.location = carla.Location(x, y, z)
        result.rotation = carla.Rotation(
            roll=pose1.rotation.roll + alpha * (pose2.rotation.roll - pose1.rotation.roll),
            pitch=pose1.rotation.pitch + alpha * (pose2.rotation.pitch - pose1.rotation.pitch),
            yaw=math.degrees(yaw)
        )
        
        return result
    
    def _extrapolate_pose(self, base_pose, ref_pose, target_time_ns, backward=False):
        """外推位姿（有限范围内）"""
        if ref_pose is None:
            return base_pose[1]  # 无法外推，返回基准位姿
            
        t_base, pose_base = base_pose
        t_ref, pose_ref = ref_pose
        
        if t_base == t_ref:
            return pose_base
            
        # 计算速度
        dt = (t_base - t_ref) / 1e9
        vx = (pose_base.location.x - pose_ref.location.x) / dt
        vy = (pose_base.location.y - pose_ref.location.y) / dt
        vz = (pose_base.location.z - pose_ref.location.z) / dt
        
        vyaw = wrap_angle(math.radians(pose_base.rotation.yaw - pose_ref.rotation.yaw)) / dt
        
        # 外推时间
        dt_extrap = (target_time_ns - t_base) / 1e9
        
        # 外推位姿
        result = carla.Transform()
        result.location = carla.Location(
            pose_base.location.x + vx * dt_extrap,
            pose_base.location.y + vy * dt_extrap,
            pose_base.location.z + vz * dt_extrap
        )
        
        new_yaw = math.radians(pose_base.rotation.yaw) + vyaw * dt_extrap
        result.rotation = carla.Rotation(
            roll=pose_base.rotation.roll,
            pitch=pose_base.rotation.pitch,
            yaw=math.degrees(wrap_angle(new_yaw))
        )
        
        return result


class EgoVehicleLauncher(Node):
    def __init__(self):
        super().__init__('ego_vehicle_launcher')

        self.local_host = os.environ["SIMULATOR_LOCAL_HOST"]
        self.port = int(os.environ["SIMULATOR_PORT"])
        self.agent_role_name = os.environ["AGENT_ROLE_NAME"].replace("-", "_")
        self.agent_model_type = os.environ["AGENT_MODEL_TYPE"]
        self.map_name = os.environ["FREE_MAP_NAME"]
        
        # HIL模式检查
        self.hil_mode = os.environ.get("HIL_MODE", "true").lower() == "true"
        
        if self.hil_mode:
            # 订阅初始位姿（注意：这里假设是CARLA坐标系，不再做坐标转换）
            self.subscription = self.create_subscription(
                PoseWithCovarianceStamped,
                '/real_world/follow_adtruck/transformed_with_covariance_initial',
                self.initial_pose_callback,
                10)
        
        self.world = None
        self.pose_initialized = False
        self.spawn_point = None

    def initial_pose_callback(self, msg):
        """接收初始位姿用于车辆生成（假设已经是CARLA坐标系）"""
        self.get_logger().info(f"Initial pose received: x={msg.pose.pose.position.x}, y={msg.pose.pose.position.y}, z={msg.pose.pose.position.z}")
        
        # 注意：假设topic中的数据已经是CARLA坐标系，不再做转换
        self.spawn_point = carla.Transform()
        self.spawn_point.location.x = msg.pose.pose.position.x
        self.spawn_point.location.y = msg.pose.pose.position.y  # 不翻转
        self.spawn_point.location.z = msg.pose.pose.position.z

        orientation_q = msg.pose.pose.orientation
        roll, pitch, yaw = quat2euler([orientation_q.w, orientation_q.x, orientation_q.y, orientation_q.z])
        self.spawn_point.rotation.roll = math.degrees(roll)
        self.spawn_point.rotation.pitch = math.degrees(pitch)
        self.spawn_point.rotation.yaw = math.degrees(yaw)  # 不翻转

        self.pose_initialized = True

    def load_vehicle(self):
        """加载车辆"""
        self.client = carla.Client(self.local_host, self.port)
        self.client.set_timeout(20)
        self.world = self.client.get_world()
        CarlaDataProvider.set_world(self.world)
        CarlaDataProvider.set_client(self.client)

        # HIL模式强制使用同步模式
        frame_rate = float(os.environ.get("AGENT_FRAME_RATE", "30"))
        settings = self.world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = 1.0 / frame_rate
        self.world.apply_settings(settings)
        
        self.get_logger().info(f"CARLA HIL mode: synchronous={settings.synchronous_mode}, frame_rate={frame_rate}Hz")

        if self.hil_mode:
            # 等待初始位姿
            timeout_count = 0
            while not self.pose_initialized and timeout_count < 30:  # 30秒超时
                self.get_logger().info("Waiting for initial pose...")
                rclpy.spin_once(self, timeout_sec=1.0)
                timeout_count += 1
                
            if not self.pose_initialized:
                self.get_logger().warn("Timeout waiting for initial pose, using default spawn point")
                spawn_points = self.world.get_map().get_spawn_points()
                self.spawn_point = random.choice(spawn_points) if spawn_points else carla.Transform()
        else:
            # 非HIL模式使用默认生成点
            spawn_points = self.world.get_map().get_spawn_points()
            self.spawn_point = random.choice(spawn_points) if spawn_points else carla.Transform()

        # 生成车辆
        if BridgeHelpers.get_agent_actor(CarlaDataProvider.get_world(), self.agent_role_name) is None:
            red = str(random.randint(0, 255))
            blue = str(random.randint(0, 255))
            green = str(random.randint(0, 255))
            ego_vehicle_color = ",".join([red, blue, green])

            CarlaDataProvider.request_new_actor(
                self.agent_model_type, 
                self.spawn_point, 
                self.agent_role_name, 
                color=ego_vehicle_color
            )
            self.get_logger().info(f"Vehicle {self.agent_role_name} spawned")
        else:
            CarlaDataProvider.cleanup()
            raise RuntimeError(f"The vehicle {self.agent_role_name} has been spawned!")

        return self.client

    def cleanup(self):
        if hasattr(self, 'client'):
            self.client = None
        vehicle = BridgeHelpers.get_agent_actor(CarlaDataProvider.get_world(), self.agent_role_name)
        if vehicle is not None:
            vehicle.destroy()
        CarlaDataProvider.cleanup()


class EgoVehicleLoop(object):
    def __init__(self, role_name):
        self.start_game_time = None
        self.start_system_time = None
        self.debug_mode = False
        self.agent = None
        self.ego_vehicle = None
        self.running = False
        self.agent_vis = None
        self.timestamp_last_run = 0.0
        self.timeout = 20.0
        self.role_name = role_name
        watchdog_timeout = max(5, self.timeout - 2)
        agent_timeout = watchdog_timeout - 1
        self.agent_watchdog = Watchdog(agent_timeout)
    
    def stop_loop(self):
        self.running = False
    
    def tick_agent(self, timestamp, camera_snapshots):
        """
        HIL模式下的tick处理：
        1. 更新GameTime和CarlaDataProvider
        2. 执行agent（发布传感器数据，但不发布/clock，由主循环发布）
        3. HIL模式下不应用控制
        """
        if not self.running:
            return
            
        # 避免重复处理同一帧
        if self.timestamp_last_run >= timestamp.elapsed_seconds:
            return

        self.timestamp_last_run = timestamp.elapsed_seconds

        # 时间对齐
        GameTime.on_carla_tick(timestamp)
        CarlaDataProvider.on_carla_tick()

        try:
            # 执行agent（内部会发布传感器，但/clock由主循环统一发布）
            ego_action = self.agent()
            
            if os.environ.get("CONTROL_MODE") == "pygame":
                self.agent_vis.control = ego_action
            self.agent_vis.run(camera_snapshots[0], camera_snapshots[1], camera_snapshots[2])
            
        except SensorReceivedNoData as e:
            raise RuntimeError(e)
        except Exception as e:
            raise AgentError(e)
        
        # HIL模式下不应用控制（车辆由真实位姿驱动）
        hil_mode = os.environ.get("HIL_MODE", "true").lower() == "true"
        if not hil_mode:
            if os.environ.get("CONTROL_MODE") != "pygame":
                self.ego_vehicle.apply_control(ego_action)

        if BridgeHelpers.get_agent_actor(CarlaDataProvider.get_world(), self.role_name) is None:
            self.running = False


class EgoVehicleHandler(object):
    def __init__(self, client=None):
        self.client = client
        self.agent_role_name = os.environ["AGENT_ROLE_NAME"].replace("-", "_")
        
        # HIL模式配置
        self.hil_mode = os.environ.get("HIL_MODE", "true").lower() == "true"
        self.clock_owner = os.environ.get("HIL_CLOCK_OWNER", "true").lower() == "true"
        self.frame_rate = float(os.environ.get("AGENT_FRAME_RATE", "30"))
        self.dt = 1.0 / self.frame_rate
        
        # 加载agent
        agent_path = os.environ["TEAM_AGENT"]
        module_name = os.path.basename(agent_path).split(".")[0]
        sys.path.insert(0, os.path.dirname(agent_path))
        module_agent = importlib.import_module(module_name)
        agent_class_name = getattr(module_agent, "get_entry_point")()
        self.agent_instance = getattr(module_agent, agent_class_name)("")
        self.agent_wrapper = AgentWrapper(self.agent_instance)
        
        # 获取ego车辆
        self.ego_vehicle = BridgeHelpers.get_agent_actor(CarlaDataProvider.get_world(), self.agent_role_name)
        print(f"ego_vehicle is: {self.ego_vehicle}")
        
        if self.ego_vehicle is not None:
            print("Ego Vehicle:", self.ego_vehicle.attributes["role_name"])
            self.agent_wrapper.setup_sensors(self.ego_vehicle, False)
            
            # HIL模式：关闭物理模拟
            if self.hil_mode:
                self.ego_vehicle.set_simulate_physics(False)
                print("HIL Mode: Physics simulation disabled for ego vehicle")
            else:
                self.ego_vehicle.set_simulate_physics(True)
        else:
            print(f"Can't Load Ego Vehicle {self.agent_role_name}!! Agent will exit.")
            CarlaDataProvider.cleanup()
            self.agent_wrapper.cleanup()
            if self.agent_instance:
                self.agent_instance.destroy()
                self.agent_instance = None
            raise Exception("Can't initialize agent ego_vehicle!")
        
        # HIL位姿处理系统
        if self.hil_mode:
            self._setup_hil_pose_system()
        
        # /clock发布者（如果我们是时钟主控）
        if self.clock_owner and self.hil_mode:
            self._setup_clock_publisher()
        
        self.agent_vis = EgoVehicleTerminal(client)

    def _setup_clock_publisher(self):
        """设置/clock发布者"""
        self.clock_node = rclpy.create_node("hil_clock_publisher")
        # 强制使用wall time
        self.clock_node.set_parameters([Parameter('use_sim_time', Parameter.Type.BOOL, False)])
        
        self.clock_pub = self.clock_node.create_publisher(Clock, '/clock', 10)
        print("HIL Clock publisher initialized - this node is the /clock owner")

    def _setup_hil_pose_system(self):
        """设置HIL位姿处理系统"""
        # 创建ROS2节点用于位姿订阅
        self.pose_node = rclpy.create_node("hil_pose_buffer")
        # 强制使用wall time，确保header.stamp是墙钟时间
        self.pose_node.set_parameters([Parameter('use_sim_time', Parameter.Type.BOOL, False)])
        
        # 线程安全的位姿缓冲
        self._pose_lock = threading.Lock()
        self._pose_buffer = deque(maxlen=100)  # 使用deque更高效
        
        # 运动学计算器和位姿选择器
        self.kinematics_calc = HILKinematicsCalculator(history_size=10)
        self.pose_selector = CausalPoseSelector(dt=self.dt, max_extrapolation_frames=2)
        
        # 速度发布器（发布到CARLA坐标系，明确标注frame_id）
        self.velocity_pub = self.pose_node.create_publisher(
            TwistStamped, 
            f'/carla/{self.agent_role_name}/velocity', 
            10
        )
        
        # 统计计数器
        self.pose_stats = {
            'received': 0,
            'applied': 0,
            'interpolated': 0,
            'extrapolated': 0,
            'zoh': 0,
            'rejected_future': 0
        }
        
        def _pose_callback(msg):
            """位姿回调函数（假设数据已经是CARLA坐标系）"""
            # 检查时间戳合理性（确保是墙钟时间）
            msg_time_s = msg.header.stamp.sec + msg.header.stamp.nanosec / 1e9
            wall_time_s = time.time()
            
            if abs(msg_time_s - wall_time_s) > 10.0:  # 超过10秒差异认为可能是仿真时间
                print(f"[HIL] Warning: Pose timestamp seems to be sim time, not wall time. "
                      f"Diff: {abs(msg_time_s - wall_time_s):.1f}s")
                # 可以选择拒绝或使用当前墙钟时间
                wall_ns = time.time_ns()
            else:
                wall_ns = msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec
            
            # 坐标转换：假设已经是CARLA坐标系，不再转换
            tf = carla.Transform()
            tf.location.x = msg.pose.pose.position.x
            tf.location.y = msg.pose.pose.position.y  # 不翻转
            tf.location.z = msg.pose.pose.position.z
            
            q = msg.pose.pose.orientation
            roll, pitch, yaw = quat2euler([q.w, q.x, q.y, q.z])
            tf.rotation.roll = math.degrees(roll)
            tf.rotation.pitch = math.degrees(pitch)
            tf.rotation.yaw = math.degrees(yaw)  # 不翻转
            
            # 线程安全地更新缓冲
            with self._pose_lock:
                self._pose_buffer.append((wall_ns, tf))
            
            # 更新运动学计算
            self.kinematics_calc.add_pose(wall_ns, tf)
            self.pose_stats['received'] += 1
            
            # 发布速度信息
            self._publish_velocity(msg.header.stamp)
        
        # 订阅真实位姿
        self.pose_sub = self.pose_node.create_subscription(
            PoseWithCovarianceStamped,
            '/real_world/follow_adtruck/transformed_with_covariance',
            _pose_callback,
            10
        )
        
        # 后台spin ROS2节点
        self._pose_spin_thread = threading.Thread(
            target=self._spin_pose_node, 
            daemon=True
        )
        self._pose_spin_thread.start()
        
        # 等待初始位姿数据
        print("HIL: Waiting for initial pose data...")
        start_wait = time.time()
        while len(self._pose_buffer) == 0 and time.time() - start_wait < 10.0:
            time.sleep(0.1)
            
        if len(self._pose_buffer) > 0:
            print(f"HIL pose system initialized. Subscribed to: /real_world/follow_adtruck/transformed_with_covariance")
        else:
            print("HIL: Warning - No initial pose received, will use ZOH when data arrives")

    def _spin_pose_node(self):
        """后台spin位姿节点"""
        try:
            rclpy.spin(self.pose_node)
        except Exception as e:
            print(f"Pose node spin error: {e}")

    def _publish_velocity(self, stamp):
        """发布速度信息（CARLA坐标系）"""
        linear_vel, angular_vel = self.kinematics_calc.get_current_velocity()
        
        twist_msg = TwistStamped()
        twist_msg.header.stamp = stamp
        twist_msg.header.frame_id = f"carla_{self.agent_role_name}_base_link"  # 明确标注CARLA坐标系
        
        # CARLA坐标系的速度（x前，y右，z上）
        twist_msg.twist.linear.x = linear_vel.x
        twist_msg.twist.linear.y = linear_vel.y
        twist_msg.twist.linear.z = linear_vel.z
        
        # 角速度
        twist_msg.twist.angular.z = angular_vel
        
        self.velocity_pub.publish(twist_msg)

    def _publish_clock(self, timestamp):
        """发布/clock"""
        if not self.clock_owner:
            return
            
        t = timestamp.elapsed_seconds
        sec = int(t)
        nsec = int((t - sec) * 1e9)
        
        clock_msg = Clock()
        clock_msg.clock.sec = sec
        clock_msg.clock.nanosec = nsec
        
        self.clock_pub.publish(clock_msg)

    def _select_pose_for_time_ns(self, target_time_ns):
        """
        为目标时间选择最佳位姿（因果约束+插值）
        """
        with self._pose_lock:
            if not self._pose_buffer:
                return None, "no_data"
                
            # 转换为列表用于选择器
            pose_list = list(self._pose_buffer)
            
        result = self.pose_selector.select_pose(pose_list, target_time_ns)
        
        # 简单分类统计（根据选择器内部逻辑）
        if result is not None:
            self.pose_stats['applied'] += 1
            return result, "success"
        else:
            return None, "failed"

    def run_agent(self):
        """
        HIL主循环：
        时序：tick → clock → sensor → setTransform（方案B：下一帧生效）
        使用monotonic时钟对齐
        """
        try:
            self.agent_loop = EgoVehicleLoop(self.agent_role_name)
            self.agent_loop.agent = self.agent_wrapper
            self.agent_loop.ego_vehicle = self.ego_vehicle
            self.agent_loop.start_system_time = time.time()
            self.agent_loop.start_game_time = GameTime.get_time()
            self.agent_loop.role_name = self.agent_role_name
            self.agent_loop.running = True
            self.agent_loop.agent_vis = self.agent_vis
            
            # 使用monotonic时钟
            frame_idx = 0
            target_mono_time = None  # 第一帧后对齐
            
            if self.hil_mode:
                print(f"HIL Mode: Starting main loop with frame rate {self.frame_rate}Hz")
                print(f"Clock owner: {self.clock_owner}")
            
            while self.agent_loop.running:
                # 防止UI未响应
                pygame.event.pump()
                
                world = CarlaDataProvider.get_world()
                if not world:
                    time.sleep(0.01)
                    continue

                settings = world.get_settings()
                try:
                    # HIL模式强制同步
                    if self.hil_mode and not settings.synchronous_mode:
                        settings.synchronous_mode = True
                        settings.fixed_delta_seconds = self.dt
                        world.apply_settings(settings)
                        print("HIL: Force enabled synchronous mode")

                    # 1) 推进一帧
                    frame_id = world.tick(1.0)
                    snapshot = world.get_snapshot()
                    if snapshot is None or snapshot.frame != frame_id:
                        continue

                except RuntimeError as e:
                    print(f"World tick error: {e}")
                    continue

                # 首帧对齐monotonic时钟
                if target_mono_time is None:
                    target_mono_time = time.monotonic()
                    print(f"HIL: First frame aligned to monotonic time")

                # 2) 发布/clock（如果我们是时钟主控）
                if self.clock_owner and self.hil_mode:
                    self._publish_clock(snapshot.timestamp)

                # 3) 执行agent（发布传感器数据）
                timestamp = snapshot.timestamp
                self.agent_loop.tick_agent(timestamp, self.agent_instance.get_camera_snapshots())

                # 4) HIL模式：本帧末尾set_transform（方案B：下一帧生效）
                if self.hil_mode and self.ego_vehicle is not None:
                    # 计算目标墙钟时间对应的monotonic时间
                    target_mono_time += self.dt
                    target_wall_ns = int(target_mono_time * 1e9)
                    
                    # 从缓冲中选择位姿
                    pose_to_apply, status = self._select_pose_for_time_ns(target_wall_ns)
                    if pose_to_apply is not None:
                        try:
                            self.ego_vehicle.set_transform(pose_to_apply)
                            
                            # 周期性调试信息
                            if frame_idx % 30 == 0:  # 每秒打印一次
                                linear_vel, angular_vel = self.kinematics_calc.get_current_velocity()
                                speed_kmh = math.sqrt(linear_vel.x**2 + linear_vel.y**2) * 3.6
                                print(f"[HIL] Frame {frame_idx}: Speed {speed_kmh:.1f}km/h, "
                                      f"Pose ({pose_to_apply.location.x:.2f}, "
                                      f"{pose_to_apply.location.y:.2f}, "
                                      f"{pose_to_apply.rotation.yaw:.1f}°), "
                                      f"Stats: {self.pose_stats}")
                                      
                        except Exception as e:
                            print(f"[HIL] set_transform failed: {e}")
                    else:
                        if frame_idx % 30 == 0:  # 避免日志刷屏
                            print(f"[HIL] No pose available for frame {frame_idx}, status: {status}")

                frame_idx += 1

                # 5) monotonic时钟对齐（维持RTF≈1.0）
                if self.hil_mode:
                    now_mono = time.monotonic()
                    sleep_sec = target_mono_time - now_mono
                    if sleep_sec > 0:
                        time.sleep(min(sleep_sec, 0.1))  # 降低上限，更精确
                    elif sleep_sec < -0.05:  # 超过50ms延迟时警告
                        if frame_idx % 30 == 0:  # 避免刷屏
                            print(f"[HIL] Warning: Running behind schedule by {-sleep_sec*1000:.1f}ms")
                
        except Exception as e:
            print(f"Agent loop error: {e}")
            traceback.print_exc()
    
    def stop_loop(self, signum, frame):
        if hasattr(self, 'agent_loop'):
            self.agent_loop.stop_loop()
    
    def cleanup(self):
        # 清理HIL系统
        if self.hil_mode:
            if hasattr(self, 'pose_node'):
                try:
                    self.pose_node.destroy_node()
                except:
                    pass
            if hasattr(self, 'clock_node'):
                try:
                    self.clock_node.destroy_node()
                except:
                    pass
        
        # 清理其他资源
        if self.client:
            self.client = None
        if hasattr(self, 'agent_wrapper'):
            self.agent_wrapper.cleanup()
        if hasattr(self, 'agent_vis'):
            self.agent_vis.stop()

        if self.ego_vehicle:
            self.ego_vehicle.destroy()
            self.ego_vehicle = None
        
        if hasattr(self, 'agent_instance') and self.agent_instance:
            self.agent_instance.destroy()
            self.agent_instance = None


class EgoVehicleTerminal(object):
    def __init__(self, client=None):
        self.agent_role_name = os.environ["AGENT_ROLE_NAME"].replace("-", "_")
        self.control_mode = os.environ["CONTROL_MODE"]
        self.tm_port = int(os.environ["TRAFFIC_MANAGER_PORT"])
        self.frame_rate = float(os.environ.get("AGENT_FRAME_RATE", "30"))
        self.client = client
        self.traffic_manager = None
        self.topic_base = "" if self.control_mode.lower() == "autoware" else "/carla/{}".format(self.agent_role_name)
        
        # HIL模式检查
        self.hil_mode = os.environ.get("HIL_MODE", "true").lower() == "true"
        
        pygame.init()
        self.screen_width = 600
        self.screen_height = 500
        self.screen = pygame.display.set_mode((self.screen_width, self.screen_height), pygame.RESIZABLE)
        pygame.display.set_caption(f"Ego-Vehicle {self.agent_role_name}'s terminal ({'HIL' if self.hil_mode else 'Normal'})")
        self.clock = pygame.time.Clock()
        self.autopilot = False
        
        # 初始化control
        self.control = carla.VehicleControl()
        
        self.throttle = False
        self.brake = False
        self.steer = None
        self.steer_cache = 0
        self.max_throttle = 0.15 if os.environ.get("RUNNING_MODE") == "record" else 0.5
        self.reverse_max_throttle = 0.25 if os.environ.get("RUNNING_MODE") == "record" else 0.5
        
        self.ego_vehicle = BridgeHelpers.get_agent_actor(CarlaDataProvider.get_world(), self.agent_role_name)
    
    def visualization(self, size=None, center_camera=None, back_camera=None, bev_camera=None):
        if center_camera is not None and back_camera is not None and bev_camera is not None:
            vis_camera = cv2.vconcat([center_camera, back_camera])
            vis_camera = cv2.hconcat([vis_camera, bev_camera])
        else:
            vis_camera = None
            if not self.hil_mode:  # HIL模式下传感器可能延迟，不报错
                print("No image received!")
        
        if vis_camera is not None:
            if size is not None:
                vis_camera = cv2.resize(vis_camera, size)
            image_surface = pygame.surfarray.make_surface(
                cv2.cvtColor(vis_camera, cv2.COLOR_BGR2RGB)
            )
            self.screen.blit(image_surface, (0, 0))
        else:
            # 显示HIL状态信息
            if self.hil_mode:
                font = pygame.font.Font(None, 36)
                text = font.render("HIL Mode - Vehicle driven by real pose", True, (255, 255, 255))
                self.screen.fill((50, 50, 50))
                self.screen.blit(text, (50, 50))
    
    def stop(self):
        self.ego_vehicle = None
        pygame.quit()

    def run(self, center_camera=None, back_camera=None, bev_camera=None):
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
            if event.type == pygame.VIDEORESIZE:
                size = event.size
                self.screen_width, self.screen_height = size
            
            if self.control is not None:
                if event.type == pygame.KEYDOWN:
                    # HIL模式下禁用autopilot切换
                    if not self.hil_mode:
                        if event.key == pygame.K_c:
                            print("Switching to autopilot control...")
                            self._enable_autopilot()

                        if event.key == pygame.K_p:
                            print("Switching to manual control...")
                            self._disable_autopilot()
                    else:
                        # HIL模式提示
                        if event.key == pygame.K_c or event.key == pygame.K_p:
                            print("[HIL Mode] Autopilot/manual control disabled. Vehicle driven by real pose data.")

                    # 手动控制键位（HIL模式下仅用于显示，不实际控制）
                    if event.key == pygame.K_UP or event.key == pygame.K_w:
                        self.throttle = True
                    if event.key == pygame.K_DOWN or event.key == pygame.K_s:
                        self.brake = True
                    if event.key == pygame.K_RIGHT or event.key == pygame.K_a:
                        self.steer = -1
                    if event.key == pygame.K_LEFT or event.key == pygame.K_d:
                        self.steer = 1
                        
                if event.type == pygame.KEYUP:
                    if event.key == pygame.K_UP or event.key == pygame.K_w:
                        self.throttle = False
                    if event.key == pygame.K_DOWN or event.key == pygame.K_s:
                        self.brake = False
                        self.control.reverse = False
                    if event.key == pygame.K_RIGHT or event.key == pygame.K_a:
                        self.steer = None
                    if event.key == pygame.K_LEFT or event.key == pygame.K_d:
                        self.steer = None
                
                # 处理控制逻辑（HIL模式下仅用于显示）
                self._update_control_state()
                
                # HIL模式下不应用控制
                if not self.autopilot and self.ego_vehicle and not self.hil_mode:
                    self.ego_vehicle.apply_control(self.control)
                    
        self.visualization((self.screen_height, self.screen_width), center_camera, back_camera, bev_camera)
        pygame.display.flip()

    def _enable_autopilot(self):
        """启用自动驾驶"""
        self.autopilot = True
        self.control.throttle = 0.0
        self.control.brake = 0.0
        if self.ego_vehicle:
            self.ego_vehicle.apply_control(self.control)
        
        if self.client is not None:
            self.traffic_manager = self.client.get_trafficmanager(self.tm_port)
            self.traffic_manager.set_global_distance_to_leading_vehicle(100.0)
            self.traffic_manager.set_random_device_seed(0)
            self.traffic_manager.set_synchronous_mode(True)
            settings = self.client.get_world().get_settings()
            settings.synchronous_mode = True
            settings.fixed_delta_seconds = 1.0 / self.frame_rate
            self.client.get_world().apply_settings(settings)
            
            if self.ego_vehicle:
                self.ego_vehicle.set_autopilot(True, self.traffic_manager.get_port())
        
    def _disable_autopilot(self):
        """禁用自动驾驶"""
        self.autopilot = False
        self.control.throttle = 0.0
        self.control.brake = 0.0
        if self.ego_vehicle:
            self.ego_vehicle.apply_control(self.control)
            
        if self.traffic_manager is not None and self.ego_vehicle:
            self.ego_vehicle.set_autopilot(False, self.traffic_manager.get_port())
        self.traffic_manager = None

    def _update_control_state(self):
        """更新控制状态"""
        if self.throttle:
            self.control.throttle = min(self.control.throttle + 0.1, self.max_throttle)
            self.control.gear = 1
            self.control.brake = False
        elif not self.brake:
            self.control.throttle = 0.0
        
        if self.brake and self.ego_vehicle:
            if self.ego_vehicle.get_velocity().length() < 0.01 and not self.control.reverse:
                self.control.brake = 0.0
                self.control.gear = 1
                self.control.reverse = True
                self.control.throttle = min(self.control.throttle + 0.1, self.max_throttle)
            elif self.control.reverse:
                self.control.throttle = min(self.control.throttle + 0.1, self.reverse_max_throttle)
            else:
                self.control.throttle = 0.0
                self.control.brake = min(self.control.brake + 0.3, 1)
        elif not self.throttle:
            self.control.brake = 0.0
        
        if self.steer is not None:
            if self.steer == 1:
                self.steer_cache += 0.03
            if self.steer == -1:
                self.steer_cache -= 0.03
            self.steer_cache = min(0.7, max(-0.7, self.steer_cache))
            self.control.steer = round(self.steer_cache, 1)
        else:
            if self.steer_cache > 0.0:
                self.steer_cache *= 0.2
            if self.steer_cache < 0.0:
                self.steer_cache *= 0.2
            if abs(self.steer_cache) < 0.01:
                self.steer_cache = 0.0
            self.control.steer = round(self.steer_cache, 1)


if __name__ == "__main__":
    rclpy.init(args=None)

    # HIL模式检查
    hil_mode = os.environ.get("HIL_MODE", "true").lower() == "true"
    clock_owner = os.environ.get("HIL_CLOCK_OWNER", "true").lower() == "true"
    
    if not hil_mode and os.environ.get("CONTROL_MODE") != "pygame" and os.environ.get("RUNNING_MODE") == "record":
        raise ValueError("Only in the pygame control mode, the running mode can be set to record!")
    
    print(f"Starting vehicle launcher in {'HIL' if hil_mode else 'Normal'} mode")
    if hil_mode:
        print(f"Clock owner: {clock_owner}")
        print("IMPORTANT: Ensure pose topic is in CARLA coordinate system!")
    
    ego_vehicle_launcher = EgoVehicleLauncher()
    client = ego_vehicle_launcher.load_vehicle()
    
    try:
        ego_vehicle_handler = EgoVehicleHandler(client)
    except Exception as e:
        ego_vehicle_launcher.cleanup()
        traceback.print_exc()
        rclpy.shutdown()
        sys.exit(1)

    old_handler = signal.signal(signal.SIGINT, ego_vehicle_handler.stop_loop)

    try:
        print(f"\n{'='*60}")
        print(f"HIL Vehicle Launcher Started")
        print(f"Mode: {'HIL (Real Pose Driven)' if hil_mode else 'Normal'}")
        print(f"Vehicle: {os.environ.get('AGENT_ROLE_NAME', 'Unknown')}")
        if hil_mode:
            print(f"Pose Source: /real_world/follow_adtruck/transformed_with_covariance")
            print(f"Clock Owner: {clock_owner}")
            print(f"Physics: Disabled")
            print(f"Control: Disabled (Pose-driven)")
            print(f"Coordinate System: CARLA (no conversion)")
        print(f"Frame Rate: {float(os.environ.get('AGENT_FRAME_RATE', '30'))}Hz")
        print(f"{'='*60}\n")
        
        ego_vehicle_handler.run_agent()
    except KeyboardInterrupt:
        print("\nReceived Ctrl+C, shutting down...")
    except Exception as e:
        print(f"Error during execution: {e}")
        traceback.print_exc()
    
    print(f"The vehicle named {os.environ.get('AGENT_ROLE_NAME', 'Unknown')} finished simulation!")

    signal.signal(signal.SIGINT, old_handler)
    ego_vehicle_handler.cleanup()
    ego_vehicle_launcher.cleanup()
    rclpy.shutdown()