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
from rclpy.executors import MultiThreadedExecutor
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

# 全局关闭标志
shutdown_flag = threading.Event()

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


def transform_pose_to_carla(msg_pose):
    """将pose消息转换为CARLA坐标系"""
    tf = carla.Transform()
    tf.location.x = msg_pose.position.x
    tf.location.y = -msg_pose.position.y
    tf.location.z = msg_pose.position.z

    q = msg_pose.orientation
    roll, pitch, yaw = quat2euler([q.w, q.x, q.y, q.z])
    tf.rotation.roll = math.degrees(roll)
    tf.rotation.pitch = math.degrees(pitch)
    tf.rotation.yaw = math.degrees(-yaw)

    return tf


def signal_handler(signum, frame):
    """统一的信号处理器"""
    print(f"\nReceived signal {signum}, initiating shutdown...")
    shutdown_flag.set()


class HILKinematicsCalculator:
    """HIL运动学计算器：基于真实位姿计算速度和加速度"""
    
    def __init__(self, history_size=10):
        self.pose_history = deque(maxlen=history_size)
        self.velocity_history = deque(maxlen=history_size-1)
        
    def add_pose(self, wall_time_ns, transform):
        """添加新的位姿数据"""
        self.pose_history.append((wall_time_ns, transform))
        
        if len(self.pose_history) >= 2:
            self._calculate_velocity()
            
    def _calculate_velocity(self):
        """计算线性和角速度"""
        if len(self.pose_history) < 2:
            return
            
        t1, pose1 = self.pose_history[-2]
        t2, pose2 = self.pose_history[-1]
        
        dt = (t2 - t1) / 1e9
        if dt <= 0:
            return
            
        dx = pose2.location.x - pose1.location.x
        dy = pose2.location.y - pose1.location.y
        dz = pose2.location.z - pose1.location.z
        
        linear_vel = carla.Vector3D(dx/dt, dy/dt, dz/dt)
        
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
            
        linear_acc = carla.Vector3D(
            (vel2.x - vel1.x) / dt,
            (vel2.y - vel1.y) / dt,
            (vel2.z - vel1.z) / dt
        )
        
        angular_acc = wrap_angle(avel2 - avel1) / dt
        
        return linear_acc, angular_acc


class CausalPoseSelector:
    """因果约束的位姿选择器"""
    
    def __init__(self, dt=0.033, max_extrapolation_frames=2):
        self.dt = dt
        self.max_extrapolation_ns = int(max_extrapolation_frames * dt * 1e9)
        
    def select_pose(self, pose_buffer, target_time_ns):
        """选择位姿，遵循因果约束"""
        if not pose_buffer:
            return None
            
        sorted_poses = sorted(pose_buffer, key=lambda x: x[0])
        times = [p[0] for p in sorted_poses]
        
        idx = bisect.bisect_right(times, target_time_ns)
        
        if idx == 0:
            earliest_time, earliest_pose = sorted_poses[0]
            time_diff_ns = earliest_time - target_time_ns
            
            if time_diff_ns <= self.max_extrapolation_ns:
                return self._extrapolate_pose(sorted_poses[0], sorted_poses[1] if len(sorted_poses) > 1 else None, 
                                            target_time_ns, backward=True)
            else:
                return earliest_pose
                
        elif idx == len(times):
            latest_time, latest_pose = sorted_poses[-1]
            time_diff_ns = target_time_ns - latest_time
            
            if time_diff_ns <= self.max_extrapolation_ns:
                return self._extrapolate_pose(sorted_poses[-1], sorted_poses[-2] if len(sorted_poses) > 1 else None,
                                            target_time_ns, backward=False)
            else:
                return latest_pose
        else:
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
        alpha = max(0, min(1, alpha))
        
        x = pose1.location.x + alpha * (pose2.location.x - pose1.location.x)
        y = pose1.location.y + alpha * (pose2.location.y - pose1.location.y)
        z = pose1.location.z + alpha * (pose2.location.z - pose1.location.z)
        
        yaw1 = math.radians(pose1.rotation.yaw)
        yaw2 = math.radians(pose2.rotation.yaw)
        dyaw = wrap_angle(yaw2 - yaw1)
        yaw = yaw1 + alpha * dyaw
        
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
            return base_pose[1]
            
        t_base, pose_base = base_pose
        t_ref, pose_ref = ref_pose
        
        if t_base == t_ref:
            return pose_base
            
        dt = (t_base - t_ref) / 1e9
        vx = (pose_base.location.x - pose_ref.location.x) / dt
        vy = (pose_base.location.y - pose_ref.location.y) / dt
        vz = (pose_base.location.z - pose_ref.location.z) / dt
        
        vyaw = wrap_angle(math.radians(pose_base.rotation.yaw - pose_ref.rotation.yaw)) / dt
        
        dt_extrap = (target_time_ns - t_base) / 1e9
        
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


class UnifiedROS2Manager(Node):
    """统一的ROS2节点管理器，避免多节点冲突"""
    
    def __init__(self):
        super().__init__('unified_hil_manager')
        
        # 从环境变量获取配置
        self.local_host = os.environ["SIMULATOR_LOCAL_HOST"]
        self.port = int(os.environ["SIMULATOR_PORT"])
        self.agent_role_name = os.environ["AGENT_ROLE_NAME"].replace("-", "_")
        self.agent_model_type = os.environ["AGENT_MODEL_TYPE"]
        self.map_name = os.environ["FREE_MAP_NAME"]
        self.hil_mode = os.environ.get("HIL_MODE", "true").lower() == "true"
        self.clock_owner = os.environ.get("HIL_CLOCK_OWNER", "true").lower() == "true"
        self.frame_rate = float(os.environ.get("AGENT_FRAME_RATE", "30"))
        self.dt = 1.0 / self.frame_rate
        
        # CARLA相关
        self.client = None
        self.world = None
        self.ego_vehicle = None
        
        # 位姿处理
        self.pose_initialized = False
        self.spawn_point = None
        self.vehicle_spawned = False
        
        # HIL位姿系统
        if self.hil_mode:
            self._setup_hil_system()
        
        # Clock发布
        if self.clock_owner and self.hil_mode:
            self.clock_pub = self.create_publisher(Clock, '/clock', 10)
            
        self.get_logger().info(f"Unified ROS2 Manager initialized. HIL: {self.hil_mode}, Clock Owner: {self.clock_owner}")
        
    def _setup_hil_system(self):
        """设置HIL位姿处理系统"""
        # 线程安全的位姿缓冲
        self._pose_lock = threading.Lock()
        self._pose_buffer = deque(maxlen=100)
        
        # 运动学计算器和位姿选择器
        self.kinematics_calc = HILKinematicsCalculator(history_size=10)
        self.pose_selector = CausalPoseSelector(dt=self.dt, max_extrapolation_frames=2)
        
        # 初始位姿订阅（用于车辆生成）
        self.initial_pose_sub = self.create_subscription(
            PoseWithCovarianceStamped,
            '/real_world/follow_adtruck/transformed_with_covariance_initial',
            self._initial_pose_callback,
            10
        )
        
        # 运行时位姿订阅（用于位姿更新）
        self.pose_sub = self.create_subscription(
            PoseWithCovarianceStamped,
            '/real_world/follow_adtruck/transformed_with_covariance',
            self._pose_callback,
            10
        )
        
        # 速度发布器
        self.velocity_pub = self.create_publisher(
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
        
    def _initial_pose_callback(self, msg):
        """初始位姿回调：用于车辆生成"""
        if self.pose_initialized or shutdown_flag.is_set():
            return
            
        self.get_logger().info(f"Initial pose received: x={msg.pose.pose.position.x}, y={msg.pose.pose.position.y}")
        
        # 坐标变换：ROS -> CARLA
        self.spawn_point = transform_pose_to_carla(msg.pose.pose)
        self.pose_initialized = True
        
        # 如果CARLA已初始化，立即生成车辆
        if self.world is not None:
            self._spawn_vehicle()
            
        # 销毁初始位姿订阅（只需要一次）
        self.destroy_subscription(self.initial_pose_sub)
        self.get_logger().info("Initial pose subscription destroyed")
        
    def _pose_callback(self, msg):
        """运行时位姿回调：用于位姿更新"""
        if shutdown_flag.is_set():
            return
            
        # 检查时间戳合理性
        msg_time_s = msg.header.stamp.sec + msg.header.stamp.nanosec / 1e9
        wall_time_s = time.time()
        
        if abs(msg_time_s - wall_time_s) > 10.0:
            wall_ns = time.time_ns()
        else:
            wall_ns = msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec
        
        # 坐标转换：ROS -> CARLA
        tf = transform_pose_to_carla(msg.pose.pose)
        
        # 线程安全地更新缓冲
        with self._pose_lock:
            self._pose_buffer.append((wall_ns, tf))
        
        # 更新运动学计算
        self.kinematics_calc.add_pose(wall_ns, tf)
        self.pose_stats['received'] += 1
        
        # 发布速度信息
        self._publish_velocity(msg.header.stamp)
        
        # 周期性统计信息
        if self.pose_stats['received'] % 30 == 0:
            self.get_logger().info(f"Pose stats: {self.pose_stats}")
    
    def _publish_velocity(self, stamp):
        """发布速度信息"""
        if shutdown_flag.is_set():
            return
            
        linear_vel, angular_vel = self.kinematics_calc.get_current_velocity()
        
        twist_msg = TwistStamped()
        twist_msg.header.stamp = stamp
        twist_msg.header.frame_id = f"carla_{self.agent_role_name}_base_link"
        
        twist_msg.twist.linear.x = linear_vel.x
        twist_msg.twist.linear.y = linear_vel.y
        twist_msg.twist.linear.z = linear_vel.z
        twist_msg.twist.angular.z = angular_vel
        
        self.velocity_pub.publish(twist_msg)
        
    def initialize_carla(self):
        """初始化CARLA连接"""
        try:
            if shutdown_flag.is_set():
                return False
                
            self.client = carla.Client(self.local_host, self.port)
            self.client.set_timeout(20)
            self.world = self.client.get_world()
            CarlaDataProvider.set_world(self.world)
            CarlaDataProvider.set_client(self.client)

            # 设置为异步模式
            settings = self.world.get_settings()
            settings.synchronous_mode = False
            settings.fixed_delta_seconds = self.dt
            self.world.apply_settings(settings)
            
            self.get_logger().info(f"CARLA initialized in async HIL mode, fixed_delta_seconds={self.dt:.3f}")
            
            # 如果是HIL模式且已收到初始位姿，立即生成车辆
            if self.hil_mode and self.pose_initialized:
                self._spawn_vehicle()
            elif not self.hil_mode:
                # 非HIL模式使用默认生成点
                self._spawn_vehicle_default()
                
            return True
            
        except Exception as e:
            self.get_logger().error(f"CARLA initialization failed: {e}")
            return False
    
    def _spawn_vehicle(self):
        """使用初始位姿生成车辆"""
        if self.vehicle_spawned or shutdown_flag.is_set():
            return
            
        if BridgeHelpers.get_agent_actor(self.world, self.agent_role_name) is None:
            ego_vehicle_color = f"{random.randint(0,255)},{random.randint(0,255)},{random.randint(0,255)}"
            
            CarlaDataProvider.request_new_actor(
                self.agent_model_type, 
                self.spawn_point, 
                self.agent_role_name, 
                color=ego_vehicle_color
            )
            
            self.ego_vehicle = BridgeHelpers.get_agent_actor(self.world, self.agent_role_name)
            if self.ego_vehicle and self.hil_mode:
                self.ego_vehicle.set_simulate_physics(False)
                
            self.vehicle_spawned = True
            self.get_logger().info(f"Vehicle {self.agent_role_name} spawned at initial pose")
        else:
            self.get_logger().warn(f"Vehicle {self.agent_role_name} already exists")
            
    def _spawn_vehicle_default(self):
        """使用默认位置生成车辆"""
        if self.vehicle_spawned or shutdown_flag.is_set():
            return
            
        spawn_points = self.world.get_map().get_spawn_points()
        self.spawn_point = random.choice(spawn_points) if spawn_points else carla.Transform()
        
        if BridgeHelpers.get_agent_actor(self.world, self.agent_role_name) is None:
            ego_vehicle_color = f"{random.randint(0,255)},{random.randint(0,255)},{random.randint(0,255)}"
            
            CarlaDataProvider.request_new_actor(
                self.agent_model_type, 
                self.spawn_point, 
                self.agent_role_name, 
                color=ego_vehicle_color
            )
            
            self.ego_vehicle = BridgeHelpers.get_agent_actor(self.world, self.agent_role_name)
            self.vehicle_spawned = True
            self.get_logger().info(f"Vehicle {self.agent_role_name} spawned at default location")
        else:
            CarlaDataProvider.cleanup()
            raise RuntimeError(f"Vehicle {self.agent_role_name} already exists!")
    
    def get_pose_for_time(self, target_time_ns):
        """获取指定时间的位姿"""
        if shutdown_flag.is_set():
            return None, "shutting_down"
            
        with self._pose_lock:
            if not self._pose_buffer:
                return None, "no_data"
            pose_list = list(self._pose_buffer)
            
        result = self.pose_selector.select_pose(pose_list, target_time_ns)
        
        if result is not None:
            self.pose_stats['applied'] += 1
            return result, "success"
        else:
            return None, "failed"
    
    def publish_clock(self, timestamp):
        """发布/clock"""
        if not self.clock_owner or shutdown_flag.is_set():
            return
            
        t = timestamp.elapsed_seconds
        sec = int(t)
        nsec = int((t - sec) * 1e9)
        
        clock_msg = Clock()
        clock_msg.clock.sec = sec
        clock_msg.clock.nanosec = nsec
        
        self.clock_pub.publish(clock_msg)
    
    def cleanup(self):
        """清理资源"""
        print("Cleaning up UnifiedROS2Manager...")
        if self.ego_vehicle:
            try:
                self.ego_vehicle.destroy()
            except:
                pass
            self.ego_vehicle = None
        CarlaDataProvider.cleanup()
        if self.client:
            self.client = None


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
    
    def tick_agent_sync(self, timestamp, camera_snapshots):
        """同步HIL模式下的tick处理"""
        if not self.running or shutdown_flag.is_set():
            return
            
        if self.timestamp_last_run >= timestamp.elapsed_seconds:
            return

        self.timestamp_last_run = timestamp.elapsed_seconds

        GameTime.on_carla_tick(timestamp)
        CarlaDataProvider.on_carla_tick()

        try:
            ego_action = self.agent()
            
            if os.environ.get("CONTROL_MODE") == "pygame":
                self.agent_vis.control = ego_action
            self.agent_vis.run(camera_snapshots[0], camera_snapshots[1], camera_snapshots[2])
            
        except SensorReceivedNoData as e:
            raise RuntimeError(e)
        except Exception as e:
            raise AgentError(e)
        
        hil_mode = os.environ.get("HIL_MODE", "true").lower() == "true"
        if not hil_mode:
            if os.environ.get("CONTROL_MODE") != "pygame":
                self.ego_vehicle.apply_control(ego_action)

        if BridgeHelpers.get_agent_actor(CarlaDataProvider.get_world(), self.role_name) is None:
            self.running = False

    def tick_agent_async(self, camera_snapshots):
        """异步HIL模式下的agent处理"""
        if not self.running or shutdown_flag.is_set():
            return

        try:
            ego_action = self.agent()
            
            if os.environ.get("CONTROL_MODE") == "pygame":
                self.agent_vis.control = ego_action
            self.agent_vis.run(camera_snapshots[0], camera_snapshots[1], camera_snapshots[2])
            
        except SensorReceivedNoData as e:
            print(f"Sensor data not available: {e}")
        except Exception as e:
            print(f"Agent error: {e}")
        
        hil_mode = os.environ.get("HIL_MODE", "true").lower() == "true"
        if not hil_mode:
            if os.environ.get("CONTROL_MODE") != "pygame":
                self.ego_vehicle.apply_control(ego_action)

        if BridgeHelpers.get_agent_actor(CarlaDataProvider.get_world(), self.role_name) is None:
            self.running = False


class EgoVehicleHandler(object):
    def __init__(self, ros_manager):
        self.ros_manager = ros_manager
        self.agent_role_name = os.environ["AGENT_ROLE_NAME"].replace("-", "_")
        
        # HIL模式配置
        self.hil_mode = os.environ.get("HIL_MODE", "true").lower() == "true"
        self.frame_rate = float(os.environ.get("AGENT_FRAME_RATE", "30"))
        self.dt = 1.0 / self.frame_rate
        
        # 同步/异步模式控制
        self.sync_mode = False
        
        # 添加pygame时钟用于主循环帧率控制
        pygame.init()
        self.pygame_clock = pygame.time.Clock()
        
        # 加载agent
        self._load_agent()
        
        # 获取ego车辆（等待生成完成）
        self._wait_for_vehicle()
        
        # 异步模式的位姿更新线程
        self.async_pose_thread = None
        self.async_pose_running = False
        
        # 创建终端界面
        self.agent_vis = EgoVehicleTerminal(self.ros_manager.client, self)
        
    def _load_agent(self):
        """加载agent"""
        agent_path = os.environ["TEAM_AGENT"]
        module_name = os.path.basename(agent_path).split(".")[0]
        sys.path.insert(0, os.path.dirname(agent_path))
        module_agent = importlib.import_module(module_name)
        agent_class_name = getattr(module_agent, "get_entry_point")()
        self.agent_instance = getattr(module_agent, agent_class_name)("")
        self.agent_wrapper = AgentWrapper(self.agent_instance)
        
    def _wait_for_vehicle(self):
        """等待车辆生成完成"""
        timeout = 30
        start_time = time.time()
        
        while time.time() - start_time < timeout and not shutdown_flag.is_set():
            self.ego_vehicle = BridgeHelpers.get_agent_actor(CarlaDataProvider.get_world(), self.agent_role_name)
            if self.ego_vehicle is not None:
                print(f"Ego Vehicle found: {self.ego_vehicle.attributes['role_name']}")
                
                # 直接setup sensors
                self.agent_wrapper.setup_sensors(self.ego_vehicle, False)
                
                # HIL模式：关闭物理模拟
                if self.hil_mode:
                    self.ego_vehicle.set_simulate_physics(False)
                    print("HIL Mode: Physics simulation disabled for ego vehicle")
                else:
                    self.ego_vehicle.set_simulate_physics(True)
                return
                
            time.sleep(0.1)
            
        if shutdown_flag.is_set():
            return
        raise Exception(f"Timeout waiting for ego vehicle {self.agent_role_name}")

    def switch_to_sync_mode(self):
        """切换到同步HIL模式"""
        if self.sync_mode or shutdown_flag.is_set():
            print("Already in sync mode or shutting down")
            return
            
        # 停止异步模式的线程
        if self.async_pose_thread and self.async_pose_running:
            self.async_pose_running = False
            if self.async_pose_thread.is_alive():
                self.async_pose_thread.join(timeout=1.0)
            
        # 设置CARLA为同步模式
        self._ensure_carla_sync()
            
        self.sync_mode = True
        print("切换到同步HIL模式")

    def switch_to_async_mode(self):
        """切换到异步HIL模式"""
        if not self.sync_mode or shutdown_flag.is_set():
            print("Already in async mode or shutting down")
            return
            
        # 设置CARLA为异步模式
        self._ensure_carla_async()
            
        # 启动异步位姿更新线程
        if self.hil_mode and self.ego_vehicle:
            self._start_async_pose_update()
            
        self.sync_mode = False
        print("切换到异步HIL模式")

    def _ensure_carla_async(self):
        """确保CARLA处于异步模式"""
        try:
            if shutdown_flag.is_set():
                return
            world = CarlaDataProvider.get_world()
            if world:
                settings = world.get_settings()
                if settings.synchronous_mode:
                    settings.synchronous_mode = False
                    settings.fixed_delta_seconds = self.dt
                    world.apply_settings(settings)
                    print("CARLA切换到异步模式")
        except Exception as e:
            print(f"切换CARLA到异步模式失败: {e}")

    def _ensure_carla_sync(self):
        """确保CARLA处于同步模式"""
        try:
            if shutdown_flag.is_set():
                return
            world = CarlaDataProvider.get_world()
            if world:
                settings = world.get_settings()
                if not settings.synchronous_mode:
                    settings.synchronous_mode = True
                    settings.fixed_delta_seconds = self.dt
                    world.apply_settings(settings)
                    print("CARLA切换到同步模式")
        except Exception as e:
            print(f"切换CARLA到同步模式失败: {e}")

    def _start_async_pose_update(self):
        """启动异步位姿更新线程"""
        if shutdown_flag.is_set():
            return
        self.async_pose_running = True
        self.async_pose_thread = threading.Thread(target=self._async_pose_update_loop, daemon=True)
        self.async_pose_thread.start()
        print("异步位姿更新线程已启动")

    def _async_pose_update_loop(self):
        """异步模式下的位姿更新循环"""
        print("异步位姿更新开始，以30Hz频率更新位姿")
        
        update_interval = self.dt
        next_update = time.time()
        
        while self.async_pose_running and not shutdown_flag.is_set():
            try:
                current_time = time.time()
                
                if current_time >= next_update:
                    target_wall_ns = int(current_time * 1e9)
                    pose_to_apply, status = self.ros_manager.get_pose_for_time(target_wall_ns)
                    
                    if pose_to_apply is not None and self.ego_vehicle:
                        try:
                            self.ego_vehicle.set_transform(pose_to_apply)
                        except Exception as e:
                            if not shutdown_flag.is_set():
                                print(f"[异步HIL] set_transform失败: {e}")
                    
                    next_update += update_interval
                else:
                    sleep_time = min(0.001, next_update - current_time)
                    time.sleep(sleep_time)
            except Exception as e:
                if not shutdown_flag.is_set():
                    print(f"[异步HIL] 位姿更新循环错误: {e}")
                break

    def run_agent(self):
        """HIL主循环：支持同步和异步模式切换，使用pygame时钟统一管理帧率"""
        try:
            self.agent_loop = EgoVehicleLoop(self.agent_role_name)
            self.agent_loop.agent = self.agent_wrapper
            self.agent_loop.ego_vehicle = self.ego_vehicle
            self.agent_loop.start_system_time = time.time()
            self.agent_loop.start_game_time = GameTime.get_time()
            self.agent_loop.role_name = self.agent_role_name
            self.agent_loop.running = True
            self.agent_loop.agent_vis = self.agent_vis
            
            frame_idx = 0
            
            if self.hil_mode:
                print(f"HIL Mode: Starting main loop")
                print(f"初始模式: 异步HIL")
                
                # 启动异步模式
                self.switch_to_async_mode()
            
            # 修改主循环：使用pygame时钟统一管理帧率，添加shutdown_flag检查
            while self.agent_loop.running and not shutdown_flag.is_set():
                try:
                    # 关键修改：使用pygame.time.Clock.tick()来控制帧率
                    # 这个方法会自动处理pygame事件，避免界面无响应
                    if self.sync_mode:
                        # 同步模式：不使用pygame时钟限制，让CARLA的tick控制节奏
                        pygame.event.pump()  # 只处理pygame事件，不限制帧率
                    else:
                        # 异步模式：使用pygame时钟控制帧率，防止过快运行
                        self.pygame_clock.tick(self.frame_rate)
                    
                    world = CarlaDataProvider.get_world()
                    if not world or shutdown_flag.is_set():
                        break

                    if self.sync_mode:
                        self._run_sync_frame(frame_idx)
                    else:
                        self._run_async_frame(frame_idx)
                    
                    frame_idx += 1
                    
                except KeyboardInterrupt:
                    print("Received KeyboardInterrupt in main loop")
                    break
                except Exception as e:
                    if not shutdown_flag.is_set():
                        print(f"Main loop error: {e}")
                    break
                
        except Exception as e:
            if not shutdown_flag.is_set():
                print(f"Agent loop error: {e}")
                traceback.print_exc()

    def _run_sync_frame(self, frame_idx):
        """运行同步模式的一帧 - 保持原有精确timing"""
        if shutdown_flag.is_set():
            return
            
        world = CarlaDataProvider.get_world()
        if not world:
            return
            
        settings = world.get_settings()
        
        try:
            if self.hil_mode and not settings.synchronous_mode:
                settings.synchronous_mode = True
                settings.fixed_delta_seconds = self.dt
                world.apply_settings(settings)
                print("HIL: Force enabled synchronous mode")

            # 同步模式：使用CARLA的tick控制时间
            frame_id = world.tick(1.0)
            snapshot = world.get_snapshot()
            if snapshot is None or snapshot.frame != frame_id:
                return

        except RuntimeError as e:
            if not shutdown_flag.is_set():
                print(f"World tick error: {e}")
            return

        # 发布/clock
        if self.hil_mode:
            self.ros_manager.publish_clock(snapshot.timestamp)

        # 执行agent
        timestamp = snapshot.timestamp
        self.agent_loop.tick_agent_sync(timestamp, self.agent_instance.get_camera_snapshots())

        # HIL模式：更新位姿
        if self.hil_mode and self.ego_vehicle is not None and not shutdown_flag.is_set():
            target_wall_ns = int(time.time() * 1e9)
            
            pose_to_apply, status = self.ros_manager.get_pose_for_time(target_wall_ns)
            if pose_to_apply is not None:
                try:
                    self.ego_vehicle.set_transform(pose_to_apply)
                    
                    if frame_idx % 30 == 0:
                        linear_vel, angular_vel = self.ros_manager.kinematics_calc.get_current_velocity()
                        speed_kmh = math.sqrt(linear_vel.x**2 + linear_vel.y**2) * 3.6
                        print(f"[同步HIL] Frame {frame_idx}: Speed {speed_kmh:.1f}km/h, "
                              f"Pose ({pose_to_apply.location.x:.2f}, "
                              f"{pose_to_apply.location.y:.2f}, "
                              f"{pose_to_apply.rotation.yaw:.1f}°)")
                              
                except Exception as e:
                    if not shutdown_flag.is_set():
                        print(f"[同步HIL] set_transform failed: {e}")
            else:
                if frame_idx % 30 == 0 and not shutdown_flag.is_set():
                    print(f"[同步HIL] No pose available for frame {frame_idx}, status: {status}")

    def _run_async_frame(self, frame_idx):
        """运行异步模式的一帧 - 移除阻塞性sleep，帧率由主循环pygame时钟控制"""
        if shutdown_flag.is_set():
            return
            
        world = CarlaDataProvider.get_world()
        if not world:
            return
            
        snapshot = world.get_snapshot()
        if snapshot:
            GameTime.on_carla_tick(snapshot.timestamp)
            CarlaDataProvider.on_carla_tick()
            
            if self.hil_mode:
                self.ros_manager.publish_clock(snapshot.timestamp)
        
        camera_snapshots = self.agent_instance.get_camera_snapshots()
        
        if frame_idx % 30 == 0 and not shutdown_flag.is_set():
            snapshots_status = [snap is not None for snap in camera_snapshots] if camera_snapshots else []
            print(f"[异步HIL] Frame {frame_idx}: Camera snapshots: {snapshots_status}")
        
        self.agent_loop.tick_agent_async(camera_snapshots)

    def stop_loop(self, signum=None, frame=None):
        """停止循环"""
        print("Stopping agent loop...")
        shutdown_flag.set()
        if hasattr(self, 'agent_loop'):
            self.agent_loop.stop_loop()
    
    def cleanup(self):
        """清理资源"""
        print("Cleaning up EgoVehicleHandler...")
        
        # 设置关闭标志
        shutdown_flag.set()
        
        # 停止异步线程
        if hasattr(self, 'async_pose_running'):
            self.async_pose_running = False
            
        if hasattr(self, 'async_pose_thread') and self.async_pose_thread and self.async_pose_thread.is_alive():
            self.async_pose_thread.join(timeout=2.0)
            
        # 确保CARLA回到异步模式
        self._ensure_carla_async()
        
        # 清理其他资源
        if hasattr(self, 'agent_wrapper'):
            try:
                self.agent_wrapper.cleanup()
            except:
                pass
                
        if hasattr(self, 'agent_vis'):
            try:
                self.agent_vis.stop()
            except:
                pass

        if hasattr(self, 'agent_instance') and self.agent_instance:
            try:
                self.agent_instance.destroy()
            except:
                pass
            self.agent_instance = None


class EgoVehicleTerminal(object):
    def __init__(self, client=None, handler=None):
        self.agent_role_name = os.environ["AGENT_ROLE_NAME"].replace("-", "_")
        self.control_mode = os.environ["CONTROL_MODE"]
        self.tm_port = int(os.environ["TRAFFIC_MANAGER_PORT"])
        self.frame_rate = float(os.environ.get("AGENT_FRAME_RATE", "30"))
        self.client = client
        self.handler = handler
        self.traffic_manager = None
        self.topic_base = "" if self.control_mode.lower() == "autoware" else "/carla/{}".format(self.agent_role_name)
        
        self.hil_mode = os.environ.get("HIL_MODE", "true").lower() == "true"
        
        # pygame在EgoVehicleHandler中已经初始化，这里不需要重复初始化
        self.screen_width = 600
        self.screen_height = 500
        self.screen = pygame.display.set_mode((self.screen_width, self.screen_height), pygame.RESIZABLE)
        pygame.display.set_caption(f"Ego-Vehicle {self.agent_role_name}'s terminal ({'HIL' if self.hil_mode else 'Normal'})")
        self.clock = pygame.time.Clock()
        self.autopilot = False
        
        self.control = carla.VehicleControl()
        
        self.throttle = False
        self.brake = False
        self.steer = None
        self.steer_cache = 0
        self.max_throttle = 0.15 if os.environ.get("RUNNING_MODE") == "record" else 0.5
        self.reverse_max_throttle = 0.25 if os.environ.get("RUNNING_MODE") == "record" else 0.5
        
        self.ego_vehicle = BridgeHelpers.get_agent_actor(CarlaDataProvider.get_world(), self.agent_role_name)
    
    def visualization(self, size=None, center_camera=None, back_camera=None, bev_camera=None):
        if shutdown_flag.is_set():
            return
            
        if center_camera is not None and back_camera is not None and bev_camera is not None:
            vis_camera = cv2.vconcat([center_camera, back_camera])
            vis_camera = cv2.hconcat([vis_camera, bev_camera])
        else:
            vis_camera = None
        
        if vis_camera is not None:
            if size is not None:
                vis_camera = cv2.resize(vis_camera, size)
            image_surface = pygame.surfarray.make_surface(
                cv2.cvtColor(vis_camera, cv2.COLOR_BGR2RGB)
            )
            self.screen.blit(image_surface, (0, 0))
        else:
            if self.hil_mode:
                font = pygame.font.Font(None, 36)
                mode_text = "同步HIL" if self.handler and self.handler.sync_mode else "异步HIL"
                text = font.render(f"HIL Mode ({mode_text}) - Vehicle driven by real pose", True, (255, 255, 255))
                self.screen.fill((50, 50, 50))
                self.screen.blit(text, (20, 50))
                
                font_small = pygame.font.Font(None, 24)
                help_text = font_small.render("Press 'C' to switch to sync HIL mode", True, (200, 200, 200))
                self.screen.blit(help_text, (20, 100))
                help_text2 = font_small.render("Press 'A' to switch to async HIL mode", True, (200, 200, 200))
                self.screen.blit(help_text2, (20, 130))
                
                debug_text = font_small.render(f"Camera data: center={center_camera is not None}, back={back_camera is not None}, bev={bev_camera is not None}", True, (150, 150, 150))
                self.screen.blit(debug_text, (20, 160))
                
                import datetime
                time_text = font_small.render(f"Time: {datetime.datetime.now().strftime('%H:%M:%S')}", True, (150, 150, 150))
                self.screen.blit(time_text, (20, 190))
    
    def stop(self):
        print("Stopping EgoVehicleTerminal...")
        self.ego_vehicle = None
        try:
            pygame.quit()
        except:
            pass

    def run(self, center_camera=None, back_camera=None, bev_camera=None):
        if shutdown_flag.is_set():
            return
            
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                shutdown_flag.set()
                return
                
            if event.type == pygame.VIDEORESIZE:
                size = event.size
                self.screen_width, self.screen_height = size
            
            if self.control is not None:
                if event.type == pygame.KEYDOWN:
                    if self.hil_mode and self.handler:
                        if event.key == pygame.K_c:
                            print("切换到同步HIL模式...")
                            self.handler.switch_to_sync_mode()
                            
                        if event.key == pygame.K_a:
                            print("切换到异步HIL模式...")
                            self.handler.switch_to_async_mode()
                    
                    elif not self.hil_mode:
                        if event.key == pygame.K_c:
                            print("Switching to autopilot control...")
                            self._enable_autopilot()

                        if event.key == pygame.K_p:
                            print("Switching to manual control...")
                            self._disable_autopilot()

                    if event.key == pygame.K_UP or event.key == pygame.K_w:
                        self.throttle = True
                    if event.key == pygame.K_DOWN or event.key == pygame.K_s:
                        self.brake = True
                    if event.key == pygame.K_RIGHT or event.key == pygame.K_d:
                        self.steer = 1  
                    if event.key == pygame.K_LEFT:
                        if not (self.hil_mode and self.handler):
                            self.steer = -1
                        
                if event.type == pygame.KEYUP:
                    if event.key == pygame.K_UP or event.key == pygame.K_w:
                        self.throttle = False
                    if event.key == pygame.K_DOWN or event.key == pygame.K_s:
                        self.brake = False
                        self.control.reverse = False
                    if event.key == pygame.K_RIGHT or event.key == pygame.K_d:
                        self.steer = None
                    if event.key == pygame.K_LEFT:
                        if not (self.hil_mode and self.handler):
                            self.steer = None
                
                self._update_control_state()
                
                if not self.autopilot and self.ego_vehicle and not self.hil_mode:
                    self.ego_vehicle.apply_control(self.control)
                    
        self.visualization((self.screen_height, self.screen_width), center_camera, back_camera, bev_camera)
        try:
            pygame.display.flip()
        except:
            pass

    def _enable_autopilot(self):
        """启用自动驾驶"""
        if shutdown_flag.is_set():
            return
            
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
        if shutdown_flag.is_set():
            return
            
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
        if shutdown_flag.is_set():
            return
            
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
    # 设置信号处理器
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)
    
    rclpy.init(args=None)

    # HIL模式检查
    hil_mode = os.environ.get("HIL_MODE", "true").lower() == "true"
    clock_owner = os.environ.get("HIL_CLOCK_OWNER", "true").lower() == "true"
    
    if not hil_mode and os.environ.get("CONTROL_MODE") != "pygame" and os.environ.get("RUNNING_MODE") == "record":
        raise ValueError("Only in the pygame control mode, the running mode can be set to record!")
    
    print(f"Starting vehicle launcher in {'HIL' if hil_mode else 'Normal'} mode")
    if hil_mode:
        print(f"Clock owner: {clock_owner}")
        print("初始模式: 异步HIL")
        print("按 'C' 切换到同步HIL模式")
        print("按 'A' 切换到异步HIL模式")
        print("坐标系转换: ROS -> CARLA (y轴和yaw角翻转)")
    
    ros_manager = None
    executor = None
    executor_thread = None
    ego_vehicle_handler = None
    
    try:
        # 创建统一的ROS2管理器
        ros_manager = UnifiedROS2Manager()
        
        # 创建并启动executor
        executor = MultiThreadedExecutor()
        executor.add_node(ros_manager)
        
        executor_thread = threading.Thread(target=executor.spin, daemon=True)
        executor_thread.start()
        
        print("ROS2 executor started")
        
        # 初始化CARLA
        if shutdown_flag.is_set() or not ros_manager.initialize_carla():
            print("Failed to initialize CARLA or shutdown requested")
            raise SystemExit
        
        # 如果是HIL模式，等待车辆生成
        if hil_mode:
            timeout = 30
            start_time = time.time()
            while not ros_manager.vehicle_spawned and time.time() - start_time < timeout and not shutdown_flag.is_set():
                print("Waiting for vehicle spawn...")
                time.sleep(1.0)
                
            if shutdown_flag.is_set():
                raise SystemExit
                
            if not ros_manager.vehicle_spawned:
                print("Timeout waiting for vehicle spawn")
                raise SystemExit
        
        if shutdown_flag.is_set():
            raise SystemExit
            
        ego_vehicle_handler = EgoVehicleHandler(ros_manager)

        print(f"\n{'='*60}")
        print(f"HIL Vehicle Launcher Started")
        print(f"Mode: {'HIL (Real Pose Driven)' if hil_mode else 'Normal'}")
        print(f"Vehicle: {os.environ.get('AGENT_ROLE_NAME', 'Unknown')}")
        if hil_mode:
            print(f"Pose Source: /real_world/follow_adtruck/transformed_with_covariance")
            print(f"Clock Owner: {clock_owner}")
            print(f"Physics: Disabled")
            print(f"Control: Disabled (Pose-driven)")
            print(f"Coordinate System: ROS -> CARLA conversion enabled")
            print(f"初始模式: 异步HIL")
        print(f"Frame Rate: {float(os.environ.get('AGENT_FRAME_RATE', '30'))}Hz")
        print(f"{'='*60}\n")
        
        ego_vehicle_handler.run_agent()
        
    except (KeyboardInterrupt, SystemExit):
        print("\nShutdown requested...")
        shutdown_flag.set()
    except Exception as e:
        print(f"Error during execution: {e}")
        traceback.print_exc()
        shutdown_flag.set()
    
    print(f"The vehicle named {os.environ.get('AGENT_ROLE_NAME', 'Unknown')} finished simulation!")

    # 清理资源
    print("Starting cleanup...")
    
    if ego_vehicle_handler:
        try:
            ego_vehicle_handler.cleanup()
        except Exception as e:
            print(f"Error cleaning up ego_vehicle_handler: {e}")
    
    if ros_manager:
        try:
            ros_manager.cleanup()
        except Exception as e:
            print(f"Error cleaning up ros_manager: {e}")
    
    if executor:
        try:
            executor.shutdown(timeout_sec=2.0)
        except Exception as e:
            print(f"Error shutting down executor: {e}")
    
    if executor_thread and executor_thread.is_alive():
        try:
            executor_thread.join(timeout=3.0)
        except Exception as e:
            print(f"Error joining executor thread: {e}")
    
    try:
        rclpy.shutdown()
    except Exception as e:
        print(f"Error shutting down rclpy: {e}")
    
    print("Cleanup completed, exiting...")
    sys.exit(0)