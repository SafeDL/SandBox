"""
This module provides a ROS autonomous agent interface to control the ego vehicle via a ROS stack.
严格同步架构版本 - 实现改造清单第4、5、6、7、8、9、10、11项
"""
import os
import cv2
import time
import math
import numpy as np
import signal
import datetime
import threading
import subprocess
import trans_utils as trans
import carla
import rclpy
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from cv_bridge import CvBridge

from rosgraph_msgs.msg import Clock
from nav_msgs.msg import Odometry, Path
from std_msgs.msg import Header, String
from builtin_interfaces.msg import Time
from transforms3d.euler import euler2quat
from geometry_msgs.msg import PoseStamped, TwistWithCovariance, PoseWithCovariance, TwistStamped, PoseWithCovarianceStamped
from std_msgs.msg import Bool
from sensor_msgs.msg import Image, PointCloud2, NavSatFix, NavSatStatus, CameraInfo, PointField, Imu
from leaderboard.autoagents.autonomous_agent import AutonomousAgent, Track
from srunner.scenariomanager.carla_data_provider import CarlaDataProvider

if os.environ["RUNNING_MODE"] == "record":
    from messages.sensors.lidar import create_cloud
else:
    from sensor_msgs_py.point_cloud2 import create_cloud

if os.environ["CONTROL_MODE"] == "autoware":
    from autoware_auto_control_msgs.msg import AckermannControlCommand
    from autoware_auto_vehicle_msgs.msg import ControlModeReport, GearReport, SteeringReport, TurnIndicatorsReport, HazardLightsReport, VelocityReport


def get_entry_point():
    return "EgoVehicleInit"


def compass_to_yaw(compass_rad):
    """
    Converts CARLA compass reading (radians, 0-2pi, clockwise, 0 is North)
    to a standard yaw angle (radians, -pi to pi, counter-clockwise, 0 is East).
    """
    # 1. 将顺时针转为逆时针
    yaw = -compass_rad
    
    # 2. 将参考系从"北"校正到"东" (逆时针旋转90度，即加上 pi/2)
    yaw += np.pi / 2
    
    # 3. 将结果归一化到 [-pi, pi] 范围
    if yaw > np.pi:
        yaw -= 2 * np.pi
    elif yaw < -np.pi:
        yaw += 2 * np.pi
        
    return yaw


class StrictSyncBridge(object):
    """
    严格同步桥接器 - 实现改造清单第6项：单帧在途门控
    """
    def __init__(self, ros2_node, topic_base):
        self.ros2_node = ros2_node
        self.topic_base = topic_base
        self.strict_sync = int(os.environ.get("STRICT_SYNC", "0"))
        self.frame_in_flight = False  # 单帧在途标记
        self.current_frame_seq = 0
        self.last_published_seq = -1
        
        # 严格同步模式下的QoS配置（改造清单第11项）
        if self.strict_sync:
            self.sensor_qos = QoSProfile(
                reliability=ReliabilityPolicy.RELIABLE,
                history=HistoryPolicy.KEEP_LAST,
                depth=3  # 2×帧率×最大往返时延的保守估计
            )
        else:
            self.sensor_qos = QoSProfile(depth=10)
    
    def can_publish_frame(self, seq):
        """
        检查是否可以发布新帧（单帧在途门控）
        """
        if not self.strict_sync:
            return True
            
        # 严格同步模式：确保帧的顺序发布
        if seq <= self.last_published_seq:
            return False
            
        if self.frame_in_flight:
            # 如果有帧在途，不允许发布新帧
            return False
            
        return True
    
    def mark_frame_published(self, seq):
        """
        标记帧已发布
        """
        if self.strict_sync:
            self.frame_in_flight = True
            self.last_published_seq = seq
    
    def mark_frame_consumed(self, seq):
        """
        标记帧已被Autoware消费（由Governor调用）
        """
        if self.strict_sync:
            self.frame_in_flight = False


class EgoVehicleInit(AutonomousAgent):
    """
    严格同步架构的ROS代理类
    实现改造清单的多个关键点
    """

    # 基础配置
    speed = None
    current_control = None
    stack_process = None
    carla_gnss_process = None
    lidar_slam_process = None
    current_map_name = None
    step_mode_possible = None
    vehicle_info_publisher = None
    global_plan_published_time = None
    start_script = None
    manual_data_debug = False
    counter = 0
    open_drive_map_data = None
    open_drive_map_name = None
    
    # 车辆参数
    steering_factor = 0.45
    reverse_steering_factor = 1.7
    max_steer_angle = 0.7
    wheelbase = 2.875
    
    # 发布频率配置
    lidar_freq = 11
    camera_freq = 11
    imu_freq = 200 if os.environ["RUNNING_MODE"] == "record" else 50
    can_freq = 50
    ego_vehicle_transform_freq = 50
    gnss_freq = 2

    def setup(self, path_to_conf_file):
        """
        Setup agent with strict synchronization support.
        """
        self.track = Track.MAP
        self.local_host = os.environ["SIMULATOR_LOCAL_HOST"]
        self.port = int(os.environ["SIMULATOR_PORT"])
        self.remote_connection = os.environ.get("REMOTE_CONNECTION", "False").strip().lower() in ("1", "true", "yes")
        self.agent_role_name = os.environ["AGENT_ROLE_NAME"].replace("-", "_")
        self.bridge_mode = os.environ["OP_BRIDGE_MODE"]
        self.topic_base = "" if os.environ["CONTROL_MODE"].lower() == "autoware" else "/carla/{}".format(self.agent_role_name)
        self.topic_waypoints = self.topic_base + "/waypoints"
        
        # 严格同步相关配置
        self.strict_sync = int(os.environ.get("STRICT_SYNC", "0"))
        self.sync_deadline_factor = float(os.environ.get("SYNC_DEADLINE_FACTOR", "1.5"))
        self.frame_rate = float(os.environ["AGENT_FRAME_RATE"])
        
        self.stack_thread = None
        self.counter = 0
        self._state_lock = threading.Lock()  # 保护 timestamp 和 current_control 的跨线程访问
        self.bridge = CvBridge()
        self.center_camera = None
        self.back_camera = None
        self.bev_camera = None
        self.open_drive_map_name = None
        self.open_drive_map_data = None
        self.spawn_point_initialized = False
        self.lidar_attributes_map = {}

        # Check the agent root.
        team_code_path = os.environ["OP_AGENT_ROOT"]
        if not team_code_path or not os.path.exists(team_code_path):
            raise IOError("Path '{}' defined by OP_AGENT_ROOT invalid.".format(team_code_path))

        # Get autoware_start_script from environment if 'CONTROL_MODE' is 'autoware'.
        if os.environ["CONTROL_MODE"] == "autoware":
            self.auto_start_script = "{}/start_ros2.sh".format(team_code_path)
            if not os.path.exists(self.auto_start_script):
                raise IOError("File '{}' defined by OP_AGENT_ROOT invalid.".format(self.auto_start_script))
            
            # Get the carla_gnss_start_script from environment if 'FREE_MAP_NAME' contains 'fsm_lab'.
            if "fsm_lab".lower() in os.environ["FREE_MAP_NAME"]:
                self.carla_gnss_start_script = f"{os.environ['OP_BRIDGE_ROOT']}/op_scripts/fsm_lab_simulation/run_carla_gnss_ros2.sh"
                if not os.path.exists(self.carla_gnss_start_script):
                    raise IOError("File '{}' defined by OP_AGENT_ROOT invalid.".format(self.carla_gnss_start_script))
            if "0516" in os.environ["FREE_MAP_NAME"]:
                self.carla_gnss_start_script = f"{os.environ['OP_BRIDGE_ROOT']}/op_scripts/fsm_lab_simulation/run_carla_gnss_ros2.sh"
                if not os.path.exists(self.carla_gnss_start_script):
                    raise IOError("File '{}' defined by OP_AGENT_ROOT invalid.".format(self.carla_gnss_start_script))
        
        # Get the lidar_slam_start_script from environment if 'RUNNING_MODE' is 'record'.
        if os.environ["RUNNING_MODE"] == "record":
            self.lidar_slam_start_script = f"{os.environ['OP_BRIDGE_ROOT']}/op_scripts/fsm_lab_simulation/run_lidar_slam_ros2.sh"
            if not os.path.exists(self.lidar_slam_start_script):
                raise IOError("File '{}' defined by OP_AGENT_ROOT invalid.".format(self.lidar_slam_start_script))
        
        # Initialize ros2 node.
        self.ros2_node = rclpy.create_node(self.agent_role_name.replace("-", "_"))

        # 初始化严格同步桥接器
        self.sync_bridge = StrictSyncBridge(self.ros2_node, self.topic_base)

        # 改造清单第4项：/clock发布者（固定话题名）
        self.clock_publisher = self.ros2_node.create_publisher(Clock, "/clock", 10)
        obj_clock = Clock()
        obj_clock.clock = Time(sec=0)
        self.clock_publisher.publish(obj_clock)

        self.timestamp = None
        self.speed = 0
        # Publish global path every 2 seconds.
        self.global_plan_published_time = 0

        self.spawn_point_initialization_status_publisher = None
        self.spawn_point_initialization_status_publisher_timer = None

        self.auto_velocity_status_publisher = None if os.environ["CONTROL_MODE"] == "autoware" else True
        self.auto_steering_status_publisher = None if os.environ["CONTROL_MODE"] == "autoware" else True
        self.auto_gear_status_publisher = None if os.environ["CONTROL_MODE"] == "autoware" else True
        self.auto_control_mode_publisher = None if os.environ["CONTROL_MODE"] == "autoware" else True
        
        self.vehicle_status_publisher = None
        self.vehicle_twist_publisher = None
        self.vehicle_imu_publisher = None
        self.map_file_publisher = None
        self.perception_cloud_publisher = None
        self.localization_cloud_publisher = None
        self.sensing_cloud_publisher = None
        self.current_map_name = None
        self.step_mode_possible = False

        self.publisher_map = {}
        self.id_to_lider_frame_id = {}
        self.id_to_sensor_type_map = {}
        self.id_to_camera_info_map = {}
        self.cv_bridge = CvBridge()

        # Get the ego-vehicle.
        self.ego_vehicle = self.get_ego_vehicle()
        
        # Get the ego-vehicle control.
        self.current_control = carla.VehicleControl()

        # Initialize all subscribers.
        self.init_subscribers()

        # Initialize all publishers except for clock.
        self.init_publishers()
        
        # Spin the ROS2 node loop.
        self.spin_thread = threading.Thread(target=rclpy.spin, args=(self.ros2_node,))
        self.spin_thread.start()

        # 严格同步模式的额外初始化
        if self.strict_sync:
            self._init_strict_sync_components()
    
    def _init_strict_sync_components(self):
        """
        初始化严格同步组件
        """
        print("=== 严格同步模式初始化 ===")
        print(f"同步截止因子: {self.sync_deadline_factor}")
        print(f"帧率: {self.frame_rate}Hz")
        print(f"/clock话题: /clock (固定)")
        print(f"QoS策略: Reliable + KEEP_LAST")
        
        # 验证Autoware使用仿真时钟（改造清单第9项）
        if os.environ["CONTROL_MODE"] == "autoware":
            print("注意：确保Autoware启动时设置 use_sim_time=true")
    
    def lidar_slam_start(self):
        # 使用 preexec_fn=os.setsid 来创建一个新的进程组
        self.lidar_slam_process = subprocess.Popen(
            ["x-terminal-emulator", "-e", f"{self.lidar_slam_start_script}"],
            preexec_fn=os.setsid
        )
    
    def carla_gnss_start(self):
        # 从环境变量获取SANDBOX_ROOT
        sandbox_root = os.environ.get('SANDBOX_ROOT')
        
        # 使用Python生成时间戳
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # 构建日志文件路径
        log_dir = os.path.join(sandbox_root, "Logs", "gnss")
        os.makedirs(log_dir, exist_ok=True)
        log_file = os.path.join(log_dir, f"gnss_log_{timestamp}.log")
        
        # 确保命令在bash中执行，并正确重定向所有输出
        bash_command = f"exec {self.carla_gnss_start_script} > {log_file} 2>&1"
        
        # 在终端中执行命令
        self.carla_gnss_process = subprocess.Popen(
            ["x-terminal-emulator", "-e", "bash", "-c", bash_command],
            preexec_fn=os.setsid
        )
        
    def terminate_processes(self):
        # 在上层函数关闭时，发送信号终止所有子进程
        if hasattr(self, 'lidar_slam_process'):
            os.killpg(os.getpgid(self.lidar_slam_process.pid), signal.SIGTERM)
        
        if hasattr(self, 'carla_gnss_process'):
            os.killpg(os.getpgid(self.carla_gnss_process.pid), signal.SIGTERM)
    
    def auto_init_local_agent(self, role_name, map_name, waypoints_topic_name, enable_explore):
        print("Executing stack...", role_name, map_name)
        auto_start_script = self.auto_start_script + " " + role_name + " " + map_name + " " + enable_explore + " " + waypoints_topic_name
        self.stack_process = subprocess.Popen(["x-terminal-emulator", "-e", f"{auto_start_script}"])
    
    def sensors(self):
        self.lidar_publish_prev_time = datetime.datetime.now()
        self.camera_publish_prev_time = {
            "Center": datetime.datetime.now(),
            "Back": datetime.datetime.now(),
            "Bev": datetime.datetime.now(),
        }
        self.imu_publish_prev_time = datetime.datetime.now()
        self.can_publish_prev_time = datetime.datetime.now()
        self.gnss_publish_prev_time = datetime.datetime.now()
        self.ego_vehicle_transform_publish_prev_time = datetime.datetime.now()

        sensors = [
            {"type": "sensor.camera.rgb", "x": 0.7, "y": 0.0, "z": 1.6, "roll": 0.0, "pitch": 0.0, "yaw": 0.0, "width": 1280, "height": 720, "fov": 100, "id": "Center"},
            {"type": "sensor.camera.rgb", "x": -1.4, "y": 0.0, "z": 1.6, "roll": 0.0, "pitch": 0.0, "yaw": 180, "width": 1280, "height": 720, "fov": 100, "id": "Back"},
            {"type": "sensor.camera.rgb", "x": 0.0, "y": 0.0, "z": 30.0, "roll": 0.0, "pitch": -90.0, "yaw": 0.0, "width": 1280, "height": 720, "fov": 100, "id": "Bev"},
            {"type": "sensor.lidar.ray_cast", "x": 0.0, "y": 0.0, "z": 2.6, "roll": 0.0, "pitch": 0.0, "yaw": -90, "id": "LIDAR-Top", "frame_id": "velodyne_top"},
            {"type": "sensor.other.gnss", "x": 0.0, "y": 0.0, "z": 1.6, "id": "GPS"},
            {"type": "sensor.opendrive_map", "reading_frequency": 1, "id": "OpenDRIVE"},
            {"type": "sensor.speedometer", "reading_frequency": 10, "id": "speed"},
            {"type": "sensor.other.imu", "x": 0.0, "y": 0.0, "z": 1.6, "roll": 0.0, "pitch": 0.0, "yaw": 0.0, "id": "IMU"},
        ]

        return sensors
    
    def build_camera_info(self, attributes):
        """
        Private function to compute camera info.
        """
        camera_info = CameraInfo()
        camera_info.width = int(attributes["width"])
        camera_info.height = int(attributes["height"])
        camera_info.distortion_model = "plumb_bob"
        cx = camera_info.width / 2.0
        cy = camera_info.height / 2.0
        fx = camera_info.width / (
            2.0 * math.tan(float(attributes["fov"]) * math.pi / 360.0)
        )
        fy = fx
        camera_info.k = [fx, 0.0, cx, 0.0, fy, cy, 0.0, 0.0, 1.0]
        camera_info.d = [0.0, 0.0, 0.0, 0.0, 0.0]
        camera_info.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
        camera_info.p = [fx, 0.0, cx, 0.0, 0.0, fy, cy, 0.0, 0.0, 0.0, 1.0, 0.0]

        return camera_info
    
    def run_step(self, input_data, timestamp):
        """
        Execute one step of navigation with strict synchronization support.
        改造清单第10项：两套时间与日志埋点
        """
        # 获取wall-time用于延迟计量
        wall_time_step_start = time.time()

        # Check the remote connection status.
        while self.remote_connection and not self.spawn_point_initialized:
            print("Waiting for remote vehicle's initialization pose...")

        town_map_name = self.get_map_name(CarlaDataProvider.get_map().name)
        if self.stack_process is None and town_map_name is not None and self.open_drive_map_name is not None:
            self.write_opendirve_map_file(self.open_drive_map_name, self.open_drive_map_data)
            if os.environ["CONTROL_MODE"] == "autoware":
                if self.carla_gnss_process is None and "fsm_lab".lower() in os.environ["FREE_MAP_NAME"]:
                    self.carla_gnss_start()
                if self.carla_gnss_process is None and "0516" in os.environ["FREE_MAP_NAME"]:
                    self.carla_gnss_start()
                if self.bridge_mode == "free" or self.bridge_mode == "srunner":
                    self.auto_init_local_agent(self.agent_role_name, town_map_name, '', 'true')
                elif self.bridge_mode == "leaderboard":
                    self.auto_init_local_agent(self.agent_role_name, town_map_name, self.topic_waypoints, "false")
                else:
                    self.auto_init_local_agent(self.agent_role_name, town_map_name, self.topic_waypoints, "false")
                
            if self._global_plan_world_coord:
                self.publish_plan()
        
        if self.lidar_slam_process is None and os.environ["RUNNING_MODE"] == "record":
            self.lidar_slam_start()
        
        # 设置当前时间戳
        with self._state_lock:
            self.timestamp = timestamp
        self.counter += 1
        
        # 改造清单第4项：发布仿真时钟（sim_time）
        seconds = int(self.timestamp)
        nanoseconds = int((self.timestamp - int(self.timestamp)) * 1000000000.0)
        obj_clock = Clock()
        obj_clock.clock = Time(sec=seconds, nanosec=nanoseconds)
        self.clock_publisher.publish(obj_clock)

        # Check if stack is still running.
        if self.stack_process and self.stack_process.poll() is not None:
            raise RuntimeError("Stack exited with: {} {}".format(self.stack_process.returncode, self.stack_process.communicate()[0]))
        
        # Wait 2 second before publish the global path.
        if self._global_plan_world_coord and (self.timestamp - self.global_plan_published_time) > 2.0:
            self.global_plan_published_time = self.timestamp
            self.publish_plan()
        
        # Publish the ego vehicle transform.
        self.publish_ego_vehicle_transform()
        self.publish_initial_pose()
        self.publish_odometry()
        
        # 改造清单第6项：单帧在途门控 - 检查是否可以发布传感器数据
        if self.sync_bridge.can_publish_frame(self.counter):
            # Publish data of all sensors with sequence number.
            for key, val in input_data.items():
                sensor_type = self.id_to_sensor_type_map[key]
                if self.manual_data_debug:
                    print(key)
                
                if sensor_type == "sensor.camera.rgb":
                    self.publish_camera(key, val[1], self.counter, wall_time_step_start)
                elif sensor_type == "sensor.opendrive_map":
                    self.open_drive_map_data = val[1]["opendrive"]
                    self.open_drive_map_name = self.get_map_name(CarlaDataProvider.get_map().name)
                    self.publish_hd_map(key, val[1], self.open_drive_map_name)
                elif sensor_type == "sensor.other.gnss":
                    self.publish_gnss(key, val[1], self.counter, wall_time_step_start)
                elif sensor_type == "sensor.lidar.ray_cast":
                    self.publish_lidar(key, val[1], self.id_to_lider_frame_id[key], self.counter, wall_time_step_start)
                elif sensor_type == "sensor.speedometer":
                    self.publish_can(key, val[1], self.counter, wall_time_step_start)
                elif sensor_type == "sensor.other.imu":
                    self.publish_imu(key, val[1], self.counter, wall_time_step_start)
                elif self.manual_data_debug:
                    print("Additional Sensor !!")
                    print(key)
            
            # 标记帧已发布
            self.sync_bridge.mark_frame_published(self.counter)
        else:
            if self.strict_sync:
                print(f"Frame {self.counter} skipped due to single-frame-in-flight gate")
        
        with self._state_lock:
            return self.current_control
    
    def destroy(self):
        """
        Cleanup of all ROS publishers.
        """
        rclpy.shutdown()
        self.spin_thread.join()
        self.terminate_processes()
        if self.stack_process and self.stack_process.poll() is None:
            print("Terminating the autoware stack...")
            self.stack_process.terminate()
            print("Waiting for termination of autoware stack...")
            self.stack_process.wait()
            print("Terminated autoware stack in 5 .. 4 .. 3 .. 2 .. 1")
            time.sleep(5)

        if self.lidar_slam_process and self.lidar_slam_process.poll() is None:
            print("Save the recorded lidar point cloud...")
            print(subprocess.run(["ros2", "service", "call", "/map_save", "std_srvs/Empty"], capture_output=True, text=True))
            print("Terminating the lidar slam stack...")
            self.lidar_slam_process.terminate()
            print("Waiting for termination of lidar slam stack...")
            self.lidar_slam_process.wait()
            print("Terminated lidar slam stack in 5 .. 4 .. 3 .. 2 .. 1")
            time.sleep(5)

        if self.carla_gnss_process and self.carla_gnss_process.poll() is None:
            print("Terminating the carla gnss stack...")
            self.carla_gnss_process.terminate()
            print("Waiting for termination of carla gnss stack...")
            self.carla_gnss_process.wait()
            print("Terminated carla gnss stack in 5 .. 4 .. 3 .. 2 .. 1")
            time.sleep(5)

    ###############################################################################################################
    #
    #   ROS2 订阅者初始化
    #
    ###############################################################################################################
    def init_subscribers(self):
        # Subscribe the initalization spawn point for the vehicle.
        if self.remote_connection:
            self.init_spawn_point_sub = self.ros2_node.create_subscription(
                PoseStamped, f"/init/{self.agent_role_name}/transform", self.on_init_spawn_point_callback, 1,
            )
        
        # Subscribe the vehicle control topic.
        if os.environ["CONTROL_MODE"] == "autoware":
            # 改造清单第7项：使用严格同步的QoS配置
            control_qos = self.sync_bridge.sensor_qos
            self.auto_vehicle_control_sub = self.ros2_node.create_subscription(
                AckermannControlCommand, "/control/command/control_cmd", self.on_auto_vehicle_control_callback, control_qos,
            )
            self.auto_vehicle_initialpose_sub = self.ros2_node.create_subscription(
                PoseWithCovarianceStamped, "/initialpose", self.on_auto_vehicle_initialpose_callback, 1,
            )
        elif os.environ["CONTROL_MODE"] == "teleop":
            self.vehicle_control_sub = self.ros2_node.create_subscription(
                TwistStamped, f"{self.topic_base}/carla_op_controller_cmd", self.on_vehicle_control_callback, 1,
            )
        elif os.environ["CONTROL_MODE"] == "follow":
            self.real_vehicle_transform_sub = self.ros2_node.create_subscription(
                PoseStamped, f"/real/{self.agent_role_name}/transform", self.on_real_vehicle_transform_skip_control_callback, 1,
            )
        elif os.environ["CONTROL_MODE"] == "pygame":
            print("Controlling has been assigned to pygame window, please go to the pygame window and use wasd to control the ego-vehicle!")
            print("Hints: The pygame control mode has two sub-control modes 'Autopilot in Carla' and 'Window (WASD)', please press 'c' or 'p' to switch the sub-control modes respectively!")
            if os.environ["RUNNING_MODE"] == "record":
                print("Hints: You are in 'record' running mode now.")
                print("Hints: After rviz opening, please wait for 2 or 5 seconds to start moving the car.")
                print("Hints: Before moving the car in pygame window, please press 's' to free the brake first to get more robust point cloud.")
        else:
            raise ValueError(f"Invalid CONTROL_MODE={os.environ['CONTROL_MODE']} has been recieved! CONTROL_MODE should only be one of ['autoware', 'pygame', 'follow', 'teleop']")
        
        # Subscribe the vehicle camera topic.
        camera_qos = self.sync_bridge.sensor_qos
        self.center_camera_sub = self.ros2_node.create_subscription(
            Image, f"{self.topic_base}/sensing/camera/traffic_light/image_raw", self.center_camera_callback, camera_qos
        )
        self.back_camear_sub = self.ros2_node.create_subscription(
            Image, f"{self.topic_base}/sensing/camera/vehicle_back/image_raw", self.back_camera_callback, camera_qos
        )
        self.bev_camera_sub = self.ros2_node.create_subscription(
            Image, f"{self.topic_base}/sensing/camera/vehicle_bev/image_raw", self.bev_camera_callback, camera_qos
        )

    ###############################################################################################################
    #
    #   ROS2 发布者初始化
    #
    ###############################################################################################################
    def init_publishers(self):
        # Publish the spawn point initialization status.
        if self.remote_connection:
            self.spawn_point_initialization_status_publisher = self.ros2_node.create_publisher(Bool, f"/init/{self.agent_role_name}/spawn_point_initialization_status", 1)
            self.spawn_point_initialization_status_publisher_timer = self.ros2_node.create_timer(0.001, self.on_init_spawn_point_feedback_callback)

        # Publish the waypoint of the ego-vehicle.
        self.waypoint_publisher = self.ros2_node.create_publisher(Path, self.topic_waypoints, 1)
        self.initial_pose_publisher_ = self.ros2_node.create_publisher(
            PoseStamped,
            '/initial_pose',
            10)
        
        # Publish the transform of the ego-vehicle.
        self.ego_vehicle_transform_publisher = self.ros2_node.create_publisher(PoseWithCovarianceStamped, f"{self.topic_base}/vehicle_transform", 1)

        # Publish all the sensors of the ego-vehicle.
        for sensor in self.sensors():
            self.id_to_sensor_type_map[sensor["id"]] = sensor["type"]
            sensor_qos = self.sync_bridge.sensor_qos  # 使用严格同步QoS
            
            if sensor["type"] == "sensor.camera.rgb":
                if sensor["id"] == "Center":
                    self.publisher_map[sensor["id"]] = self.ros2_node.create_publisher(
                        Image, f"{self.topic_base}/sensing/camera/traffic_light/image_raw", sensor_qos,
                    )
                    self.id_to_camera_info_map[sensor["id"]] = self.build_camera_info(sensor)
                    self.publisher_map[sensor["id"] + "_info"] = self.ros2_node.create_publisher(
                        CameraInfo, f"{self.topic_base}/sensing/camera/traffic_light/camera_info", sensor_qos,
                    )
                else:
                    self.publisher_map[sensor["id"]] = self.ros2_node.create_publisher(
                        Image, f"{self.topic_base}/sensing/camera/vehicle_{sensor['id'].lower()}/image_raw", sensor_qos,
                    )
                    self.id_to_camera_info_map[sensor["id"]] = self.build_camera_info(sensor)
                    self.publisher_map[sensor["id"] + "_info"] = self.ros2_node.create_publisher(
                        CameraInfo, f"{self.topic_base}/sensing/camera/vehicle_{sensor['id'].lower()}/camera_info", sensor_qos,
                    )
            elif sensor["type"] == "sensor.lidar.ray_cast":
                self.id_to_lider_frame_id[sensor["id"]] = sensor["frame_id"]
                if os.environ["RUNNING_MODE"] == "record":
                    self.lidar_attributes_map[sensor["id"]] = sensor.get("attributes", {})
                    self.sensing_cloud_publisher = self.ros2_node.create_publisher(
                        PointCloud2, f"/velodyne_points", sensor_qos,
                    )
                else:
                    self.sensing_cloud_publisher = self.ros2_node.create_publisher(
                        PointCloud2, f"{self.topic_base}/carla_pointcloud", sensor_qos,
                    )
            elif sensor["type"] == "sensor.other.gnss":
                self.publisher_map[sensor["id"]] = self.ros2_node.create_publisher(
                    NavSatFix, f"{self.topic_base}/carla_nav_sat_fix", sensor_qos,
                )
            elif sensor["type"] == "sensor.speedometer":
                if not self.vehicle_status_publisher:
                    self.vehicle_status_publisher = self.ros2_node.create_publisher(
                        Odometry, f"{self.topic_base}/odo", sensor_qos,
                    )
                # Initialize the autoware controller topic publisher.
                if not self.auto_velocity_status_publisher:
                    self.auto_velocity_status_publisher = self.ros2_node.create_publisher(
                        VelocityReport, "/vehicle/status/velocity_status", sensor_qos,
                    )
                if not self.auto_steering_status_publisher:
                    self.auto_steering_status_publisher = self.ros2_node.create_publisher(
                        SteeringReport, "/vehicle/status/steering_status", sensor_qos,
                    )
                if not self.auto_gear_status_publisher:
                    self.auto_gear_status_publisher = self.ros2_node.create_publisher(
                        GearReport, "/vehicle/status/gear_status", sensor_qos,
                    )
                if not self.auto_control_mode_publisher:
                    self.auto_control_mode_publisher = self.ros2_node.create_publisher(
                        ControlModeReport, "/vehicle/status/control_mode", sensor_qos,
                    )
            elif sensor["type"] == "sensor.other.imu":
                if not self.vehicle_imu_publisher:
                    if os.environ["RUNNING_MODE"] == "record":
                        self.vehicle_imu_publisher = self.ros2_node.create_publisher(
                            Imu, f"/sensing/imu/tamagawa/imu_raw", sensor_qos,
                        )
                    else:
                        self.vehicle_imu_publisher = self.ros2_node.create_publisher(
                            Imu, f"{self.topic_base}/sensing/imu/tamagawa/imu_raw", sensor_qos,
                        )
            elif sensor["type"] == "sensor.opendrive_map":
                if not self.map_file_publisher:
                    self.map_file_publisher = self.ros2_node.create_publisher(
                        String, f"{self.topic_base}/carla/map_file", 1,
                    )
            else:
                raise TypeError("Invalid sensor type: {}".format(sensor["type"]))

    ###############################################################################################################
    #
    #   回调函数
    #
    ###############################################################################################################
    def on_init_spawn_point_callback(self, data: PoseStamped):
        """
        Callback if a initial spawn point msg is received.
        """
        pose = data.pose
        carla_pose_transform = trans.ros_pose_to_carla_transform(pose)
        if self.remote_connection and not self.spawn_point_initialized:
            if self.ego_vehicle is not None:
                self.ego_vehicle.set_transform(carla_pose_transform)
                self.spawn_point_initialized = True
                print("Successfully recieve the remote vehicle's pose and initialized spawn point in carla with it.")
            else:
                print(f"[on_init_spawn_point_callback] Can't find Ego Vehicle named {self.agent_role_name}!! Make sure it is spawned!")
        else:
            print("Warning: reinitialize the spawn point from the remote vehicle is not allowed! Please reboot.")

    def on_init_spawn_point_feedback_callback(self):
        """
        Callback if a initial spawn point msg is received.
        """
        self.spawn_point_initialization_status = Bool()
        self.spawn_point_initialization_status.data = self.spawn_point_initialized
        self.spawn_point_initialization_status_publisher.publish(self.spawn_point_initialization_status)

    def on_auto_vehicle_initialpose_callback(self, data: PoseWithCovarianceStamped):
        """
        Callback if a initialpose msg is received.
        """
        pose = data.pose.pose
        pose.position.z += 2.0
        carla_pose_transform = trans.ros_pose_to_carla_transform(pose)
        if self.ego_vehicle is not None:
            self.ego_vehicle.set_transform(carla_pose_transform)
        else:
            print(f"[on_auto_vehicle_initialpose_callback] Can't find Ego Vehicle named {self.agent_role_name}!! Make sure it is spawned!")
    
    def on_auto_vehicle_control_callback(self, data):
        """
        改造清单第7项：命令配对规则的实现
        Callback if an autoware vehicle control command is received.
        """
        # 记录命令接收的wall-time（用于延迟测量）
        wall_time_cmd_rx = time.time()
        
        # 获取命令的时间戳（sim_time）
        cmd_stamp = data.stamp.sec + data.stamp.nanosec * 1e-9
        
        # 严格同步模式下的命令验证
        if self.strict_sync and hasattr(self, 'timestamp') and self.timestamp is not None:
            # 改造清单第7项：检查命令时间戳是否≥当前帧sim_time
            with self._state_lock:
                current_sim_time = self.timestamp
            if cmd_stamp < current_sim_time:
                print(f"Warning: Received command with stamp {cmd_stamp:.6f} < current sim_time {current_sim_time:.6f}, ignoring...")
                return
            
            # 日志记录（改造清单第10项）
            if self.manual_data_debug:
                print(f"Command received: stamp={cmd_stamp:.6f}, current_sim_time={current_sim_time:.6f}, wall_time={wall_time_cmd_rx:.6f}")

        # FSM Lab Updated controller.
        cmd = carla.VehicleControl()
        if abs(data.longitudinal.acceleration) <= 1.5:
            cmd.gear = 1
        else:
            cmd.gear = 0
        
        if data.longitudinal.speed > 0:
            cmd.reverse = False
            cmd.steer = (-data.lateral.steering_tire_angle / self.max_steer_angle) * self.steering_factor
        elif data.longitudinal.speed < 0:
            cmd.reverse = True
            cmd.steer = (-data.lateral.steering_tire_angle / self.max_steer_angle) * self.reverse_steering_factor
            self.speed = 0.0
        else:
            cmd.reverse = False
            self.speed = 0.0
        
        speed_diff = data.longitudinal.speed - self.speed

        if speed_diff > 0:
            cmd.throttle = 0.75
            cmd.brake = 0.0
        elif speed_diff < 0:
            if cmd.reverse:
                cmd.throttle = 0.30
                cmd.brake = 0.0
            else:
                cmd.throttle = 0.0
                if data.longitudinal.speed <= 0.0:
                    cmd.brake = 0.75
                elif speed_diff > -1:
                    cmd.brake = 0.0
                else:
                    cmd.brake = 0.01
        else:
            cmd.throttle = 0.0
            cmd.brake = 0.75
        
        with self._state_lock:
            self.current_control = cmd
        self.step_mode_possible = True

    def on_vehicle_control_callback(self, data):
        """
        Callback if a vehicle control command is received (not from autoware).
        """
        cmd = carla.VehicleControl()
        cmd.throttle = data.twist.linear.x / 100.0
        cmd.steer = data.twist.angular.z / 100.0
        cmd.brake = data.twist.linear.y / 100.0
        with self._state_lock:
            self.current_control = cmd
        self.step_mode_possible = True
    
    def on_real_vehicle_transform_skip_control_callback(self, data: PoseStamped):
        """
        Callback to skip to the transform location according to the real vehicle.
        """
        pose = data.pose
        carla_pose_transform = trans.ros_pose_to_carla_transform(pose)
        if self.ego_vehicle is not None:
            self.ego_vehicle.set_transform(carla_pose_transform)
        else:
            print(f"[on_real_vehicle_transform_skip_control_callback] Can't find Ego Vehicle named {self.agent_role_name}!! Make sure it is spawned!")

    def center_camera_callback(self, data):
        """
        Callback to get the center camera image.
        """
        temp_camera = self.rosimg_to_cvimg(data)
        temp_camera = cv2.flip(cv2.rotate(temp_camera, cv2.ROTATE_90_COUNTERCLOCKWISE), 0)
        temp_camera = cv2.resize(temp_camera, (200, 300))
        self.center_camera = temp_camera
    
    def back_camera_callback(self, data):
        """
        Callback to get the back camera image.
        """
        temp_camera = self.rosimg_to_cvimg(data)
        temp_camera = cv2.rotate(temp_camera, cv2.ROTATE_90_COUNTERCLOCKWISE)
        temp_camera = cv2.resize(temp_camera, (200, 300))
        self.back_camera = temp_camera
    
    def bev_camera_callback(self, data):
        """
        Callback to get the bev camera image.
        """
        temp_camera = self.rosimg_to_cvimg(data)
        temp_camera = cv2.flip(cv2.rotate(temp_camera, cv2.ROTATE_90_COUNTERCLOCKWISE), 0)
        temp_camera = cv2.resize(temp_camera, (300, 600))
        self.bev_camera = temp_camera

    ###############################################################################################################
    #
    #   发布处理函数（带严格同步支持）
    #
    ###############################################################################################################
    def publish_plan(self):
        """
        Publish the global plan.
        """
        msg = Path()
        msg.header = self.get_header()
        msg.header.frame_id = "map"

        for wp in self._global_plan_world_coord:
            pose = PoseStamped()
            pose.pose.position.x = wp[0].location.x
            pose.pose.position.y = -wp[0].location.y
            pose.pose.position.z = wp[0].location.z
            quaternion = euler2quat(0, 0, -math.radians(wp[0].rotation.yaw))
            pose.pose.orientation.x = quaternion[0]
            pose.pose.orientation.y = quaternion[1]
            pose.pose.orientation.z = quaternion[2]
            pose.pose.orientation.w = quaternion[3]
            msg.poses.append(pose)
        
        self.waypoint_publisher.publish(msg)
    
    def publish_lidar(self, sensor_id, data, frame_id="velodyne_top", seq=0, source_wall_time=None):
        """
        改造清单第10项：带时间戳埋点的LiDAR发布
        """
        if hasattr(self, 'lidar_freq') and self.checkFrequency(self.lidar_publish_prev_time, self.lidar_freq):
            return
        self.lidar_publish_prev_time = datetime.datetime.now()
        
        # 记录桥接发布时刻（改造清单第10项）
        bridge_tx_wall_time = time.time()

        # 获取LiDAR属性
        if not hasattr(self, 'lidar_attributes_map'):
            print("Error: Lidar attributes map not found.")
            return

        lidar_attributes = self.lidar_attributes_map.get(sensor_id, {})
        try:
            channels = int(lidar_attributes.get("channels", "32"))
            rotation_frequency = float(lidar_attributes.get("rotation_frequency", "20.0"))
            upper_fov = float(lidar_attributes.get("upper_fov", "10.0"))
            lower_fov = float(lidar_attributes.get("lower_fov", "-30.0"))
        except ValueError as e:
            print(f"Error: Invalid Lidar attribute for {sensor_id}: {e}")
            return

        # 向量化计算
        lidar_data = np.frombuffer(data, dtype=np.float32)
        if lidar_data.shape[0] % 4 != 0:
            print(f"Cannot Reshape LIDAR Data buffer for {frame_id}")
            return
        lidar_data = np.reshape(lidar_data, (-1, 4))

        # 坐标系转换
        x_ros = lidar_data[:, 1]
        y_ros = lidar_data[:, 0]
        z_ros = lidar_data[:, 2]
        intensity = lidar_data[:, 3]

        # 计算ring
        horizontal_dist = np.sqrt(x_ros**2 + y_ros**2)
        vertical_angle = np.arctan2(z_ros, horizontal_dist)
        vertical_angle_deg = np.degrees(vertical_angle)
        
        fov_range = upper_fov - lower_fov
        if abs(fov_range) < 1e-6: 
            fov_range = 360.0

        normalized_angle = (vertical_angle_deg - lower_fov) / fov_range
        ring = (normalized_angle * (channels - 1)).astype(np.uint16)
        np.clip(ring, 0, channels - 1, out=ring)

        # 计算time
        scan_duration = 1.0 / rotation_frequency
        azimuth = np.arctan2(y_ros, x_ros)
        time_field = ((azimuth + np.pi) / (2 * np.pi)) * scan_duration
        time_field = time_field.astype(np.float32)

        # 创建结构化数组
        processed_points = np.empty(len(x_ros), dtype=[
            ('x', np.float32),
            ('y', np.float32),
            ('z', np.float32),
            ('intensity', np.float32),
            ('ring', np.uint16),
            ('time', np.float32)
        ])
        processed_points['x'] = x_ros
        processed_points['y'] = y_ros
        processed_points['z'] = z_ros
        processed_points['intensity'] = intensity
        processed_points['ring'] = ring
        processed_points['time'] = time_field

        # 定义字段
        fields = [
            PointField(name='x',         offset=0,  datatype=PointField.FLOAT32, count=1),
            PointField(name='y',         offset=4,  datatype=PointField.FLOAT32, count=1),
            PointField(name='z',         offset=8,  datatype=PointField.FLOAT32, count=1),
            PointField(name='intensity', offset=12, datatype=PointField.FLOAT32, count=1),
            PointField(name='ring',      offset=16, datatype=PointField.UINT16,  count=1),
            PointField(name='time',      offset=18, datatype=PointField.FLOAT32, count=1) 
        ]

        # 创建并发布消息
        header = self.get_header()
        if frame_id == "velodyne_top" and os.environ.get("RUNNING_MODE") == "record":
            header.frame_id = "velodyne"
        else:
            header.frame_id = frame_id

        # 改造清单第10项：添加自定义字段用于时间追踪
        # 注意：这里我们将时间戳信息编码到header中，实际实现中可能需要自定义消息类型

        try:
            msg = create_cloud(header, fields, processed_points)
            if hasattr(self, 'sensing_cloud_publisher') and self.sensing_cloud_publisher is not None:
                self.sensing_cloud_publisher.publish(msg)
                
                # 严格同步模式下的日志记录
                if self.strict_sync and self.manual_data_debug:
                    print(f"LiDAR published: seq={seq}, bridge_tx_wall={bridge_tx_wall_time:.6f}")
        except Exception as e:
            print(f"Error creating PointCloud2 for {sensor_id}: {e}")

    def publish_gnss(self, sensor_id, data, seq=0, source_wall_time=None):
        """
        改造清单第10项：带时间戳埋点的GNSS发布
        """
        if self.checkFrequency(self.gnss_publish_prev_time, self.gnss_freq):
            return
        
        self.gnss_publish_prev_time = datetime.datetime.now()
        bridge_tx_wall_time = time.time()

        msg = NavSatFix()
        msg.header = self.get_header()
        msg.header.frame_id = "gnss_link"
        msg.latitude = data[0]
        msg.longitude = data[1]
        msg.altitude = data[2]
        msg.status.status = NavSatStatus.STATUS_SBAS_FIX
        msg.status.service = NavSatStatus.SERVICE_GPS | NavSatStatus.SERVICE_GLONASS | NavSatStatus.SERVICE_COMPASS | NavSatStatus.SERVICE_GALILEO
        
        self.publisher_map[sensor_id].publish(msg)
        
        if self.strict_sync and self.manual_data_debug:
            print(f"GNSS published: seq={seq}, bridge_tx_wall={bridge_tx_wall_time:.6f}")

    def publish_camera(self, sensor_id, data, seq=0, source_wall_time=None):
        """
        改造清单第10项：带时间戳埋点的相机发布
        """
        camera_publish_prev_time = self.camera_publish_prev_time[sensor_id]
        if self.checkFrequency(camera_publish_prev_time, self.camera_freq):
            return
        
        self.camera_publish_prev_time[sensor_id] = datetime.datetime.now()
        bridge_tx_wall_time = time.time()

        msg = self.cv_bridge.cv2_to_imgmsg(data, encoding="bgra8")
        msg.header = self.get_header()
        if sensor_id == "Center":
            msg.header.frame_id = "traffic_light_left_camera/camera_link"
        else:
            msg.header.frame_id = f"vehicle_{sensor_id.lower()}/camera_link"

        cam_info = self.id_to_camera_info_map[sensor_id]
        cam_info.header = msg.header
        self.publisher_map[sensor_id + "_info"].publish(cam_info)
        self.publisher_map[sensor_id].publish(msg)
        
        if self.strict_sync and self.manual_data_debug:
            print(f"Camera {sensor_id} published: seq={seq}, bridge_tx_wall={bridge_tx_wall_time:.6f}")
    
    def publish_imu(self, sensor_id, data, seq=0, source_wall_time=None):
        """
        改造清单第10项：带时间戳埋点的IMU发布
        """
        if self.checkFrequency(self.imu_publish_prev_time, self.imu_freq):
            return
        
        self.imu_publish_prev_time = datetime.datetime.now()
        bridge_tx_wall_time = time.time()

        imu_msg = Imu()
        imu_msg.header = self.get_header()
        imu_msg.header.frame_id = "tamagawa/imu_link"

        imu_msg.linear_acceleration.x = data[0]
        imu_msg.linear_acceleration.y = -data[1]
        imu_msg.linear_acceleration.z = data[2]

        imu_msg.angular_velocity.x = -data[3]
        imu_msg.angular_velocity.y = data[4]
        imu_msg.angular_velocity.z = -data[5]

        ros_pose = trans.carla_transform_to_ros_pose(self.get_ego_vehicle().get_transform())
        imu_msg.orientation = ros_pose.orientation

        self.vehicle_imu_publisher.publish(imu_msg)
        
        if self.strict_sync and self.manual_data_debug:
            print(f"IMU published: seq={seq}, bridge_tx_wall={bridge_tx_wall_time:.6f}")
    
    def publish_can(self, sensor_id, data, seq=0, source_wall_time=None):
        """
        改造清单第10项：带时间戳埋点的CAN发布
        """
        if self.checkFrequency(self.can_publish_prev_time, self.can_freq):
            return
        
        self.can_publish_prev_time = datetime.datetime.now()
        bridge_tx_wall_time = time.time()
        self.speed = data["speed"]

        # 发布给 Autoware 的各种状态报告
        if os.environ["CONTROL_MODE"] == "autoware":
            # Velocity Report
            vel_rep = VelocityReport()
            vel_rep.header = self.get_header()
            vel_rep.header.frame_id = "base_link"
            vel_rep.longitudinal_velocity = self.speed
            vel_rep.heading_rate = 0.0 
            self.auto_velocity_status_publisher.publish(vel_rep)

            # Steering Report
            steer_rep = SteeringReport()
            if self.current_control.reverse:
                steer_rep.steering_tire_angle = (-self.current_control.steer * self.max_steer_angle) / self.reverse_steering_factor
            else:
                steer_rep.steering_tire_angle = (-self.current_control.steer * self.max_steer_angle) / self.steering_factor
            self.auto_steering_status_publisher.publish(steer_rep)

            # Gear Report
            gear_rep = GearReport()
            gear_rep.stamp = self.get_header().stamp
            if self.current_control.gear == 1:
                if self.current_control.reverse:
                    gear_rep.report = GearReport.REVERSE
                else:
                    gear_rep.report = GearReport.DRIVE
            else:
                gear_rep.report = GearReport.PARK
            self.auto_gear_status_publisher.publish(gear_rep)

            # Control Mode Report
            control_mode_rep = ControlModeReport()
            control_mode_rep.stamp = self.get_header().stamp
            control_mode_rep.mode = ControlModeReport.AUTONOMOUS
            self.auto_control_mode_publisher.publish(control_mode_rep)
        
        if self.strict_sync and self.manual_data_debug:
            print(f"CAN published: seq={seq}, bridge_tx_wall={bridge_tx_wall_time:.6f}")

    def publish_ego_vehicle_transform(self):
        """
        Publish ego vehicle transform.
        """
        if self.checkFrequency(self.ego_vehicle_transform_publish_prev_time, self.ego_vehicle_transform_freq):
            return
        
        ego_vehicle_transform = PoseWithCovariance()
        ego_vehicle_transform.pose = trans.carla_transform_to_ros_pose(self.get_ego_vehicle().get_transform())

        pos_msg = PoseWithCovarianceStamped()
        pos_msg.pose = ego_vehicle_transform
        pos_msg.header = self.get_header()
        self.ego_vehicle_transform_publisher.publish(pos_msg)
    
    def publish_hd_map(self, sensor_id, data, map_name):
        """
        Publish hd map data.
        """
        if self.current_map_name != map_name:
            self.current_map_name = map_name
        if self.map_file_publisher:
            data_msg = String()
            data_msg.data = data["opendrive"]
            self.map_file_publisher.publish(data_msg)

    def publish_odometry(self):
        """
        发布正确的里程计消息
        """
        ego_vehicle = self.get_ego_vehicle()
        transform = ego_vehicle.get_transform()
        velocity = ego_vehicle.get_velocity()
        angular_velocity = ego_vehicle.get_angular_velocity()

        # 准备 Pose 部分
        pose_msg = PoseWithCovariance()
        pose_msg.pose = trans.carla_transform_to_ros_pose(transform)
        pose_msg.covariance[0] = 0.01   # x
        pose_msg.covariance[7] = 0.01   # y
        pose_msg.covariance[14] = 0.01  # z
        pose_msg.covariance[21] = 0.001 # roll
        pose_msg.covariance[28] = 0.001 # pitch
        pose_msg.covariance[35] = 0.001 # yaw

        # 准备 Twist 部分
        twist_msg = TwistWithCovariance()
        
        # 线速度转换
        forward_vector = transform.get_forward_vector()
        forward_vec_np = np.array([forward_vector.x, forward_vector.y, forward_vector.z])
        velocity_np = np.array([velocity.x, velocity.y, velocity.z])
        
        twist_msg.twist.linear.x = np.dot(velocity_np, forward_vec_np)
        twist_msg.twist.linear.y = 0.0
        twist_msg.twist.linear.z = 0.0

        # 角速度转换
        twist_msg.twist.angular.x = -angular_velocity.x
        twist_msg.twist.angular.y = angular_velocity.y
        twist_msg.twist.angular.z = -angular_velocity.z

        twist_msg.covariance[0] = 0.01   # vx
        twist_msg.covariance[7] = 0.01   # vy
        twist_msg.covariance[35] = 0.01  # wz

        # 组装并发布 Odometry 消息
        odo_msg = Odometry()
        odo_msg.header = self.get_header()
        odo_msg.header.frame_id = "odom"
        odo_msg.child_frame_id = "base_link"
        odo_msg.pose = pose_msg
        odo_msg.twist = twist_msg
        
        if self.vehicle_status_publisher:
            self.vehicle_status_publisher.publish(odo_msg)

    def publish_initial_pose(self):
        """
        发布初始位姿
        """
        pose_msg = PoseStamped()
        pose_msg.header = self.get_header()
        pose_msg.header.frame_id = 'map'
        pose_msg.pose = trans.carla_transform_to_ros_pose(self.get_ego_vehicle().get_transform())
        self.initial_pose_publisher_.publish(pose_msg)

    ###############################################################################################################
    #
    #   其他处理函数
    #
    ###############################################################################################################
    def use_stepping_mode(self):
        """
        Overload this function to use stepping mode.
        """
        return False

    def rosimg_to_cvimg(self, data):
        cv_image = self.bridge.imgmsg_to_cv2(data, "bgr8")
        return cv_image

    def checkFrequency(self, prev_time, target_freq):
        time_delta = (datetime.datetime.now() - prev_time).total_seconds()
        if time_delta == 0:
            return False  # 除零保护
        if 1.0 / time_delta >= target_freq:
            return True
        return False
    
    def write_opendirve_map_file(self, map_name, map_data):
        team_code_path = os.environ["OP_AGENT_ROOT"]
        if not team_code_path or not os.path.exists(team_code_path):
            raise IOError("Path '{}' defined by OP_AGENT_ROOT invalid.".format(team_code_path))
        opendrive_map_path = "{}/hdmaps/{}.xodr".format(team_code_path, map_name)
        os.makedirs(f"{team_code_path}/hdmaps/", exist_ok=True)
        f = open(opendrive_map_path, "w")
        f.write(map_data)
        f.close()
    
    def get_camera_snapshots(self):
        return self.center_camera, self.back_camera, self.bev_camera

    def get_ego_vehicle(self):
        for vehicle in CarlaDataProvider.get_world().get_actors().filter("vehicle.*"):
            if vehicle.attributes["role_name"] == self.agent_role_name:
                return vehicle
        return None
    
    def get_header(self):
        """
        改造清单第4项：返回基于sim_time的ROS消息头
        """
        header = Header()
        seconds = int(self.timestamp)
        nanoseconds = int((self.timestamp - int(self.timestamp)) * 1000000000.0)
        header.stamp = Time(sec=seconds, nanosec=nanoseconds)
        return header
    
    def get_map_name(self, map_full_name):
        if map_full_name is None:
            return None
        name_start_index = map_full_name.rfind("/")
        if name_start_index == -1:
            name_start_index = 0
        else:
            name_start_index = name_start_index + 1
        
        return map_full_name[name_start_index:len(map_full_name)]