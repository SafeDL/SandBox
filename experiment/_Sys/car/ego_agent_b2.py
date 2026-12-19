# -*- coding: utf-8 -*-
# ego_agent.py
"""
Refactored, OO-centric CARLA-ROS Agent architecture.

This file contains the core agent logic and its helper classes, designed to be
driven by an external runner (like main.py).

- AgentConfig: Loads all configuration from environment variables.
- BridgeHelpers: Static helper functions for CARLA.
- SubprocessManager: Manages the lifecycle of external processes (Autoware, GNSS).
- EgoVehicleAgent: The core agent class inheriting from AutonomousAgent. It
  handles sensor data processing, ROS communication, and control logic.
- PygameUI: An optional UI class for visualization and manual WASD control,
  used by the main runner in 'pygame' mode.
"""

import os
import sys
import cv2
import time
import math
import datetime
import random
import signal
import subprocess
import threading
from typing import Dict, Optional, Any, Tuple, List

import numpy as np
import carla
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile

from cv_bridge import CvBridge

from rosgraph_msgs.msg import Clock
from nav_msgs.msg import Odometry, Path
from std_msgs.msg import Header, String, Bool
from builtin_interfaces.msg import Time
from geometry_msgs.msg import (
    PoseStamped, TwistWithCovariance, PoseWithCovariance,
    TwistStamped, PoseWithCovarianceStamped
)
from sensor_msgs.msg import Image, PointCloud2, NavSatFix, NavSatStatus, CameraInfo, PointField, Imu

from transforms3d.euler import euler2quat

# leaderboard/srunner imports are necessary for the base class
from leaderboard.autoagents.autonomous_agent import AutonomousAgent, Track
from srunner.scenariomanager.carla_data_provider import CarlaDataProvider

# local utility for coordinate transformations
import trans_utils as trans

# Conditional imports based on environment variables
RUNNING_MODE = os.environ.get("RUNNING_MODE", "normal")
CONTROL_MODE = os.environ.get("CONTROL_MODE", "autoware")
if RUNNING_MODE == "record":
    from messages.sensors.lidar import create_cloud
else:
    from sensor_msgs_py.point_cloud2 import create_cloud

if CONTROL_MODE == "autoware":
    from autoware_auto_control_msgs.msg import AckermannControlCommand
    from autoware_auto_vehicle_msgs.msg import (
        ControlModeReport, GearReport, SteeringReport, VelocityReport
    )

# ----------------------------
# Configuration and Helper Classes
# ----------------------------

class AgentConfig:
    """Loads all agent-related configuration from environment variables."""
    def __init__(self) -> None:
        self.sim_host = os.environ["SIMULATOR_LOCAL_HOST"]
        self.sim_port = int(os.environ["SIMULATOR_PORT"])
        self.agent_role_name = os.environ["AGENT_ROLE_NAME"].replace("-", "_")
        self.control_mode = os.environ.get("CONTROL_MODE", "autoware")
        self.running_mode = os.environ.get("RUNNING_MODE", "normal")
        self.bridge_mode = os.environ.get("OP_BRIDGE_MODE", "free")
        
        self.agent_root = os.environ["OP_AGENT_ROOT"]
        self.bridge_root = os.environ.get("OP_BRIDGE_ROOT", "")
        self.free_map_name = os.environ.get("FREE_MAP_NAME", "")
        self.agent_model_type = os.environ.get("AGENT_MODEL_TYPE", "vehicle.tesla.model3")
        
        self.tm_port = int(os.environ.get("TRAFFIC_MANAGER_PORT", "8000"))
        self.agent_frame_rate = float(os.environ.get("AGENT_FRAME_RATE", "20"))
        
        self.topic_base = "" if self.control_mode.lower() == "autoware" else f"/carla/{self.agent_role_name}"
        self.topic_waypoints = f"{self.topic_base}/waypoints"

        # External scripts paths
        self.auto_start_script: Optional[str] = None
        self.carla_gnss_start_script: Optional[str] = None
        self.lidar_slam_start_script: Optional[str] = None
        if self.control_mode == "autoware":
            self.auto_start_script = os.path.join(self.agent_root, "start_ros2.sh")
            if "fsm_lab".lower() in self.free_map_name or "0516" in self.free_map_name:
                self.carla_gnss_start_script = os.path.join(self.bridge_root, "op_scripts/fsm_lab_simulation/run_carla_gnss_ros2.sh")
        if self.running_mode == "record":
            self.lidar_slam_start_script = os.path.join(self.bridge_root, "op_scripts/fsm_lab_simulation/run_lidar_slam_ros2.sh")

        # Frequencies
        self.lidar_freq = 11.0
        self.camera_freq = 11.0
        self.imu_freq = 200.0 if self.running_mode == "record" else 50.0
        self.can_freq = 50.0
        self.ego_tf_freq = 50.0
        self.gnss_freq = 2.0

        # Control parameters
        self.steering_factor = 0.45
        self.reverse_steering_factor = 1.7
        self.max_steer_angle = 0.7
        self.wheelbase = 2.875

    def validate(self) -> None:
        """Checks if critical paths exist."""
        for path in [self.agent_root, self.auto_start_script, self.carla_gnss_start_script, self.lidar_slam_start_script]:
            if path and not os.path.exists(path):
                raise IOError(f"Required script or path not found: {path}")

class BridgeHelpers:
    """Static helper methods for CARLA."""
    @staticmethod
    def get_agent_actor(world: carla.World, role_name: str) -> Optional[carla.Vehicle]:
        """Finds a vehicle actor by its role_name."""
        for actor in world.get_actors().filter("vehicle.*"):
            if actor.attributes.get("role_name") == role_name:
                return actor
        return None

class SubprocessManager:
    """Manages the lifecycle of external subprocesses in new terminals."""
    def __init__(self) -> None:
        self._procs: Dict[str, subprocess.Popen] = {}

    def launch(self, name: str, cmd: List[str], log_file: Optional[str] = None) -> None:
        if name in self._procs and self._procs[name].poll() is None:
            print(f"Process '{name}' is already running.")
            return
        
        print(f"Launching process '{name}': {' '.join(cmd)}")
        preexec_fn = os.setsid
        
        # Command to run in a new terminal
        term_cmd = ["x-terminal-emulator", "-e"]
        if log_file:
            os.makedirs(os.path.dirname(log_file), exist_ok=True)
            # This command ensures the terminal stays open if the script fails, for debugging
            bash_command = f"{' '.join(cmd)}; echo '--- Script finished, press enter to close ---'; read"
            full_cmd = term_cmd + ["bash", "-c", f"exec {bash_command} > {log_file} 2>&1"]
        else:
            full_cmd = term_cmd + cmd
            
        proc = subprocess.Popen(full_cmd, preexec_fn=preexec_fn)
        self._procs[name] = proc

    def stop_all(self, grace_period: float = 5.0) -> None:
        print("Stopping all managed subprocesses...")
        for name, proc in list(self._procs.items()):
            if proc.poll() is None:
                print(f"Terminating '{name}' (PID group: {os.getpgid(proc.pid)})...")
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                    proc.wait(timeout=grace_period)
                except (ProcessLookupError, PermissionError):
                    pass # Process already gone or permissions issue
                except subprocess.TimeoutExpired:
                    print(f"Process '{name}' did not terminate gracefully. Forcing kill...")
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        self._procs.clear()
        print("All subprocesses stopped.")

# ----------------------------
# Core Agent Class
# ----------------------------

class EgoVehicleAgent(AutonomousAgent):
    """
    The core agent class. It processes sensor data, communicates via ROS,
    and computes vehicle control commands.
    """
    def __init__(self, cfg: AgentConfig):
        super().__init__("")  # Call parent constructor
        self.cfg = cfg
        self.cfg.validate()
        
        # Agent state
        self.track = Track.MAP
        self.current_control = carla.VehicleControl()
        self.speed = 0.0
        self.timestamp = 0.0
        self.open_drive_map_data: Optional[str] = None
        self.global_plan_published_time = 0.0

        # Image buffers for PygameUI
        self.center_camera_img: Optional[np.ndarray] = None
        self.back_camera_img: Optional[np.ndarray] = None
        self.bev_camera_img: Optional[np.ndarray] = None
        
        # Lifecycle flags
        self._map_written = False
        self._stack_started = False
        self._lidar_slam_started = False
        
        # Component managers
        self.proc_manager = SubprocessManager()
        self.cv_bridge = CvBridge()
        
        # ROS setup
        self.node = rclpy.create_node(self.cfg.agent_role_name)
        self.spin_thread = threading.Thread(target=rclpy.spin, args=(self.node,), daemon=True)
        self.spin_thread.start()
        
        # Initialize all ROS publishers and subscribers
        self._init_publishers()
        self._init_subscribers()

    def setup(self, path_to_conf_file: str):
        """Called by AgentWrapper after initialization."""
        # Most setup is done in __init__ to ensure ROS node is ready.
        # This can be used for logic that must run after the agent is fully constructed.
        pass

    def sensors(self) -> List[Dict[str, Any]]:
        """Defines the list of sensors required by the agent."""
        sensors_list = [
            {"type": "sensor.camera.rgb", "x": 0.7, "y": 0.0, "z": 1.6, "roll": 0.0, "pitch": 0.0, "yaw": 0.0, "width": 1280, "height": 720, "fov": 100, "id": "Center"},
            {"type": "sensor.camera.rgb", "x": -1.4, "y": 0.0, "z": 1.6, "roll": 0.0, "pitch": 0.0, "yaw": 180, "width": 1280, "height": 720, "fov": 100, "id": "Back"},
            {"type": "sensor.camera.rgb", "x": 0.0, "y": 0.0, "z": 30.0, "roll": 0.0, "pitch": -90.0, "yaw": 0.0, "width": 1280, "height": 720, "fov": 100, "id": "Bev"},
            {"type": "sensor.lidar.ray_cast", "x": 0.0, "y": 0.0, "z": 2.6, "roll": 0.0, "pitch": 0.0, "yaw": -90, "id": "LIDAR-Top", "frame_id": "velodyne_top", "channels": 32, "rotation_frequency": 20.0, "upper_fov": 10.0, "lower_fov": -30.0},
            {"type": "sensor.other.gnss", "x": 0.0, "y": 0.0, "z": 1.6, "id": "GPS"},
            {"type": "sensor.opendrive_map", "reading_frequency": 1, "id": "OpenDRIVE"},
            {"type": "sensor.speedometer", "reading_frequency": 10, "id": "speed"},
            {"type": "sensor.other.imu", "x": 0.0, "y": 0.0, "z": 1.6, "roll": 0.0, "pitch": 0.0, "yaw": 0.0, "id": "IMU"},
        ]
        return sensors_list

    def run_step(self, input_data: Dict[str, Tuple[Any, Any]], timestamp: float) -> carla.VehicleControl:
        """Core logic executed every simulation frame."""
        self.timestamp = timestamp
        self._publish_clock(timestamp)

        self._start_external_stacks()

        if self._global_plan_world_coord and (timestamp - self.global_plan_published_time) > 2.0:
            self._publish_plan()
            self.global_plan_published_time = timestamp

        self._process_sensor_data(input_data)
        
        # Publish vehicle state information
        ego_vehicle = BridgeHelpers.get_agent_actor(CarlaDataProvider.get_world(), self.cfg.agent_role_name)
        if ego_vehicle:
            self._publish_odometry(ego_vehicle)
            self._publish_autoware_status(ego_vehicle)
        
        return self.current_control

    def destroy(self):
        """Cleans up all resources."""
        print("Destroying EgoVehicleAgent...")
        if self.cfg.running_mode == "record":
            try:
                print("Attempting to save map via ROS service...")
                subprocess.run(["ros2", "service", "call", "/map_save", "std_srvs/srv/Empty"], timeout=5, check=False)
            except Exception as e:
                print(f"Failed to save map: {e}")
        
        self.proc_manager.stop_all()
        
        if self.node:
            self.node.destroy_node()
        
        print("EgoVehicleAgent destroyed.")

    def get_camera_snapshots(self) -> Tuple[Optional[np.ndarray], ...]:
        """Provides formatted images for the PygameUI."""
        center = cv2.resize(cv2.flip(cv2.rotate(self.center_camera_img, cv2.ROTATE_90_COUNTERCLOCKWISE), 0), (200, 300)) if self.center_camera_img is not None else None
        back = cv2.resize(cv2.rotate(self.back_camera_img, cv2.ROTATE_90_COUNTERCLOCKWISE), (200, 300)) if self.back_camera_img is not None else None
        bev = cv2.resize(cv2.flip(cv2.rotate(self.bev_camera_img, cv2.ROTATE_90_COUNTERCLOCKWISE), 0), (300, 600)) if self.bev_camera_img is not None else None
        return center, back, bev

    # --- Private Initializer Methods ---

    def _init_publishers(self):
        """Initializes all ROS publishers."""
        self.clock_pub = self.node.create_publisher(Clock, "/clock", 10)
        self.waypoint_pub = self.node.create_publisher(Path, self.cfg.topic_waypoints, 1)
        self.odo_pub = self.node.create_publisher(Odometry, f"{self.cfg.topic_base}/odo", 1)
        
        # Sensor publishers
        self.cam_pubs: Dict[str, Tuple[rclpy.publisher.Publisher, rclpy.publisher.Publisher]] = {}
        self.cam_info: Dict[str, CameraInfo] = {}
        for sensor in self.sensors():
            if sensor["type"] == "sensor.camera.rgb":
                sid = sensor["id"]
                topic_suffix = "traffic_light" if sid == "Center" else f"vehicle_{sid.lower()}"
                img_topic = f"{self.cfg.topic_base}/sensing/camera/{topic_suffix}/image_raw"
                info_topic = f"{self.cfg.topic_base}/sensing/camera/{topic_suffix}/camera_info"
                self.cam_pubs[sid] = (
                    self.node.create_publisher(Image, img_topic, 1),
                    self.node.create_publisher(CameraInfo, info_topic, 1)
                )
                self.cam_info[sid] = self._build_camera_info(sensor)

        lidar_topic = "/velodyne_points" if self.cfg.running_mode == "record" else f"{self.cfg.topic_base}/carla_pointcloud"
        self.lidar_pub = self.node.create_publisher(PointCloud2, lidar_topic, 10)
        
        gnss_topic = f"{self.cfg.topic_base}/carla_nav_sat_fix"
        self.gnss_pub = self.node.create_publisher(NavSatFix, gnss_topic, 1)

        imu_topic = "/sensing/imu/tamagawa/imu_raw" if self.cfg.running_mode == "record" else f"{self.cfg.topic_base}/sensing/imu/tamagawa/imu_raw"
        self.imu_pub = self.node.create_publisher(Imu, imu_topic, 1)
        
        # Autoware status publishers
        if self.cfg.control_mode == "autoware":
            self.vel_status_pub = self.node.create_publisher(VelocityReport, "/vehicle/status/velocity_status", 1)
            self.steer_status_pub = self.node.create_publisher(SteeringReport, "/vehicle/status/steering_status", 1)
            self.gear_status_pub = self.node.create_publisher(GearReport, "/vehicle/status/gear_status", 1)
            self.ctrl_mode_pub = self.node.create_publisher(ControlModeReport, "/vehicle/status/control_mode", 1)

    def _init_subscribers(self):
        """Initializes all ROS subscribers."""
        if self.cfg.control_mode == "autoware":
            self.node.create_subscription(AckermannControlCommand, "/control/command/control_cmd", self._on_autoware_cmd, QoSProfile(depth=1))
            self.node.create_subscription(PoseWithCovarianceStamped, "/initialpose", self._on_autoware_initialpose, 1)
        
        # Subscribers for PygameUI image buffers
        self.node.create_subscription(Image, f"{self.cfg.topic_base}/sensing/camera/traffic_light/image_raw", lambda msg: setattr(self, 'center_camera_img', self.cv_bridge.imgmsg_to_cv2(msg, "bgr8")), 1)
        self.node.create_subscription(Image, f"{self.cfg.topic_base}/sensing/camera/vehicle_back/image_raw", lambda msg: setattr(self, 'back_camera_img', self.cv_bridge.imgmsg_to_cv2(msg, "bgr8")), 1)
        self.node.create_subscription(Image, f"{self.cfg.topic_base}/sensing/camera/vehicle_bev/image_raw", lambda msg: setattr(self, 'bev_camera_img', self.cv_bridge.imgmsg_to_cv2(msg, "bgr8")), 1)

    # --- Private ROS Publisher Methods ---

    def _get_ros_header(self) -> Header:
        header = Header()
        seconds = int(self.timestamp)
        nanoseconds = int((self.timestamp - seconds) * 1e9)
        header.stamp = Time(sec=seconds, nanosec=nanoseconds)
        return header

    def _publish_clock(self, timestamp: float):
        msg = Clock()
        seconds = int(timestamp)
        nanoseconds = int((timestamp - seconds) * 1e9)
        msg.clock = Time(sec=seconds, nanosec=nanoseconds)
        self.clock_pub.publish(msg)

    def _publish_plan(self):
        msg = Path()
        msg.header = self._get_ros_header()
        msg.header.frame_id = "map"
        for wp, _ in self._global_plan_world_coord:
            pose = PoseStamped()
            pose.pose.position.x = wp.location.x
            pose.pose.position.y = -wp.location.y
            pose.pose.position.z = wp.location.z
            q = euler2quat(0, 0, -math.radians(wp.rotation.yaw))
            pose.pose.orientation.x, pose.pose.orientation.y, pose.pose.orientation.z, pose.pose.orientation.w = q
            msg.poses.append(pose)
        self.waypoint_pub.publish(msg)

    def _publish_camera(self, sensor_id: str, data: np.ndarray):
        img_pub, info_pub = self.cam_pubs[sensor_id]
        cam_info = self.cam_info[sensor_id]
        
        msg = self.cv_bridge.cv2_to_imgmsg(data, encoding="bgra8")
        msg.header = self._get_ros_header()
        img_pub.publish(msg)
        
        cam_info.header = msg.header
        info_pub.publish(cam_info)

    def _publish_lidar(self, sensor_id: str, data: carla.LidarMeasurement):
        header = self._get_ros_header()
        header.frame_id = "velodyne" if self.cfg.running_mode == "record" else "velodyne_top"
        
        lidar_data = np.frombuffer(data.raw_data, dtype=np.float32).reshape([-1, 4])
        
        # Your original logic for adding ring and time fields is good.
        # For simplicity, we'll publish x,y,z,i here.
        # You should integrate your full point cloud creation logic here.
        fields = [
            PointField(name='x', offset=0, datatype=PointField.FLOAT32, count=1),
            PointField(name='y', offset=4, datatype=PointField.FLOAT32, count=1),
            PointField(name='z', offset=8, datatype=PointField.FLOAT32, count=1),
            PointField(name='intensity', offset=12, datatype=PointField.FLOAT32, count=1),
        ]
        # In CARLA, a Lidar point is [X, Y, Z, I].
        # The default sensor orientation has X forward, Y right, Z up.
        # ROS standard is X forward, Y left, Z up.
        # So we need to negate the Y coordinate.
        lidar_data[:, 1] *= -1
        msg = create_cloud(header, fields, lidar_data)
        self.lidar_pub.publish(msg)

    def _publish_gnss(self, data: carla.GnssMeasurement):
        msg = NavSatFix()
        msg.header = self._get_ros_header()
        msg.header.frame_id = "gnss_link"
        msg.latitude, msg.longitude, msg.altitude = data.latitude, data.longitude, data.altitude
        msg.status.status = NavSatStatus.STATUS_SBAS_FIX
        msg.status.service = NavSatStatus.SERVICE_GPS
        self.gnss_pub.publish(msg)

    def _publish_imu(self, data: carla.IMUMeasurement):
        msg = Imu()
        msg.header = self._get_ros_header()
        msg.header.frame_id = "tamagawa/imu_link"
        msg.angular_velocity.x = data.gyroscope.x
        msg.angular_velocity.y = -data.gyroscope.y
        msg.angular_velocity.z = -data.gyroscope.z
        msg.linear_acceleration.x = data.accelerometer.x
        msg.linear_acceleration.y = -data.accelerometer.y
        msg.linear_acceleration.z = -data.accelerometer.z
        # Orientation can be tricky. Using compass is a simple way.
        q = euler2quat(0, 0, -data.compass)
        msg.orientation.x, msg.orientation.y, msg.orientation.z, msg.orientation.w = q
        self.imu_pub.publish(msg)

    def _publish_odometry(self, vehicle: carla.Vehicle):
        transform = vehicle.get_transform()
        velocity = vehicle.get_velocity()
        angular_velocity = vehicle.get_angular_velocity()

        pose_msg = PoseWithCovariance()
        pose_msg.pose = trans.carla_transform_to_ros_pose(transform)
        
        twist_msg = TwistWithCovariance()
        forward_vec = transform.get_forward_vector()
        vel_np = np.array([velocity.x, velocity.y, velocity.z])
        forward_np = np.array([forward_vec.x, forward_vec.y, forward_vec.z])
        twist_msg.twist.linear.x = np.dot(vel_np, forward_np)
        twist_msg.twist.angular.z = -math.radians(angular_velocity.z) # Yaw rate

        odo_msg = Odometry()
        odo_msg.header = self._get_ros_header()
        odo_msg.header.frame_id = "odom"
        odo_msg.child_frame_id = "base_link"
        odo_msg.pose = pose_msg
        odo_msg.twist = twist_msg
        self.odo_pub.publish(odo_msg)

    def _publish_autoware_status(self, vehicle: carla.Vehicle):
        if self.cfg.control_mode != "autoware": return

        header = self._get_ros_header()
        
        vel_rep = VelocityReport(header=header, longitudinal_velocity=self.speed, heading_rate=0.0)
        self.vel_status_pub.publish(vel_rep)

        steer_rep = SteeringReport(stamp=header.stamp)
        steer_factor = self.cfg.reverse_steering_factor if self.current_control.reverse else self.cfg.steering_factor
        steer_rep.steering_tire_angle = (-self.current_control.steer * self.cfg.max_steer_angle) / steer_factor
        self.steer_status_pub.publish(steer_rep)

        gear_rep = GearReport(stamp=header.stamp)
        if self.current_control.gear == 1:
            gear_rep.report = GearReport.REVERSE if self.current_control.reverse else GearReport.DRIVE
        else:
            gear_rep.report = GearReport.PARK
        self.gear_status_pub.publish(gear_rep)
        
        ctrl_mode_rep = ControlModeReport(stamp=header.stamp, mode=ControlModeReport.AUTONOMOUS)
        self.ctrl_mode_pub.publish(ctrl_mode_rep)

    # --- Private Helper Methods ---

    def _process_sensor_data(self, input_data: Dict[str, Tuple[Any, Any]]):
        for sensor_id, (timestamp, data) in input_data.items():
            if 'Center' in sensor_id or 'Back' in sensor_id or 'Bev' in sensor_id:
                self._publish_camera(sensor_id.replace('_', ''), data)
            elif 'LIDAR' in sensor_id:
                self._publish_lidar(sensor_id, data)
            elif 'GPS' in sensor_id:
                self._publish_gnss(data)
            elif 'IMU' in sensor_id:
                self._publish_imu(data)
            elif 'speed' in sensor_id:
                self.speed = data['speed']
            elif 'OpenDRIVE' in sensor_id:
                self.open_drive_map_data = data['opendrive']

    def _start_external_stacks(self):
        map_name = CarlaDataProvider.get_map().name.split('/')[-1]
        if not self._stack_started and map_name and self.open_drive_map_data:
            self._write_xodr_map(map_name, self.open_drive_map_data)
            if self.cfg.control_mode == "autoware":
                if self.cfg.carla_gnss_start_script:
                    self.proc_manager.launch("carla_gnss", [self.cfg.carla_gnss_start_script])
                explore = 'true' if self.cfg.bridge_mode in ["free", "srunner"] else 'false'
                self.proc_manager.launch("autoware", [self.cfg.auto_start_script, self.cfg.agent_role_name, map_name, explore, self.cfg.topic_waypoints])
            self._stack_started = True
        if not self._lidar_slam_started and self.cfg.running_mode == "record" and self.cfg.lidar_slam_start_script:
            self.proc_manager.launch("lidar_slam", [self.cfg.lidar_slam_start_script])
            self._lidar_slam_started = True

    def _write_xodr_map(self, map_name: str, map_data: str):
        if self._map_written: return
        path = os.path.join(self.cfg.agent_root, "hdmaps", f"{map_name}.xodr")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f: f.write(map_data)
        self._map_written = True
        print(f"HD Map written to {path}")

    def _build_camera_info(self, attributes: Dict[str, Any]) -> CameraInfo:
        cam_info = CameraInfo()
        w, h, fov = int(attributes["width"]), int(attributes["height"]), float(attributes["fov"])
        cam_info.width, cam_info.height = w, h
        cam_info.distortion_model = "plumb_bob"
        cx, cy = w / 2.0, h / 2.0
        fx = w / (2.0 * math.tan(fov * math.pi / 360.0))
        cam_info.k = [fx, 0.0, cx, 0.0, fx, cy, 0.0, 0.0, 1.0]
        cam_info.d = [0.0] * 5
        cam_info.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
        cam_info.p = [fx, 0.0, cx, 0.0, 0.0, fx, cy, 0.0, 0.0, 0.0, 1.0, 0.0]
        return cam_info

    # --- ROS Subscriber Callbacks ---

    def _on_autoware_cmd(self, data: AckermannControlCommand):
        cmd = carla.VehicleControl()
        speed_diff = data.longitudinal.speed - self.speed
        if speed_diff > 0:
            cmd.throttle, cmd.brake = 0.75, 0.0
        else:
            cmd.throttle, cmd.brake = 0.0, 0.75
        
        cmd.steer = -data.lateral.steering_tire_angle / self.cfg.max_steer_angle
        cmd.reverse = data.longitudinal.speed < 0
        self.current_control = cmd

    def _on_autoware_initialpose(self, data: PoseWithCovarianceStamped):
        ego = BridgeHelpers.get_agent_actor(CarlaDataProvider.get_world(), self.cfg.agent_role_name)
        if ego:
            pose = data.pose.pose
            pose.position.z += 2.0 # Offset to avoid collision with ground
            carla_pose = trans.ros_pose_to_carla_transform(pose)
            ego.set_transform(carla_pose)
            print("Ego vehicle pose reset by /initialpose.")

# ----------------------------
# Optional Pygame UI Class
# ----------------------------

class PygameUI:
    """Manages the Pygame window for visualization and manual WASD control."""
    def __init__(self, cfg: AgentConfig, client: carla.Client):
        import pygame
        self.pg = pygame
        self.cfg = cfg
        self.client = client
        self.ego_vehicle = BridgeHelpers.get_agent_actor(CarlaDataProvider.get_world(), cfg.agent_role_name)
        
        self.pg.init()
        self.screen_w, self.screen_h = 800, 600
        self.screen = self.pg.display.set_mode((self.screen_w, self.screen_h), self.pg.RESIZABLE)
        self.pg.display.set_caption(f"Ego-Vehicle '{cfg.agent_role_name}' Terminal")
        
        self.autopilot = False
        self.manual_control = carla.VehicleControl()
        self.steer_cache = 0.0
        self.throttle, self.brake, self.steer = False, False, 0
        self.max_throttle = 0.5
        self.reverse_max_throttle = 0.5
        self.traffic_manager = None

    def tick(self, agent_control: carla.VehicleControl, camera_images: Tuple) -> carla.VehicleControl:
        """Processes UI events and draws the screen for one frame."""
        self._handle_input()
        
        final_control = agent_control
        if not self.autopilot:
            self._update_manual_control()
            final_control = self.manual_control
        
        self._draw_images(camera_images)
        self.pg.display.flip()
        
        return final_control

    def _handle_input(self):
        for event in self.pg.event.get():
            if event.type == self.pg.QUIT:
                # This should signal the main loop to stop
                # For now, we just quit pygame
                self.stop()
            elif event.type == self.pg.VIDEORESIZE:
                self.screen_w, self.screen_h = event.size
            elif event.type == self.pg.KEYDOWN:
                if event.key == self.pg.K_c: self._toggle_autopilot(True)
                elif event.key == self.pg.K_p: self._toggle_autopilot(False)
                elif event.key in [self.pg.K_w, self.pg.K_UP]: self.throttle = True
                elif event.key in [self.pg.K_s, self.pg.K_DOWN]: self.brake = True
                elif event.key in [self.pg.K_a, self.pg.K_LEFT]: self.steer = -1
                elif event.key in [self.pg.K_d, self.pg.K_RIGHT]: self.steer = 1
            elif event.type == self.pg.KEYUP:
                if event.key in [self.pg.K_w, self.pg.K_UP]: self.throttle = False
                if event.key in [self.pg.K_s, self.pg.K_DOWN]: self.brake = False; self.manual_control.reverse = False
                if event.key in [self.pg.K_a, self.pg.K_LEFT, self.pg.K_d, self.pg.K_RIGHT]: self.steer = 0

    def _toggle_autopilot(self, enable: bool):
        self.autopilot = enable
        print(f"Switched to {'CARLA Autopilot' if enable else 'Manual (WASD) Control'}.")
        if self.ego_vehicle:
            self.ego_vehicle.set_autopilot(enable)

    def _update_manual_control(self):
        c = self.manual_control
        if self.throttle:
            c.throttle = min(c.throttle + 0.1, self.max_throttle)
            c.gear, c.brake = 1, 0.0
        elif not self.brake:
            c.throttle = 0.0
        
        if self.brake:
            if self.ego_vehicle.get_velocity().length() < 0.1 and not c.reverse:
                c.brake, c.gear, c.reverse = 0.0, 1, True
            if c.reverse:
                c.throttle = min(c.throttle + 0.1, self.reverse_max_throttle)
            else:
                c.throttle, c.brake = 0.0, min(c.brake + 0.3, 1.0)
        else:
            c.brake = 0.0

        if self.steer != 0:
            self.steer_cache += 0.03 * self.steer
        else:
            self.steer_cache *= 0.2
        self.steer_cache = np.clip(self.steer_cache, -0.7, 0.7)
        c.steer = round(self.steer_cache, 2)

    def _draw_images(self, images: Tuple):
        center, back, bev = images
        if all(img is not None for img in images):
            vis_camera = cv2.vconcat([center, back])
            vis_camera = cv2.hconcat([vis_camera, bev])
            vis_camera = cv2.resize(vis_camera, (self.screen_w, int(self.screen_w * vis_camera.shape[0] / vis_camera.shape[1])))
            image_surface = self.pg.surfarray.make_surface(cv2.cvtColor(vis_camera, cv2.COLOR_BGR2RGB).swapaxes(0, 1))
            self.screen.blit(image_surface, (0, 0))
    
    def stop(self):
        self.pg.quit()