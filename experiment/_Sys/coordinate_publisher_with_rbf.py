#!/usr/bin/env python

import os
os.environ['PYGAME_HIDE_SUPPORT_PROMPT'] = "hide"

import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))

fsm_lab_simulation_path = os.environ.get("MMRHP_FSM_LAB_SIMULATION_PATH")
op_bridge_root = os.environ.get("OP_BRIDGE_ROOT")
if not fsm_lab_simulation_path and op_bridge_root:
    candidates = [
        op_bridge_root,
        os.path.join(op_bridge_root, "op_bridge", "fsm_lab_simulation"),
    ]
    for candidate in candidates:
        if os.path.exists(candidate):
            fsm_lab_simulation_path = candidate
            break

if fsm_lab_simulation_path:
    sys.path.append(fsm_lab_simulation_path)

import rclpy
import math
from transforms3d.euler import euler2mat, quat2euler, euler2quat
# 导入新的RBF变换器
from advanced_vr2sx_transformer import AdvancedVR2SandBoxTransformer
from geometry_msgs.msg import PoseWithCovarianceStamped, PoseWithCovariance, Pose, Point, Quaternion
from std_msgs.msg import Header
from rclpy.node import Node 
import numpy as np
from rclpy.time import Time
import carla
import datetime
import logging
import setproctitle
import time

setproctitle.setproctitle('python_update_coordinate_rbf')

VEHICLE_NAME = "follow_adtruck"

# RBF标定结果目录 - 需要根据实际路径修改
CALIBRATION_RESULTS_DIR = os.environ.get("MMRHP_CALIBRATION_RESULTS_DIR")
if not CALIBRATION_RESULTS_DIR:
    for entry in sorted(os.listdir(SCRIPT_DIR)):
        if entry.startswith("RANSAC_SVD_Deformation_results"):
            candidate = os.path.join(SCRIPT_DIR, entry)
            if os.path.isdir(candidate):
                CALIBRATION_RESULTS_DIR = candidate
                break

if not CALIBRATION_RESULTS_DIR:
    CALIBRATION_RESULTS_DIR = os.path.join(SCRIPT_DIR, "RANSAC_SVD_Deformation_results_1208")

# Create log directory in the current working directory
LOG_DIR = os.path.join(os.getcwd(), "coordinate_logs_rbf")
os.makedirs(LOG_DIR, exist_ok=True)

class RBFTransformedSandBoxCoorPublisherNode(Node):
    def __init__(self, update_rate=0.02):
        super().__init__("rbf_transformed_SandBox_coordinate_publisher_node")
        
        # 创建两个发布者
        # 1. 初始化话题发布者
        self.init_publisher = self.create_publisher(
            PoseWithCovarianceStamped, f"/real_world/{VEHICLE_NAME}/transformed_with_covariance_initial", 1
        )
        
        # 2. 常规话题发布者
        self.publisher = self.create_publisher(
            PoseWithCovarianceStamped, f"/real_world/{VEHICLE_NAME}/transformed_with_covariance", 1
        )

        # 初始化发布标志和初始位姿存储
        self.init_published = False
        self.first_pose_msg = None
        self.first_pose_received = False

        # Set up logging
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        log_file = os.path.join(LOG_DIR, f"coordinate_transform_rbf_{timestamp}.log")
        
        self.logger = logging.getLogger("coordinate_transform_rbf")
        self.logger.setLevel(logging.INFO)
        
        # Create file handler
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(logging.INFO)
        
        # Create formatter and add to handler
        formatter = logging.Formatter('%(asctime)s - %(message)s')
        file_handler.setFormatter(formatter)
        
        # Add handler to logger
        self.logger.addHandler(file_handler)
        
        # Log header
        self.logger.info("Timestamp, Before_X, Before_Y, Before_Z, Before_Yaw_Deg, After_X, After_Y, After_Z, After_Yaw_Deg")
        
        # Log the path where logs are saved
        self.get_logger().info(f"RBF Coordinate logs will be saved to: {log_file}")

        # 初始化RBF变换器
        try:
            self.sandbox_transformer = AdvancedVR2SandBoxTransformer(
                tracker_name="tracker_1",
                calibration_dir=CALIBRATION_RESULTS_DIR,
                max_control_points=50,  # 优化性能
                rbf_kernel='cubic'   # 更快的核函数
            )
            # 配置选项2: 高速度 (推荐用于实时性要求高的场景)
            # self.sandbox_transformer = AdvancedVR2SandBoxTransformer(
            #     tracker_name="tracker_1",
            #     calibration_dir=CALIBRATION_RESULTS_DIR,
            #     max_control_points=30,
            #     rbf_kernel='linear'  # 最快
            # )
            
            # 配置选项3: 平衡模式 (推荐用于一般场景)
            # self.sandbox_transformer = AdvancedVR2SandBoxTransformer(
            #     tracker_name="tracker_1",
            #     calibration_dir=CALIBRATION_RESULTS_DIR,
            #     max_control_points=40,
            #     rbf_kernel='cubic'
            # )
            self.get_logger().info("RBF变换器初始化成功")
        except Exception as e:
            self.get_logger().error(f"RBF变换器初始化失败: {e}")
            raise
        
        self.previous_position = None
        self.previous_yaw = None
        self.current_position = None
        self.current_yaw = None
        self.log_flag = False
        self.invalid_pose_count = 0
        self.stale_publish_count = 0
        self.reuse_last_pose_on_invalid = os.environ.get(
            "MMRHP_REUSE_LAST_POSE_ON_INVALID", "false"
        ).strip().lower() in ("1", "true", "yes", "on")
        if self.reuse_last_pose_on_invalid:
            self.get_logger().warning(
                "MMRHP_REUSE_LAST_POSE_ON_INVALID=true: SteamVR无效帧会复用上一帧位姿"
            )
        
        # 记录上一次发布位姿的时间
        self.last_published_time = self.get_clock().now()
        # SandBox 2 Carla 仿射变换矩阵
        self.similarity_matrix = np.array([
            [ 3.27650037e+01, -9.68207899e-01,  0.00000000e+00, -5.41650474e+01],
            [ 9.68207899e-01,  3.27650037e+01,  0.00000000e+00,  7.28873065e+01],
            [ 0.00000000e+00,  0.00000000e+00,  3.27793059e+01, -5.08468894e-02],
            [ 0.00000000e+00,  0.00000000e+00,  0.00000000e+00,  1.00000000e+00]
        ])
        
        # 创建定时器
        self.timer = self.create_timer(update_rate, self.update_position_yaw)
        
        # 创建1Hz定时器用于发布初始位姿
        self.init_timer = self.create_timer(1.0, self.publish_initial_pose)

    def update_position_yaw(self):
        """更新位置和偏航角"""
        new_position, new_yaw = self.sandbox_transformer.get_transformed_coor()
        
        if new_position is None or new_yaw is None:
            self.invalid_pose_count += 1
            if not self.reuse_last_pose_on_invalid:
                if self.invalid_pose_count == 1 or self.invalid_pose_count % 250 == 0:
                    self.get_logger().warning(
                        f"RBF变换器返回None值，按原始R2V行为跳过本帧发布 (invalid={self.invalid_pose_count})"
                    )
                return

            if self.previous_position is None or self.previous_yaw is None:
                if self.invalid_pose_count == 1 or self.invalid_pose_count % 250 == 0:
                    self.get_logger().warning(
                        f"RBF变换器暂无有效位姿，等待SteamVR tracker数据 (invalid={self.invalid_pose_count})"
                    )
                return

            self.current_position = self.previous_position
            self.current_yaw = self.previous_yaw
            self.log_flag = False
            self.stale_publish_count += 1
            if self.stale_publish_count == 1 or self.stale_publish_count % 250 == 0:
                self.get_logger().warning(
                    f"SteamVR tracker本帧无效，复用上一帧有效位姿继续发布 (stale={self.stale_publish_count})"
                )
            self.publish_transformed_coor()
            return

        if self.invalid_pose_count:
            self.get_logger().info(
                f"SteamVR tracker恢复有效位姿，此前无效帧数: {self.invalid_pose_count}"
            )
        self.invalid_pose_count = 0
        self.stale_publish_count = 0
        self.current_position = new_position
        self.current_yaw = new_yaw
            
        # 如果是第一次收到有效位姿，保存为初始位姿
        if not self.first_pose_received:
            transformed_position, transformed_yaw = self.transform_coordinates_from_sandbox2carla(
                self.current_position, self.current_yaw
            )
            self.first_pose_msg = self.create_pose_message(transformed_position, transformed_yaw)
            self.first_pose_received = True
            self.get_logger().info(
                f"第一帧位姿已保存: x: {transformed_position[0]:.4f}, y: {transformed_position[1]:.4f}, z: {transformed_position[2]:.4f}, yaw: {math.degrees(transformed_yaw):.4f}°"
            )
            
        if self.check_threshold(self.current_position, self.current_yaw):
            self.get_logger().info(
                f"\n RBF变换后新位置: x: {self.current_position[0]:.4f}, y: {self.current_position[1]:.4f}, z: {self.current_position[2]:.4f}, yaw: {math.degrees(self.current_yaw):.4f}°"
            )  
        self.publish_transformed_coor()

    def publish_initial_pose(self):
        """1Hz频率发布初始位姿"""
        if self.first_pose_msg is not None:
            # 更新时间戳
            self.first_pose_msg.header.stamp = self.get_clock().now().to_msg()
            self.init_publisher.publish(self.first_pose_msg)
            
            if not self.init_published:
                self.get_logger().info("开始以1Hz频率发布初始位姿到初始化话题")
                self.init_published = True

    def check_threshold(self, position, yaw, threshold=0.005):
        """检查位置和角度变化阈值"""
        if self.previous_position is None or self.previous_yaw is None:
            self.previous_position = position
            self.previous_yaw = yaw
            self.log_flag = True
            return True
            
        position_changed = (
            abs(position[0] - self.previous_position[0]) > threshold or
            abs(position[1] - self.previous_position[1]) > threshold or
            abs(position[2] - self.previous_position[2]) > threshold
        )
        yaw_changed = abs(yaw - self.previous_yaw) > np.radians(0.486)  # 约0.486度

        if position_changed or yaw_changed:
            self.previous_position = position
            self.previous_yaw = yaw
            self.log_flag = True
            return True
        else:
            self.current_position = self.previous_position
            self.current_yaw = self.previous_yaw
            self.log_flag = False
            return False
            
    def calculate_B_position(self, A_position, A_yaw):
        """计算B相对于A的位置偏移"""
        offset_A_to_B = np.array([-0.025, 0, 0])

        rotation_matrix = np.array([
            [np.cos(A_yaw), -np.sin(A_yaw), 0],
            [np.sin(A_yaw),  np.cos(A_yaw), 0],
            [0, 0, 1]
        ])

        offset_in_C = np.dot(rotation_matrix, offset_A_to_B)
        B_position = A_position - offset_in_C
        return B_position
        
    def transform_coordinates_from_sandbox2carla(self, transformed_position__, transformed_yaw__):
        """从沙箱坐标系转换到Carla坐标系"""
        B_position_offseted = self.calculate_B_position(
            np.array([transformed_position__[0], transformed_position__[2], 0.0016]), 
            transformed_yaw__
        )

        original_point = np.array([B_position_offseted[0], B_position_offseted[1], B_position_offseted[2]])
        homogeneous_point = np.append(original_point, 1)
        transformed_homogeneous_point = self.similarity_matrix @ homogeneous_point
        transformed_point = transformed_homogeneous_point[:3] / transformed_homogeneous_point[3]

        _transformed_yaw = math.radians(-(math.degrees(transformed_yaw__) - 90))
        transformed_point[1] = -transformed_point[1]
        
        return transformed_point, _transformed_yaw    

    def RPY2quaternion(self, roll, pitch, yaw):
        """欧拉角转四元数"""
        cy = math.cos(yaw * 0.5)
        sy = math.sin(yaw * 0.5)
        cp = math.cos(pitch * 0.5)
        sp = math.sin(pitch * 0.5)
        cr = math.cos(roll * 0.5)
        sr = math.sin(roll * 0.5)

        w = cr * cp * cy + sr * sp * sy
        x = sr * cp * cy - cr * sp * sy
        y = cr * sp * cy + sr * cp * sy
        z = cr * cp * sy - sr * sp * cy

        return x, y, z, w    
    
    def create_pose_message(self, transformed_position, transformed_yaw):
        """创建位姿消息"""
        # 设置消息
        header = Header()
        header.stamp = self.get_clock().now().to_msg()
        header.frame_id = "real_world"

        pose = Pose()
        pose.position = Point(x=transformed_position[0], y=transformed_position[1], z=transformed_position[2])
        pose.orientation = Quaternion(
            x=self.RPY2quaternion(0, 0, transformed_yaw)[0],
            y=self.RPY2quaternion(0, 0, transformed_yaw)[1],
            z=self.RPY2quaternion(0, 0, transformed_yaw)[2],
            w=self.RPY2quaternion(0, 0, transformed_yaw)[3]
        )

        # 创建协方差矩阵
        covariance = [0.0] * 36
        covariance[0] = 0.01  # variance in x
        covariance[7] = 0.01  # variance in y
        covariance[14] = 0.01 # variance in z
        covariance[21] = 0.01 # variance in roll
        covariance[28] = 0.01 # variance in pitch
        covariance[35] = 0.01 # variance in yaw

        pose_with_cov = PoseWithCovariance(pose=pose, covariance=covariance)
        msg = PoseWithCovarianceStamped(header=header, pose=pose_with_cov)
        
        return msg
    
    def publish_transformed_coor(self):
        """发布变换后的坐标"""
        if self.current_position is not None and self.current_yaw is not None:
            transformed_position, transformed_yaw = self.transform_coordinates_from_sandbox2carla(
                self.current_position, self.current_yaw
            )
            
            # 创建消息
            msg = self.create_pose_message(transformed_position, transformed_yaw)
            
            # 发布常规话题
            self.publisher.publish(msg)
            
            if self.log_flag:
                # 控制台日志
                self.get_logger().info(
                    f"\n RBF变换发布成功! x: {transformed_position[0]:.4f}, y: {transformed_position[1]:.4f}, z: {transformed_position[2]:.4f}, yaw: {math.degrees(transformed_yaw):.4f}°"
                )
                
                # 文件日志
                self.logger.info(
                    f"{datetime.datetime.now().isoformat()}, "
                    f"{self.current_position[0]}, {self.current_position[1]}, {self.current_position[2]}, {math.degrees(self.current_yaw)}, "
                    f"{transformed_position[0]}, {transformed_position[1]}, {transformed_position[2]}, {math.degrees(transformed_yaw)}"
                )

            self.last_published_time = self.get_clock().now()
        else:
            self.get_logger().error("!!! ERROR !!! RBF变换器当前位置未更新 !!! ")


if __name__ == "__main__":
    # 检查标定目录是否存在
    if not os.path.exists(CALIBRATION_RESULTS_DIR):
        print(f"错误: 标定结果目录不存在: {CALIBRATION_RESULTS_DIR}")
        print("请修改 CALIBRATION_RESULTS_DIR 变量为正确的路径")
        sys.exit(1)
    
    rclpy.init(args=None)

    try:
        # 创建节点
        rbf_transformed_sandbox_coor_publisher_node = RBFTransformedSandBoxCoorPublisherNode()
        
        print("RBF坐标变换节点已启动，开始发布变换后的坐标...")
        print("初始位姿将以1Hz频率持续发布到初始化话题")
        
        # 运行节点
        rclpy.spin(rbf_transformed_sandbox_coor_publisher_node)
        
    except Exception as e:
        print(f"节点运行失败: {e}")
    finally:
        rclpy.shutdown()
