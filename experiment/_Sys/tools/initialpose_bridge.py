#!/usr/bin/env python3
"""Initialize Autoware from MMRHP's first transformed map pose.

The upstream ``*_initial`` topic already contains ROS/Autoware map-handed
coordinates. This node therefore does not flip x/y or yaw. It relabels the
cached first pose as ``map`` and submits it to Autoware's official
``/localization/initialize`` service. With method ``auto`` the supplied pose
is used as the NDT initial guess; pose_initializer then publishes
``/initialpose3d`` and activates NDT/EKF in the normal Autoware lifecycle.
"""

import math

import rclpy
from autoware_localization_msgs.srv import InitializeLocalization
from geometry_msgs.msg import PoseWithCovarianceStamped
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import PointCloud2


class InitialPoseBridge(Node):
    def __init__(self):
        super().__init__("mmrhp_initialpose_bridge")

        self.declare_parameter(
            "input_topic",
            "/real_world/follow_adtruck/transformed_with_covariance_initial",
        )
        self.declare_parameter(
            "ready_pointcloud_topic",
            "/sensing/lidar/top/outlier_filtered/pointcloud",
        )
        self.declare_parameter("initialize_service", "/localization/initialize")
        self.declare_parameter("target_frame", "map")
        self.declare_parameter("method", "auto")
        self.declare_parameter("minimum_covariance", 0.01)
        self.declare_parameter("retry_interval", 1.0)

        input_topic = self.get_parameter("input_topic").value
        ready_pointcloud_topic = self.get_parameter("ready_pointcloud_topic").value
        initialize_service = self.get_parameter("initialize_service").value
        self.target_frame = self.get_parameter("target_frame").value
        method = str(self.get_parameter("method").value).strip().lower()
        self.minimum_covariance = max(
            0.0, float(self.get_parameter("minimum_covariance").value)
        )
        retry_interval = max(
            0.1, float(self.get_parameter("retry_interval").value)
        )

        if method not in ("auto", "direct"):
            raise ValueError("method must be 'auto' or 'direct'")
        self.method_name = method
        self.method = (
            InitializeLocalization.Request.AUTO
            if method == "auto"
            else InitializeLocalization.Request.DIRECT
        )

        self.latest_pose = None
        self.pointcloud_ready = False
        self.initialized = False
        self.request_future = None
        self.attempt_count = 0
        self.wait_log_count = 0

        self.initialize_client = self.create_client(
            InitializeLocalization, initialize_service
        )
        self.pose_subscription = self.create_subscription(
            PoseWithCovarianceStamped, input_topic, self.on_pose, 10
        )
        self.pointcloud_subscription = self.create_subscription(
            PointCloud2,
            ready_pointcloud_topic,
            self.on_pointcloud,
            qos_profile_sensor_data,
        )
        self.retry_timer = self.create_timer(retry_interval, self.try_initialize)

        self.get_logger().info(
            f"Initializer ready: first pose from {input_topic} -> {initialize_service} "
            f"(frame={self.target_frame}, api=autoware_localization_msgs, "
            f"method={self.method_name}, "
            f"wait_for={ready_pointcloud_topic}, coordinate_transform=none)"
        )

    def on_pose(self, msg: PoseWithCovarianceStamped):
        if self.latest_pose is not None:
            return

        self.latest_pose = msg
        p = msg.pose.pose.position
        yaw_deg = self.get_yaw_deg(msg)
        self.get_logger().info(
            "Cached first upstream pose "
            f"({p.x:.3f}, {p.y:.3f}, {p.z:.3f}, yaw={yaw_deg:.3f} deg); "
            "x/y/z/quaternion will remain unchanged"
        )
        self.try_initialize()

    def on_pointcloud(self, _msg: PointCloud2):
        if not self.pointcloud_ready:
            self.pointcloud_ready = True
            self.get_logger().info("Localization pointcloud is ready")
        self.try_initialize()

    @staticmethod
    def get_yaw_deg(msg: PoseWithCovarianceStamped):
        q = msg.pose.pose.orientation
        return math.degrees(
            math.atan2(
                2.0 * (q.w * q.z + q.x * q.y),
                1.0 - 2.0 * (q.y * q.y + q.z * q.z),
            )
        )

    def build_initial_pose(self):
        out = PoseWithCovarianceStamped()
        out.header.stamp = self.latest_pose.header.stamp
        out.header.frame_id = self.target_frame
        out.pose = self.latest_pose.pose

        for index in (0, 7, 14, 21, 28, 35):
            if out.pose.covariance[index] <= 0.0:
                out.pose.covariance[index] = self.minimum_covariance
        return out

    def try_initialize(self):
        if self.initialized or self.request_future is not None:
            return
        if self.latest_pose is None or not self.pointcloud_ready:
            return
        if not self.initialize_client.service_is_ready():
            self.wait_log_count += 1
            if self.wait_log_count == 1 or self.wait_log_count % 10 == 0:
                self.get_logger().info("Waiting for /localization/initialize service")
            return

        pose = self.build_initial_pose()
        request = InitializeLocalization.Request()
        request.pose_with_covariance = [pose]
        request.method = self.method

        self.attempt_count += 1
        self.get_logger().info(
            f"Calling /localization/initialize attempt #{self.attempt_count} "
            f"with method={self.method_name}, yaw={self.get_yaw_deg(pose):.3f} deg"
        )
        self.request_future = self.initialize_client.call_async(request)
        self.request_future.add_done_callback(self.on_initialize_response)

    def on_initialize_response(self, future):
        self.request_future = None
        try:
            response = future.result()
        except Exception as exc:  # rclpy service exceptions are runtime-specific
            self.get_logger().warning(
                f"Initialization service call failed ({exc}); will retry"
            )
            return

        status = response.status
        if status.success:
            self.initialized = True
            self.retry_timer.cancel()
            self.get_logger().info(
                "Autoware initialization succeeded; pose_initializer now owns "
                "/initialpose3d and EKF/NDT activation"
            )
            return

        self.get_logger().warning(
            "Autoware initialization rejected "
            f"(code={status.code}, message={status.message!r}); will retry"
        )


def main():
    rclpy.init()
    node = InitialPoseBridge()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
