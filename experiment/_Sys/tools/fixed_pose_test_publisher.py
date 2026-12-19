#!/usr/bin/env python3

import argparse
import math
import sys

import rclpy
from geometry_msgs.msg import PoseWithCovarianceStamped
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.utilities import remove_ros_args


DEFAULT_TOPIC = "/real_world/follow_adtruck/transformed_with_covariance"
DEFAULT_INITIAL_TOPIC = (
    "/real_world/follow_adtruck/transformed_with_covariance_initial"
)


class FixedPosePublisher(Node):
    def __init__(self, args):
        super().__init__("fixed_pose_test_publisher")
        self.args = args
        self.yaw_rad = math.radians(args.yaw)
        self.publish_count = 0

        self.publisher = self.create_publisher(
            PoseWithCovarianceStamped, args.topic, 1
        )
        self.initial_publisher = self.create_publisher(
            PoseWithCovarianceStamped, args.initial_topic, 1
        )

        self.publish_timer = self.create_timer(1.0 / args.rate, self.publish_pose)
        self.initial_timer = self.create_timer(1.0, self.publish_initial_pose)

        self.get_logger().info(
            "Publishing fixed pose: "
            f"x={args.x:.4f}, y={args.y:.4f}, z={args.z:.4f}, "
            f"yaw={args.yaw:.4f} deg"
        )
        self.get_logger().info(f"Pose topic: {args.topic}")
        self.get_logger().info(f"Initial pose topic: {args.initial_topic}")

    def create_pose_message(self):
        msg = PoseWithCovarianceStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = self.args.frame_id

        msg.pose.pose.position.x = self.args.x
        msg.pose.pose.position.y = self.args.y
        msg.pose.pose.position.z = self.args.z

        msg.pose.pose.orientation.x = 0.0
        msg.pose.pose.orientation.y = 0.0
        msg.pose.pose.orientation.z = math.sin(self.yaw_rad / 2.0)
        msg.pose.pose.orientation.w = math.cos(self.yaw_rad / 2.0)

        covariance = [0.0] * 36
        for index in (0, 7, 14, 21, 28, 35):
            covariance[index] = 0.01
        msg.pose.covariance = covariance
        return msg

    def publish_pose(self):
        self.publisher.publish(self.create_pose_message())
        self.publish_count += 1
        log_interval = max(1, int(self.args.rate * 5))
        if self.publish_count == 1 or self.publish_count % log_interval == 0:
            self.get_logger().info(
                f"Published {self.publish_count} messages to {self.args.topic}"
            )

    def publish_initial_pose(self):
        self.initial_publisher.publish(self.create_pose_message())


def parse_args():
    parser = argparse.ArgumentParser(
        description="Publish a fixed PoseWithCovarianceStamped for MMRHP testing."
    )
    parser.add_argument("--x", type=float, default=-7.0250)
    parser.add_argument("--y", type=float, default=50.8108)
    parser.add_argument("--z", type=float, default=0.0016)
    parser.add_argument("--yaw", type=float, default=181.5471, help="Yaw in degrees.")
    parser.add_argument("--rate", type=float, default=20.0, help="Publish rate in Hz.")
    parser.add_argument("--frame-id", default="real_world")
    parser.add_argument("--topic", default=DEFAULT_TOPIC)
    parser.add_argument("--initial-topic", default=DEFAULT_INITIAL_TOPIC)
    args = parser.parse_args(remove_ros_args(args=sys.argv)[1:])
    if args.rate <= 0:
        parser.error("--rate must be greater than zero")
    return args


def main():
    args = parse_args()
    rclpy.init(args=sys.argv)
    node = FixedPosePublisher(args)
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
