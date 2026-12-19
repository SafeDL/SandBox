#!/usr/bin/env python3
# carla_frame_listener.py

import time
import traceback

import rclpy
from rclpy.node import Node
from builtin_interfaces.msg import Time as RosTime
from std_msgs.msg import Header
from sensor_msgs.msg import TimeReference

import carla


def to_ros_time_from_ns(ns: int) -> RosTime:
    t = RosTime()
    t.sec = int(ns // 1_000_000_000)
    t.nanosec = int(ns % 1_000_000_000)
    return t


class CarlaFrameListener(Node):
    """
    被动监听 CARLA 帧事件（on_tick），发布 τ_frame_start（单调时钟）与 frame_id。
    主题：/fsm_sandbox/timing/carla_frame_start
    """

    def __init__(self):
        super().__init__('CarlaFrameListener_Node')
        self.pub = self.create_publisher(TimeReference, '/fsm_sandbox/timing/carla_frame_start', 50)

        host = 'localhost'
        port = 2000
        self.client = carla.Client(host, port)
        self.client.set_timeout(10.0)
        self.world = self.client.get_world()

        # 注册 on_tick
        def on_tick(snapshot: carla.WorldSnapshot):
            # 注意：on_tick 回调即“新帧可见”的时刻，这里用本机单调时钟采样
            tau_fs_ns = time.monotonic_ns()
            frame_id = snapshot.frame

            msg = TimeReference()
            msg.header = Header()
            msg.header.frame_id = f"carla_frame:{frame_id}"
            # header.stamp 可选：用CARLA的模拟时间/平台时间做诊断，这里不依赖
            msg.time_ref = to_ros_time_from_ns(tau_fs_ns)
            msg.source = "carla_frame_start;clock=MONOTONIC;v=1"
            self.pub.publish(msg)

        self.world.on_tick(on_tick)
        self.get_logger().info("CarlaFrameListener started (on_tick).")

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
    node = None
    try:
        node = CarlaFrameListener()
        node.run()
    except KeyboardInterrupt:
        if node is not None:
            node.get_logger().info("KeyboardInterrupt: stopping")
    except Exception:
        traceback.print_exc()
    finally:
        if node is not None:
            node.stop()


if __name__ == "__main__":
    main()