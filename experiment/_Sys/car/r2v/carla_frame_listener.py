#!/usr/bin/env python3
# carla_frame_listener.py

import time
import traceback
import threading
from typing import Optional

import rclpy
from rclpy.node import Node
from builtin_interfaces.msg import Time as RosTime
from std_msgs.msg import Header
from sensor_msgs.msg import TimeReference

import carla


def to_ros_time_from_ns(ns: int) -> RosTime:
    """将纳秒时间戳转换为ROS时间格式"""
    t = RosTime()
    t.sec = int(ns // 1_000_000_000)
    t.nanosec = int(ns % 1_000_000_000)
    return t


class CarlaFrameListener(Node):
    """
    被动监听 CARLA 帧事件（on_tick），发布 τ_frame_start（单调时钟）与 frame_id。
    主题：/fsm_sandbox/timing/carla_frame_start
    """

    def __init__(self, host: str = 'localhost', port: int = 2000, timeout: float = 10.0):
        super().__init__('CarlaFrameListener_Node')
        
        # 配置参数
        self.host = host
        self.port = port
        self.timeout = timeout
        self.reconnect_interval = 5.0  # 重连间隔（秒）
        
        # ROS发布器
        self.pub = self.create_publisher(
            TimeReference, 
            '/fsm_sandbox/timing/carla_frame_start', 
            50
        )
        
        # CARLA相关
        self.client: Optional[carla.Client] = None
        self.world: Optional[carla.World] = None
        self.tick_callback_id: Optional[int] = None
        
        # 线程安全和状态管理
        self._lock = threading.Lock()
        self._running = True
        self._connected = False
        
        # 统计信息
        self.frame_count = 0
        self.last_frame_id = -1
        
        # 启动连接
        self._connect_to_carla()
        
        # 创建定时器检查连接状态
        self.connection_timer = self.create_timer(
            self.reconnect_interval, 
            self._check_connection
        )
        
        self.get_logger().info(f"CarlaFrameListener initialized (connecting to {host}:{port})")

    def _connect_to_carla(self) -> bool:
        """连接到CARLA服务器"""
        try:
            self.get_logger().info(f"Attempting to connect to CARLA at {self.host}:{self.port}")
            
            # 创建客户端
            self.client = carla.Client(self.host, self.port)
            self.client.set_timeout(self.timeout)
            
            # 获取世界
            self.world = self.client.get_world()
            
            # 测试连接
            _ = self.world.get_snapshot()
            
            # 注册帧事件回调
            self._register_tick_callback()
            
            with self._lock:
                self._connected = True
            
            self.get_logger().info("Successfully connected to CARLA and registered tick callback")
            return True
            
        except Exception as e:
            self.get_logger().error(f"Failed to connect to CARLA: {e}")
            self._cleanup_carla_resources()
            return False

    def _register_tick_callback(self):
        """注册帧事件回调"""
        if self.world is None:
            return
            
        def on_tick_callback(snapshot: carla.WorldSnapshot):
            self._on_tick(snapshot)
        
        self.tick_callback_id = self.world.on_tick(on_tick_callback)

    def _on_tick(self, snapshot: carla.WorldSnapshot):
        """处理CARLA帧事件"""
        if not self._running:
            return
            
        try:
            # 立即采样时间戳
            tau_fs_ns = time.monotonic_ns()
            frame_id = snapshot.frame
            
            # 检查帧序列
            if self.last_frame_id >= 0 and frame_id != self.last_frame_id + 1:
                self.get_logger().warning(
                    f"Frame sequence gap detected: {self.last_frame_id} -> {frame_id}"
                )
            
            self.last_frame_id = frame_id
            self.frame_count += 1
            
            # 构建并发布消息
            msg = TimeReference()
            msg.header = Header()
            msg.header.stamp = self.get_clock().now().to_msg()  # ROS时间戳
            msg.header.frame_id = f"carla_frame:{frame_id}"
            msg.time_ref = to_ros_time_from_ns(tau_fs_ns)
            msg.source = "carla_frame_start;clock=MONOTONIC;v=1"
            
            self.pub.publish(msg)
            
            # 定期输出统计信息
            if self.frame_count % 1000 == 0:
                self.get_logger().info(f"Published {self.frame_count} frames, current frame: {frame_id}")
                
        except Exception as e:
            self.get_logger().error(f"Error in on_tick callback: {e}")
            # 标记连接可能有问题
            with self._lock:
                self._connected = False

    def _check_connection(self):
        """定期检查连接状态，必要时重连"""
        if not self._running:
            return
            
        with self._lock:
            if self._connected:
                # 测试连接是否仍然有效
                try:
                    if self.world is not None:
                        _ = self.world.get_snapshot()
                    return  # 连接正常
                except Exception as e:
                    self.get_logger().warning(f"Connection test failed: {e}")
                    self._connected = False
            
            # 需要重连
            if not self._connected:
                self.get_logger().info("Attempting to reconnect to CARLA...")
                self._cleanup_carla_resources()
                if self._connect_to_carla():
                    self.get_logger().info("Reconnection successful")
                else:
                    self.get_logger().warning("Reconnection failed, will retry...")

    def _cleanup_carla_resources(self):
        """清理CARLA相关资源"""
        try:
            # 移除tick回调
            if self.world is not None and self.tick_callback_id is not None:
                self.world.remove_on_tick(self.tick_callback_id)
                self.tick_callback_id = None
        except Exception as e:
            self.get_logger().debug(f"Error removing tick callback: {e}")
        
        # 清空引用
        self.world = None
        self.client = None

    def get_stats(self) -> dict:
        """获取统计信息"""
        return {
            'frame_count': self.frame_count,
            'last_frame_id': self.last_frame_id,
            'connected': self._connected,
            'running': self._running
        }

    def stop(self):
        """停止监听器"""
        self.get_logger().info("Stopping CarlaFrameListener...")
        
        with self._lock:
            self._running = False
        
        # 停止定时器
        if hasattr(self, 'connection_timer'):
            self.connection_timer.cancel()
        
        # 清理CARLA资源
        self._cleanup_carla_resources()
        
        # 清理ROS资源
        try:
            self.destroy_node()
        except Exception as e:
            self.get_logger().debug(f"Error destroying node: {e}")


def main():
    rclpy.init(args=None)
    node = None
    
    try:
        # 可以通过环境变量或参数配置连接信息
        import os
        host = os.getenv('CARLA_HOST', 'localhost')
        port = int(os.getenv('CARLA_PORT', '2000'))
        
        node = CarlaFrameListener(host=host, port=port)
        
        # 使用MultiThreadedExecutor以支持定时器
        from rclpy.executors import MultiThreadedExecutor
        executor = MultiThreadedExecutor()
        executor.add_node(node)
        
        try:
            executor.spin()
        finally:
            executor.shutdown()
            
    except KeyboardInterrupt:
        if node is not None:
            node.get_logger().info("KeyboardInterrupt received")
    except Exception as e:
        print(f"Unexpected error: {e}")
        traceback.print_exc()
    finally:
        if node is not None:
            node.stop()
        
        try:
            rclpy.shutdown()
        except Exception as e:
            print(f"Error during ROS shutdown: {e}")


if __name__ == "__main__":
    main()