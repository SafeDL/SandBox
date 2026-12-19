# sync_bridge_controller.py
"""
独立的同步桥控制器
负责：帧序列管理、QoS配置、时间戳埋点、命令配对
"""
import os
import time
import threading
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from dataclasses import dataclass, field
from typing import Dict, Optional, Callable, Any
import rclpy
from rclpy.node import Node

@dataclass
class FrameMetadata:
    """帧元数据"""
    seq: int
    sim_time: float
    wall_time_start: float
    wall_time_bridge_tx: Optional[float] = None
    sensors_published: Dict[str, float] = field(default_factory=dict)
    command_received: Optional[float] = None
    command_applied: Optional[float] = None

@dataclass
class SensorPublishRequest:
    """传感器发布请求"""
    sensor_id: str
    sensor_type: str
    data: Any
    seq: int
    source_wall_time: float
    metadata: Dict = field(default_factory=dict)

class SyncBridgeController(Node):
    """
    严格同步桥控制器
    实现改造清单第6、7、10、11项
    """
    def __init__(self, node_name="sync_bridge_controller"):
        super().__init__(node_name)
        
        # 配置参数
        self.strict_sync = int(os.environ.get("STRICT_SYNC", "0"))
        self.sync_deadline_factor = float(os.environ.get("SYNC_DEADLINE_FACTOR", "1.5"))
        self.frame_rate = float(os.environ["AGENT_FRAME_RATE"])
        
        # 帧管理
        self.current_frame_seq = 0
        self.frame_in_flight = False
        self.last_published_seq = -1
        self.frame_metadata: Dict[int, FrameMetadata] = {}
        self.max_frame_history = 100
        
        # 命令配对
        self.pending_commands = {}  # stamp -> (command, wall_time)
        self.command_timeout = (1.0 / self.frame_rate) * self.sync_deadline_factor
        self.last_command_stamp = 0.0
        
        # QoS配置（改造清单第11项）
        if self.strict_sync:
            max_rt_delay = 0.2  # 最大往返延迟估计200ms
            depth = max(3, int(2 * self.frame_rate * max_rt_delay))
            self.sensor_qos = QoSProfile(
                reliability=ReliabilityPolicy.RELIABLE,
                history=HistoryPolicy.KEEP_LAST,
                depth=depth
            )
        else:
            self.sensor_qos = QoSProfile(depth=10)
        
        # 回调函数注册
        self.sensor_publishers: Dict[str, Callable] = {}
        self.command_handler: Optional[Callable] = None
        
        # 统计信息
        self.stats = {
            "frames_published": 0,
            "frames_skipped": 0,
            "commands_matched": 0,
            "commands_timeout": 0,
            "avg_latency_ms": 0.0,
            "sensor_publish_count": 0
        }
        
        # 线程锁
        self.frame_lock = threading.Lock()
        
        self.get_logger().info(f"SyncBridgeController initialized: strict_sync={self.strict_sync}, frame_rate={self.frame_rate}Hz")
    
    def register_sensor_publisher(self, sensor_id: str, publisher_func: Callable):
        """注册传感器发布函数"""
        self.sensor_publishers[sensor_id] = publisher_func
        self.get_logger().info(f"Registered sensor publisher: {sensor_id}")
    
    def register_command_handler(self, handler_func: Callable):
        """注册命令处理函数"""
        self.command_handler = handler_func
        self.get_logger().info("Registered command handler")
    
    def start_frame(self, seq: int, sim_time: float) -> bool:
        """
        启动新帧（改造清单第6项：单帧在途门控）
        返回：是否可以发布此帧
        """
        with self.frame_lock:
            wall_time_start = time.time()
            
            if not self.strict_sync:
                return True
            
            # 单帧在途门控
            if self.frame_in_flight:
                self.stats["frames_skipped"] += 1
                if seq % 30 == 0:  # 每秒打印一次警告
                    self.get_logger().warn(f"Frame {seq} skipped: frame {self.current_frame_seq} still in flight")
                return False
            
            if seq <= self.last_published_seq:
                self.get_logger().warn(f"Frame {seq} skipped: out of order (last published: {self.last_published_seq})")
                return False
            
            # 创建帧元数据（改造清单第10项：时间戳埋点）
            self.frame_metadata[seq] = FrameMetadata(seq, sim_time, wall_time_start)
            self.current_frame_seq = seq
            self.frame_in_flight = True
            
            # 清理旧帧数据
            self._cleanup_old_frames()
            
            return True
    
    def publish_sensor_data(self, request: SensorPublishRequest) -> bool:
        """
        发布传感器数据（改造清单第6项：门控检查）
        """
        if not self.strict_sync:
            # 非严格模式直接发布
            return self._execute_sensor_publish(request)
        
        with self.frame_lock:
            # 检查帧状态
            if request.seq not in self.frame_metadata:
                self.get_logger().warn(f"Sensor {request.sensor_id}: frame {request.seq} not found")
                return False
            
            if not self.frame_in_flight or request.seq != self.current_frame_seq:
                self.get_logger().warn(f"Sensor {request.sensor_id}: frame {request.seq} not current ({self.current_frame_seq}) or not in flight")
                return False
            
            # 执行发布
            return self._execute_sensor_publish(request)
    
    def _execute_sensor_publish(self, request: SensorPublishRequest) -> bool:
        """执行实际的传感器发布"""
        # 记录发布时间（改造清单第10项）
        wall_time_tx = time.time()
        
        if request.seq in self.frame_metadata:
            self.frame_metadata[request.seq].sensors_published[request.sensor_id] = wall_time_tx
        
        # 执行发布
        if request.sensor_id in self.sensor_publishers:
            try:
                self.sensor_publishers[request.sensor_id](
                    request.data, 
                    request.seq, 
                    request.source_wall_time,
                    wall_time_tx,
                    request.metadata
                )
                self.stats["sensor_publish_count"] += 1
                return True
            except Exception as e:
                self.get_logger().error(f"Error publishing sensor {request.sensor_id}: {e}")
                return False
        else:
            self.get_logger().warn(f"No publisher registered for sensor: {request.sensor_id}")
            return False
    
    def receive_command(self, command: Any, stamp: float, command_data: Dict = None) -> bool:
        """
        接收控制命令（改造清单第7项：命令配对规则）
        """
        wall_time_rx = time.time()
        
        if not self.strict_sync:
            if self.command_handler:
                self.command_handler(command, stamp, wall_time_rx, command_data or {})
            return True
        
        with self.frame_lock:
            # 检查命令时间戳
            current_frame = self.frame_metadata.get(self.current_frame_seq)
            if current_frame is None:
                self.get_logger().warn("Received command but no current frame")
                return False
            
            # 改造清单第7项：命令配对规则 - 第一条 stamp ≥ 当前帧sim_time的命令
            if stamp < current_frame.sim_time:
                self.get_logger().warn(f"Command stamp {stamp:.6f} < current sim_time {current_frame.sim_time:.6f}, ignoring")
                return False
            
            # 检查是否已经收到该帧的命令
            if current_frame.command_received is not None:
                self.get_logger().debug(f"Frame {self.current_frame_seq} already has command, ignoring new command with stamp {stamp:.6f}")
                return False
            
            # 记录命令（改造清单第10项：时间戳埋点）
            current_frame.command_received = wall_time_rx
            self.pending_commands[stamp] = (command, wall_time_rx)
            self.last_command_stamp = stamp
            
            # 执行回调
            if self.command_handler:
                self.command_handler(command, stamp, wall_time_rx, command_data or {})
            
            self.stats["commands_matched"] += 1
            return True
    
    def complete_frame(self, seq: int) -> Optional[FrameMetadata]:
        """
        完成帧处理
        返回帧元数据用于分析
        """
        if not self.strict_sync:
            return None
        
        with self.frame_lock:
            if seq not in self.frame_metadata:
                return None
            
            frame_meta = self.frame_metadata[seq]
            frame_meta.command_applied = time.time()
            
            # 释放单帧在途锁
            if seq == self.current_frame_seq:
                self.frame_in_flight = False
                self.last_published_seq = seq
                self.stats["frames_published"] += 1
                
                # 计算延迟统计（改造清单第10项）
                if frame_meta.command_received:
                    total_latency = (frame_meta.command_applied - frame_meta.wall_time_start) * 1000
                    self.stats["avg_latency_ms"] = (self.stats["avg_latency_ms"] * 0.9 + total_latency * 0.1)
            
            return frame_meta
    
    def check_command_timeout(self, current_sim_time: float) -> bool:
        """
        检查命令超时（改造清单第13项：安全降级）
        """
        if not self.strict_sync or not self.frame_in_flight:
            return False
        
        current_frame = self.frame_metadata.get(self.current_frame_seq)
        if not current_frame:
            return False
        
        if current_frame.command_received is not None:
            return False  # 已收到命令
        
        # 检查超时
        elapsed = current_sim_time - current_frame.sim_time
        timeout_threshold = self.command_timeout
        
        if elapsed > timeout_threshold:
            self.stats["commands_timeout"] += 1
            self.get_logger().warn(f"Command timeout for frame {self.current_frame_seq} (elapsed: {elapsed:.3f}s)")
            return True
        
        return False
    
    def get_qos_profile(self) -> QoSProfile:
        """获取QoS配置（改造清单第11项）"""
        return self.sensor_qos
    
    def get_statistics(self) -> Dict:
        """获取统计信息"""
        with self.frame_lock:
            stats = self.stats.copy()
            stats["frame_in_flight"] = self.frame_in_flight
            stats["current_frame_seq"] = self.current_frame_seq
            stats["last_published_seq"] = self.last_published_seq
            return stats
    
    def _cleanup_old_frames(self):
        """清理旧帧数据"""
        if len(self.frame_metadata) > self.max_frame_history:
            old_seqs = sorted(self.frame_metadata.keys())[:-self.max_frame_history]
            for seq in old_seqs:
                del self.frame_metadata[seq]
                
    def shutdown(self):
        """关闭同步桥控制器"""
        self.get_logger().info("Shutting down SyncBridgeController")
        with self.frame_lock:
            self.frame_in_flight = False
        # 打印最终统计
        stats = self.get_statistics()
        self.get_logger().info(f"Final statistics: {stats}")