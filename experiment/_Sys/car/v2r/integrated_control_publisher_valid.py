#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from autoware_auto_control_msgs.msg import AckermannControlCommand
from rosgraph_msgs.msg import Clock  # 用于获取 ROS 时钟
import math
import serial
import struct
import logging
import threading
import queue
import time
import sys
import os
import datetime
import evdev
from evdev import ecodes
from pynput import keyboard
import yaml
import random
import heapq
import csv
from collections import deque

ANG_THRESHLOD = 0.2 
SPEED_THRESHOLD = 0.1

# =============================================================================
# 移植的算法类（从透传模块）
# =============================================================================
class AngleToPInterpolator:
    """角度到P值的线性插值器"""
    def __init__(self):
        self.points = []

    def add_point(self, angle_val, p_val):
        """按角度值升序添加数据点"""
        if not self.points or angle_val >= self.points[-1][0]:
            self.points.append((angle_val, p_val))
            return
        for i, (a, _) in enumerate(self.points):
            if angle_val < a:
                self.points.insert(i, (angle_val, p_val))
                return

    def get_p(self, angle_val):
        """根据角度获取插值后的P值"""
        if not self.points: return 0.0
        if angle_val <= self.points[0][0]: return self.points[0][1]
        if angle_val >= self.points[-1][0]: return self.points[-1][1]
        for i in range(len(self.points) - 1):
            a0, p0 = self.points[i]
            a1, p1 = self.points[i+1]
            if a0 <= angle_val < a1:
                return p0 + (p1 - p0) * (angle_val - a0) / (a1 - a0)
        return self.points[-1][1]

def map_speed_sigmoid(speed, min_speed=0.20, max_speed=1.3, min_mapped=5.0, max_mapped=40.0):
    """使用Sigmoid函数将速度映射到PWM范围"""
    if speed <= 0.05: return 0
    speed = min(speed, max_speed)
    norm_s = (speed - min_speed) / (max_speed - min_speed)
    sig_s = 1.0 / (1.0 + math.exp(-10.0 * (norm_s - 0.5)))
    return int(sig_s * (max_mapped - min_mapped) + min_mapped)

# =============================================================================
# 透传延迟监控类
# =============================================================================
class TransceiverLatencyMonitor:
    """透传延迟监控器"""
    def __init__(self, logger):
        self.logger = logger
        self.sequence_id = 0
        self.pending_requests = {}
        self.request_timeout_sec = 2.0
        
        # 延迟统计
        self.latency_e2e_period = deque()    # 端到端延迟
        self.latency_serial_period = deque()  # 串口延迟  
        self.latency_nrf_period = deque()     # NRF延迟
        
        # 总体统计
        self.total_sent = 0
        self.total_success = 0
        self.total_failed = 0
        
        # 锁
        self.stats_lock = threading.Lock()
        
    def get_next_sequence_id(self):
        """获取下一个序列号"""
        with self.stats_lock:
            seq = self.sequence_id
            self.sequence_id = (self.sequence_id + 1) & 0xFFFFFFFF
            return seq
            
    def add_pending_request(self, seq, send_time_e2e, send_time_serial, steering_angle, speed, trumpet_on):
        """添加待处理请求"""
        with self.stats_lock:
            self.pending_requests[seq] = {
                'send_time_e2e': send_time_e2e,
                'send_time_serial': send_time_serial,
                'steering_angle': steering_angle,
                'speed': speed,
                'trumpet_on': trumpet_on
            }
            self.total_sent += 1
            
    def handle_latency_result(self, seq, nrf_latency_us, nrf_fail_flag):
        """处理延迟结果"""
        with self.stats_lock:
            if seq in self.pending_requests:
                request_info = self.pending_requests.pop(seq)

                # 计算延迟
                now = time.perf_counter()
                e2e_latency_ms = (now - request_info['send_time_e2e']) * 1000
                serial_latency_ms = (now - request_info['send_time_serial']) * 1000

                if nrf_latency_us != nrf_fail_flag:
                    self.total_success += 1
                    self.latency_e2e_period.append(e2e_latency_ms)
                    self.latency_serial_period.append(serial_latency_ms)
                    self.latency_nrf_period.append(nrf_latency_us)
                else:
                    self.total_failed += 1

                return {
                    'e2e_latency_ms': e2e_latency_ms,
                    'serial_latency_ms': serial_latency_ms,
                    'nrf_latency_us': nrf_latency_us if nrf_latency_us != nrf_fail_flag else None,
                    'request_info': request_info,
                    'success': nrf_latency_us != nrf_fail_flag
                }
            else:
                self.logger.warning(f"收到未知或已超时的序列号 {seq} 的响应")
                return None
            
    def cleanup_timed_out_requests(self):
        """清理超时的请求"""
        now = time.perf_counter()
        with self.stats_lock:
            timed_out_seqs = []

            for seq, request_info in list(self.pending_requests.items()):
                if now - request_info['send_time_e2e'] > self.request_timeout_sec:
                    timed_out_seqs.append(seq)

            for seq in timed_out_seqs:
                if seq in self.pending_requests:
                    self.pending_requests.pop(seq)
                    self.total_failed += 1

        if timed_out_seqs:
            self.logger.warning(f"请求超时，序列号: {timed_out_seqs}")
                        
    def get_stats_and_clear(self):
        """获取统计数据并清空周期性统计"""
        with self.stats_lock:
            e2e_lat = list(self.latency_e2e_period)
            serial_lat = list(self.latency_serial_period)
            nrf_lat = list(self.latency_nrf_period)
            self.latency_e2e_period.clear()
            self.latency_serial_period.clear()
            self.latency_nrf_period.clear()
            
        return {
            'e2e_latencies': e2e_lat,
            'serial_latencies': serial_lat,
            'nrf_latencies': nrf_lat,
            'total_sent': self.total_sent,
            'total_success': self.total_success,
            'total_failed': self.total_failed
        }

# =============================================================================
# 增强的时序日志记录器（统一口径，支持 ros_time）- 增加 channel/meta 列
# =============================================================================
class EnhancedTimingLogger:
    """增强的延迟时序日志记录器（统一口径，支持 ROS 时间对齐）"""
    def __init__(self, log_dir="logs"):
        self.log_dir = log_dir
        os.makedirs(log_dir, exist_ok=True)
        
        # 生成时间戳
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # 原有的timing_log.csv（保持兼容性）
        self.timing_csv_file = os.path.join(log_dir, f"timing_log_{timestamp}.csv")
        
        # 新的透传延迟详细日志
        self.transceiver_csv_file = os.path.join(log_dir, f"transceiver_latency_{timestamp}.csv")

        # 统一时间轴锚点，用于 wall/perf → ros_time 映射
        self.wall_anchor = time.time()          # 记录创建时刻的 wall_time
        self.perf_anchor = time.perf_counter()  # 记录创建时刻的 perf_counter
        self.ros_anchor = None                  # 等收到 /clock 后设置
        
        # 初始化CSV文件
        self._init_timing_csv()
        self._init_transceiver_csv()
        
        # 文件锁
        self._csv_lock = threading.Lock()
        
        logging.info(f"时序日志: {self.timing_csv_file}")
        logging.info(f"透传延迟日志: {self.transceiver_csv_file}")

    def set_ros_anchor(self, ros_time_now: float):
        """由上层在拿到 /clock 后调用，建立 wall↔ros/perf↔ros 映射锚点"""
        with self._csv_lock:
            self.ros_anchor = float(ros_time_now)
            self.wall_anchor = time.time()
            self.perf_anchor = time.perf_counter()
            # 追加一行 #meta 记录最新锚点，便于离线重建
            try:
                with open(self.transceiver_csv_file, 'a', newline='', encoding='utf-8') as f:
                    writer = csv.writer(f)
                    writer.writerow([
                        '#meta', '',
                        f"{self.perf_anchor:.6f}",
                        f"{self.wall_anchor:.6f}",
                        f"{self.ros_anchor:.9f}",
                        '', '', '', '', '', '', '', '', ''
                    ])
            except Exception as e:
                logging.error(f"Error appending meta anchor: {e}")

    def _estimate_ros_time(self, wall_time: float = None, perf_time: float = None):
        """使用最新锚点将 wall_time 或 perf_counter 映射为 ros_time"""
        if self.ros_anchor is None:
            return None
        if wall_time is not None:
            return self.ros_anchor + (wall_time - self.wall_anchor)
        if perf_time is not None:
            return self.ros_anchor + (perf_time - self.perf_anchor)
        return None

    def _init_timing_csv(self):
        """初始化原有的timing CSV文件头部"""
        with open(self.timing_csv_file, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow([
                'timestamp', 'event_type', 'pc_time', 'arduino_time', 'delay_ms',
                'steering_angle', 'speed', 'mapped_steering', 'mapped_speed', 'reason'
            ])

    def _init_transceiver_csv(self):
        """初始化透传延迟CSV文件头部（统一增加 wall_time/ros_time，并附加 channel/meta 列）"""
        with open(self.transceiver_csv_file, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow([
                'event_type', 'sequence_id',
                'pc_time', 'wall_time', 'ros_time',
                'delay_ms', 'nrf_latency_us',
                'steering_angle', 'speed', 'trumpet_on',
                'e2e_latency_ms', 'serial_latency_ms',
                'channel', 'meta'
            ])
            writer.writerow([
                '#meta', '',
                f"{self.perf_anchor:.6f}",
                f"{self.wall_anchor:.6f}",
                f"{self.ros_anchor:.9f}" if self.ros_anchor is not None else "",
                '', '', '', '', '', '', '',
                '', ''
            ])

    def log_timing_event(self, event_type, pc_time, arduino_time, delay_ms, 
                         steering_angle=0.0, speed=0.0, mapped_steering=0.0, mapped_speed=0.0, reason=""):
        """记录原有格式的时序事件"""
        with self._csv_lock:
            try:
                with open(self.timing_csv_file, 'a', newline='', encoding='utf-8') as f:
                    writer = csv.writer(f)
                    log_entry_timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
                    writer.writerow([
                        log_entry_timestamp, event_type, pc_time, arduino_time, delay_ms,
                        f"{steering_angle:.3f}", f"{speed:.3f}", mapped_steering, mapped_speed, reason
                    ])
            except Exception as e:
                logging.error(f"Error writing timing log: {e}")

    def log_transceiver_event(self, event_type, sequence_id, pc_time, arduino_time=None, 
                              delay_ms=None, nrf_latency_us=None, steering_angle=None, 
                              speed=None, trumpet_on=None, e2e_latency_ms=None, serial_latency_ms=None,
                              wall_time=None, ros_time=None, channel=None, meta=None):
        """记录透传延迟事件（统一加入 wall_time/ros_time/channel/meta 列）"""
        wt = wall_time if wall_time is not None else time.time()
        rt = ros_time if ros_time is not None else self._estimate_ros_time(wall_time=wt, perf_time=pc_time)

        with self._csv_lock:
            try:
                with open(self.transceiver_csv_file, 'a', newline='', encoding='utf-8') as f:
                    writer = csv.writer(f)
                    writer.writerow([
                        event_type,
                        sequence_id if sequence_id is not None else "",
                        f"{pc_time:.6f}" if pc_time is not None else "",
                        f"{wt:.6f}" if wt is not None else "",
                        f"{rt:.9f}" if rt is not None else "",
                        f"{delay_ms:.3f}" if delay_ms is not None else "",
                        nrf_latency_us if nrf_latency_us is not None else "",
                        f"{steering_angle:.3f}" if steering_angle is not None else "",
                        f"{speed:.3f}" if speed is not None else "",
                        trumpet_on if trumpet_on is not None else "",
                        f"{e2e_latency_ms:.3f}" if e2e_latency_ms is not None else "",
                        f"{serial_latency_ms:.3f}" if serial_latency_ms is not None else "",
                        channel if channel is not None else "",
                        meta if meta is not None else ""
                    ])
            except Exception as e:
                logging.error(f"Error writing transceiver log: {e}")

# =============================================================================
# IntegratedControlPublisher 节点（valid专用：含开环测试执行器）
# =============================================================================
class IntegratedControlPublisher(Node):

    MODE_AUTO = 'AUTO'
    MODE_MANUAL = 'MANUAL'
    MODE_WHEEL = 'WHEEL'

    # Data packet type constants
    TIME_SYNC_HEADER = 0x43
    ACK_HEADER = 0x44
    ACK_RECEIVED = 0x10
    ACK_SENT = 0x11
    SYNC_FAILURE_HEADER = 0x45
    MSG_TYPE_COMMAND = 0x01
    MSG_TYPE_NRF_INIT = 0x02

    DECODING_STATUS_HEADER = 0x46
    
    # 透传协议定义
    PC_TO_ARDUINO_CMD = 0x70
    ARDUINO_TO_PC_RES = 0x71
    HDR_STATUS_REP = 0x60
    NRF_FAIL_FLAG = 0xFFFFFFFF
    
    # Wheel control device configuration
    WHEEL_DEVICE_NAME = "Logitech G29 Driving Force Racing Wheel"
    WHEEL_KEYWORDS = ["g29", "logitech", "wheel", "driving force"]

    def __init__(self):
        super().__init__('integrated_control_publisher_valid')

        self.stop_event = threading.Event()

        # Load configuration
        self.config = self._load_config()
        
        # Setup logging
        self._setup_logging()
        
        self.logger.info("=== Integrated Control Publisher (VALID) Starting ===")
        
        # 初始化插值器（移植的算法）
        self._init_interpolator()
        
        # 初始化透传延迟监控器
        self._init_transceiver_monitor()
        
        # Initialize V2R latency injection
        self._init_v2r_latency()
        
        # Create log directory
        log_dir = self.config['logging']['log_dir']
        if not os.path.exists(log_dir):
            os.makedirs(log_dir)
        
        # 初始化增强的时序日志记录器
        self.enhanced_timing_logger = EnhancedTimingLogger(log_dir)
        
        # 保持原有的timing_log_path兼容性
        self.timing_log_path = self.enhanced_timing_logger.timing_csv_file
            
        self.log_lock = threading.Lock()
        self.stop_flag = False
        
        # Declare and get parameters
        self.declare_parameter('port', '/dev/ttyUSB0')
        self.declare_parameter('baudrate', 115200)
        self.declare_parameter('timeout', 0.5)
        self.declare_parameter('sync_max_attempts', 3)
        self.declare_parameter('sync_timeout', 0.1)
        self.declare_parameter('min_command_interval_ms', 20)

        port = self.get_parameter('port').get_parameter_value().string_value
        baudrate = self.get_parameter('baudrate').get_parameter_value().integer_value
        timeout = self.get_parameter('timeout').get_parameter_value().double_value
        self.sync_max_attempts = self.get_parameter('sync_max_attempts').get_parameter_value().integer_value
        self.sync_timeout = self.get_parameter('sync_timeout').get_parameter_value().double_value
        self.min_command_interval = self.get_parameter('min_command_interval_ms').get_parameter_value().integer_value / 1000.0
        
        self.logger.info(f"Parameters: port={port}, baudrate={baudrate}, timeout={timeout}s")
        self.logger.info(f"Sync config: max_attempts={self.sync_max_attempts}, timeout={self.sync_timeout}s")
        self.logger.info(f"Command rate limit: min_interval={self.min_command_interval*1000:.0f}ms")
        
        # Initialize variables
        self.pre_steering_tire_angle = 0.0
        self.pre_speed = 0.0
        self.data_queue = queue.Queue()
        
        self.cmd_lock = threading.Lock()
        self.steering_angle_deg = 0.0
        self.speed = 0.0
        self.mode = self.MODE_AUTO
        self.mode_lock = threading.RLock()
        self.last_wheel_status_log = 0
        
        # Timestamp related variables
        self.time_base = int(time.time() * 1000)
        self.time_sync_lock = threading.Lock()
        self.time_synced = False
        self.pc_arduino_offset = 0
        self.last_sync_time = 0
        self.command_timestamps = {}
        self.sync_attempts = 0
        self.sync_failed = False
        self.sync_failure_count = 0
        self.max_sync_failures = 3

        # Store recent sent control commands
        self.last_command_store = {}
        self.last_command_lock = threading.Lock()

        # Record last sent commands
        self.last_sent_commands = {
            'steering_angle_deg': None,
            'speed': None
        }
        self.last_command_send_time = 0

        # Wheel control related variables
        self.wheel_device = None
        self.wheel_thread = None
        self.wheel_lock = threading.Lock()
        self.wheel_values = {
            'wheel': 33000,
            'Accelerater': 255,
            'Brake': 255,
            'Gear_Forward': 0,
            'Gear_Push_Back': 0,
        }
        
        self.last_wheel_values = self.wheel_values.copy()
        self.gear_direction = 1
        
        # Horn state variables
        self.trumpet_active = False
        self.trumpet_timer = None

        # Initialize keyboard listening
        self.key_state = set()

        # R2 button dynamic recognition
        self.r2_button_codes = [294]
        self.r2_button_detected = False
        
        # Initialize serial port
        try:
            self.ser = serial.Serial(port, baudrate, timeout=timeout)
            if self.ser.is_open:
                self.logger.info(f"Successfully opened serial port: {port}")
            else:
                self.logger.error(f"Unable to open serial port: {port}")
                raise Exception(f"Unable to open serial port: {port}")
        except Exception as e:
            self.logger.error(f"Error opening serial port: {e}")
            sys.exit(1)

        time.sleep(2)

        # ROS /clock 订阅：用于建立 ROS 时间锚点
        self.clock_subscription = self.create_subscription(
            Clock, '/clock', self._clock_cb, 10
        )
        self._ros_anchor_set = False

        # Define device event to mapping function dictionary
        self.EVENT_CODE_TO_KEY = {
            ecodes.EV_ABS: {
                0: {"name": "wheel", "func": self.map_wheel},
                1: {"name": "Accelerater", "func": self.map_accelerator},
                2: {"name": "Brake", "func": self.map_brake},
                3: {"name": "wheel_alt", "func": self.map_wheel},
                4: {"name": "Accelerater_alt", "func": self.map_accelerator},
                5: {"name": "Brake_alt", "func": self.map_brake},
            },
            ecodes.EV_KEY: {
                ecodes.BTN_TR: {"name": "Right_pick", "meaning": "Right turn"},
                ecodes.BTN_TL: {"name": "Left_pick", "meaning": "Left turn"},
                ecodes.BTN_SELECT: {"name": "ENTER", "meaning": "Horn/Buzzer", "func": self.handle_enter_button},
                704: {"name": "ENTER2", "meaning": "Horn backup", "func": self.handle_enter_button},
                711: {"name": "ENTER3", "meaning": "Horn backup", "func": self.handle_enter_button},
                294: {"name": "R2", "meaning": "TO_WHEEL switch to wheel", "func": self.switch_to_wheel_mode},
                298: {"name": "R3", "meaning": "TO_AUTO switch to auto", "func": self.switch_to_auto_mode},
                302: {"name": "Gear_Forward", "meaning": "Gear forward", "func": self.set_reverse_gear},
                303: {"name": "Gear_Push_Back", "meaning": "Gear backward", "func": self.set_forward_gear},
            }
        }

        # 使用透传模式等待Arduino就绪
        if self._wait_for_arduino_ready():
            self.logger.info("Arduino已就绪，透传模式初始化成功")
        else:
            self.logger.warning("Arduino初始化失败，但将继续运行")

        self.logger.info("Current mode: AUTO")

        # Start threads
        self.read_thread = threading.Thread(target=self.read_from_serial, daemon=True)
        self.read_thread.start()
        
        # 启动透传延迟统计线程
        self.transceiver_stats_thread = threading.Thread(target=self._transceiver_stats_reporter, daemon=True)
        self.transceiver_stats_thread.start()

        # Start keyboard listening thread
        self.keyboard_thread = threading.Thread(target=self.keyboard_input_listener, daemon=True)
        self.keyboard_thread.start()

        # Create ROS subscription（AUTO模式下才使用）
        self.subscription = self.create_subscription(
            AckermannControlCommand,
            '/control/command/control_cmd',
            self.listener_callback,
            1)

        # Start time sync thread
        self.sync_time_thread = threading.Thread(target=self.periodic_time_sync, daemon=True)
        self.sync_time_thread.start()

        # Initialize wheel device
        self.init_wheel_device()

        # Start wheel status check thread
        self.wheel_status_thread = threading.Thread(target=self.check_wheel_status, daemon=True)
        self.wheel_status_thread.start()

        # Start R2 button recognition thread
        self.r2_detect_thread = threading.Thread(target=self.r2_button_detection, daemon=True)
        self.r2_detect_thread.start()

        # Open-loop test state
        self.test_running = False
        self.test_stop_event = threading.Event()
        self.open_loop_test_thread = None

        # Send initial stop command
        self.logger.info("Sending initial stop command")
        self.send_stop_command()

    # ROS /clock 回调：设置一次锚点
    def _clock_cb(self, msg: Clock):
        if not self._ros_anchor_set and hasattr(self, 'enhanced_timing_logger') and self.enhanced_timing_logger:
            ros_time_now = msg.clock.sec + msg.clock.nanosec * 1e-9
            self.enhanced_timing_logger.set_ros_anchor(ros_time_now)
            self._ros_anchor_set = True
            self.logger.info(f"ROS anchor set: ros_time={ros_time_now:.9f}")

    def _init_interpolator(self):
        """初始化插值器（从透传模块移植）"""
        self.interpolator = AngleToPInterpolator()
        self.interpolator.add_point(0, 0)
        self.interpolator.add_point(2, 8)
        self.interpolator.add_point(5, 15)
        self.interpolator.add_point(8, 20)
        self.interpolator.add_point(14, 50)
        self.interpolator.add_point(15, 60)
        self.interpolator.add_point(20, 85)
        self.interpolator.add_point(25, 100)
        self.interpolator.add_point(30, 120)
        self.logger.info("角度插值器初始化完成")

    def _init_transceiver_monitor(self):
        """初始化透传延迟监控器"""
        self.transceiver_monitor = TransceiverLatencyMonitor(self.logger)
        self.logger.info("透传延迟监控器初始化完成")

    def _build_nrf_payload(self, steering_angle, speed, trumpet_on):
        """构建NRF载荷（使用PC端算法）"""
        # 角度映射
        abs_angle = abs(steering_angle)
        p_val = self.interpolator.get_p(abs_angle)
        if steering_angle < 0:
            mapped_steering = int(120 - p_val)
        else:
            mapped_steering = int(120 + p_val)
        mapped_steering = max(0, min(255, mapped_steering))
        
        # 速度映射
        abs_speed = abs(speed)
        mapped_val = map_speed_sigmoid(abs_speed)
        if speed < 0:
            mapped_speed = int(128 - mapped_val)
        else:
            mapped_speed = int(128 + mapped_val)
        mapped_speed = max(0, min(255, mapped_speed))
        
        # 构建载荷（按照Arduino的set_txbuff格式）
        tx_buf = bytearray(10)
        tx_buf[0] = 0x55  # 包头帧1
        tx_buf[1] = 0x7E  # 包头帧2
        tx_buf[2] = 0x01  # ST
        tx_buf[3] = mapped_steering & 0xFF
        tx_buf[4] = 0x01 if trumpet_on else 0x00  # 喇叭状态
        tx_buf[5] = mapped_speed & 0xFF
        tx_buf[6] = 0x00  # acceleration
        
        checksum = 0
        for i in range(2, 7):
            checksum ^= tx_buf[i]
        tx_buf[7] = checksum
        tx_buf[8] = 0x7E  # 包尾帧1
        tx_buf[9] = 0x55  # 包尾帧2
        
        return bytes(tx_buf), mapped_steering, mapped_speed

    def _calculate_xor_checksum(self, data: bytes) -> int:
        """计算字节数组的异或校验和"""
        chk = 0
        for byte in data:
            chk ^= byte
        return chk

    def _wait_for_arduino_ready(self, timeout_sec=5.0):
        """等待Arduino就绪信号（透传模式）"""
        self.logger.info("正在等待Arduino就绪信号...")
        start_time = time.time()
        buffer = bytearray()
        
        while time.time() - start_time < timeout_sec:
            if self.ser.in_waiting > 0:
                buffer.extend(self.ser.read(self.ser.in_waiting))
                
                # 查找状态报告帧 [0x60][0x01][status][chk]
                start_index = buffer.find(bytes([self.HDR_STATUS_REP]))
                if start_index != -1 and len(buffer) >= start_index + 4:
                    frame = buffer[start_index : start_index + 4]
                    hdr, plen, payload_byte, chk = frame[0], frame[1], frame[2], frame[3]
                    
                    if plen == 1:
                        # 统一校验：chk = (hdr ^ plen) ^ xor(payload)
                        chk_calc = (hdr ^ plen) ^ self._calculate_xor_checksum(bytes([payload_byte]))
                        if chk_calc == chk:
                            if payload_byte == 0x01:
                                self.logger.info("Arduino已就绪 (nRF模块初始化成功)。")
                                return True
                            else:
                                self.logger.error("Arduino报告nRF模块初始化失败！")
                                return False
            time.sleep(0.01)
        
        self.logger.error(f"在 {timeout_sec} 秒内未收到Arduino的就绪信号。")
        return False

    def _send_transceiver_command(self, steering_angle, speed, trumpet_on, force_send=False, channel=None, meta=None):
        """发送透传控制命令（valid专用：可附加 channel/meta）"""
        current_monotonic_time = time.monotonic()
        if not force_send and (current_monotonic_time - self.last_command_send_time < self.min_command_interval):
            return False

        try:
            # 记录发送时间（用于计算延迟）
            send_time_e2e = time.perf_counter()
            
            # 构建NRF载荷
            nrf_payload, mapped_steering, mapped_speed = self._build_nrf_payload(steering_angle, speed, trumpet_on)
            
            # 获取序列号
            seq = self.transceiver_monitor.get_next_sequence_id()
            
            # 构建PC到Arduino的载荷：序列号 + NRF载荷
            pc_payload = struct.pack('<I', seq) + nrf_payload
            
            # 构建完整帧 [0x70][len][payload][chk]
            hdr = self.PC_TO_ARDUINO_CMD
            plen = len(pc_payload)
            chk_final = (hdr ^ plen) ^ self._calculate_xor_checksum(pc_payload)
            frame = struct.pack('<BB', hdr, plen) + pc_payload + struct.pack('<B', chk_final)
            
            # 记录串口发送时间
            send_time_serial = time.perf_counter()
            
            # 发送帧
            self.transceiver_monitor.add_pending_request(
                seq, send_time_e2e, send_time_serial, steering_angle, speed, trumpet_on
            )
            self.ser.write(frame)
            self.last_command_send_time = current_monotonic_time
            
            # 记录发送事件（统一加入 wall_time + channel/meta）
            self.enhanced_timing_logger.log_transceiver_event(
                event_type="CMD_SENT",
                sequence_id=seq,
                pc_time=send_time_e2e,
                steering_angle=steering_angle,
                speed=speed,
                trumpet_on=trumpet_on,
                wall_time=time.time(),
                channel=channel, meta=meta
            )
            
            # 兼容旧格式日志
            self.log_timing_event("CMD_SENT", self.get_timestamp(), 0, 0, 
                                  steering_angle, speed, mapped_steering, mapped_speed)
            
            hex_msg = " ".join(f"{byte:02X}" for byte in frame)
            log_message = f"Transceiver send: seq={seq}, angle={steering_angle:.3f}, speed={speed:.3f}, horn={'on' if trumpet_on else 'off'}, HEX={hex_msg[:50]}..."
            
            if self.mode == self.MODE_WHEEL:
                self.logger.debug(log_message)
            else:
                self.logger.info(log_message)

            self.last_sent_commands['speed'] = speed
            self.last_sent_commands['steering_angle_deg'] = steering_angle
            return True
                
        except Exception as e:
            self.logger.error(f"Error sending transceiver command: {e}")
            return False

    def _handle_transceiver_response(self, payload):
        """处理透传响应"""
        if len(payload) < 8: return
        seq, nrf_latency_us = struct.unpack('<II', payload)

        result = self.transceiver_monitor.handle_latency_result(seq, nrf_latency_us, self.NRF_FAIL_FLAG)
        if result:
            now_pc = time.perf_counter()
            now_wall = time.time()
            # 记录接收事件
            self.enhanced_timing_logger.log_transceiver_event(
                event_type="CMD_RECEIVED",
                sequence_id=seq,
                pc_time=now_pc,
                delay_ms=result['serial_latency_ms'],
                nrf_latency_us=result['nrf_latency_us'],
                steering_angle=result['request_info']['steering_angle'],
                speed=result['request_info']['speed'],
                trumpet_on=result['request_info']['trumpet_on'],
                e2e_latency_ms=result['e2e_latency_ms'],
                serial_latency_ms=result['serial_latency_ms'],
                wall_time=now_wall
            )
            
            # 如果NRF发送成功，记录发送完成事件
            if result['success']:
                self.enhanced_timing_logger.log_transceiver_event(
                    event_type="CMD_SENT_BY_NRF",
                    sequence_id=seq,
                    pc_time=time.perf_counter(),
                    delay_ms=result['e2e_latency_ms'],  # 完整的端到端延迟
                    nrf_latency_us=result['nrf_latency_us'],
                    steering_angle=result['request_info']['steering_angle'],
                    speed=result['request_info']['speed'],
                    trumpet_on=result['request_info']['trumpet_on'],
                    e2e_latency_ms=result['e2e_latency_ms'],
                    serial_latency_ms=result['serial_latency_ms'],
                    wall_time=time.time()
                )
                
                # 兼容旧格式日志
                self.log_timing_event("CMD_SENT_BY_NRF", self.get_timestamp(), 0, 
                                      result['e2e_latency_ms'], 
                                      result['request_info']['steering_angle'], 
                                      result['request_info']['speed'])
            else:
                # 记录失败事件
                self.enhanced_timing_logger.log_transceiver_event(
                    event_type="CMD_FAILED",
                    sequence_id=seq,
                    pc_time=time.perf_counter(),
                    delay_ms=result['e2e_latency_ms'],
                    steering_angle=result['request_info']['steering_angle'],
                    speed=result['request_info']['speed'],
                    trumpet_on=result['request_info']['trumpet_on'],
                    e2e_latency_ms=result['e2e_latency_ms'],
                    serial_latency_ms=result['serial_latency_ms'],
                    wall_time=time.time()
                )

    def _transceiver_stats_reporter(self):
        """透传统计报告器"""
        while not self.stop_event.wait(1.0):
            self.transceiver_monitor.cleanup_timed_out_requests()
            
            stats = self.transceiver_monitor.get_stats_and_clear()
            
            e2e_lat = stats['e2e_latencies']
            serial_lat = stats.get('serial_latencies', [])
            nrf_lat = stats['nrf_latencies']
            
            success_count = len(e2e_lat)
            rate = success_count / 1.0
            
            e2e_avg = sum(e2e_lat) / len(e2e_lat) if e2e_lat else 0
            e2e_max = max(e2e_lat) if e2e_lat else 0
            serial_avg = sum(serial_lat) / len(serial_lat) if serial_lat else 0
            serial_max = max(serial_lat) if serial_lat else 0
            nrf_avg = sum(nrf_lat) / len(nrf_lat) if nrf_lat else 0
            nrf_max = max(nrf_lat) if nrf_lat else 0

            if success_count > 0:
                stats_line = (f"\r[Transceiver] RATE: {rate:.1f}/s | "
                              f"E2E: {e2e_avg:.2f}/{e2e_max:.2f}ms | "
                              f"Serial: {serial_avg:.2f}/{serial_max:.2f}ms | "
                              f"nRF: {nrf_avg:.0f}/{nrf_max:.0f}us | "
                              f"Success: {stats['total_success']}/{stats['total_sent']}   ")
                print(stats_line, end="", flush=True)

    def _load_config(self):
        """Load configuration from YAML file"""
        config_path = os.path.join(os.path.dirname(__file__), 'config', 'v2r_latency_config.yaml')
        try:
            with open(config_path, 'r') as f:
                config = yaml.safe_load(f)
            return config
        except FileNotFoundError:
            default_config = {
                'v2r_latency': {
                    'delay_mode': 'none',
                    'delay_ms': 0,
                    'jitter_ms': 0,
                    'drop_prob': 0.0,
                    'queue_policy': 'replace',
                    'seed': 12345
                },
                'logging': {
                    'console_level': 'INFO',
                    'file_level': 'DEBUG',
                    'enable_timing_log': True,
                    'log_dir': 'logs'
                }
            }
            config_dir = os.path.dirname(config_path)
            if not os.path.exists(config_dir):
                os.makedirs(config_dir)
            with open(config_path, 'w') as f:
                yaml.dump(default_config, f, default_flow_style=False)
            print(f"Created default config file: {config_path}")
            return default_config
        except Exception as e:
            print(f"Error loading config: {e}, using defaults")
            return {
                'v2r_latency': {
                    'delay_mode': 'none',
                    'delay_ms': 0,
                    'jitter_ms': 0,
                    'drop_prob': 0.0,
                    'queue_policy': 'replace',
                    'seed': 12345
                },
                'logging': {
                    'console_level': 'INFO',
                    'file_level': 'DEBUG',
                    'enable_timing_log': True,
                    'log_dir': 'logs'
                }
            }

    def _setup_logging(self):
        """Setup logging configuration"""
        log_dir = self.config['logging']['log_dir']
        if not os.path.exists(log_dir):
            os.makedirs(log_dir)
        
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        comm_log_filename = os.path.join(log_dir, f"comm_details_{timestamp}.log")
        
        file_handler = logging.FileHandler(comm_log_filename)
        file_handler.setLevel(getattr(logging, self.config['logging']['file_level']))
        file_format = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
        file_handler.setFormatter(file_format)
        
        console_handler = logging.StreamHandler()
        console_handler.setLevel(getattr(logging, self.config['logging']['console_level']))
        console_handler.setFormatter(file_format)
        
        self.logger = logging.getLogger(__name__)
        self.logger.setLevel(logging.DEBUG)
        self.logger.addHandler(file_handler)
        self.logger.addHandler(console_handler)
        
        self.logger.info(f"Communication details log file: {comm_log_filename}")

    def _init_v2r_latency(self):
        """Initialize V2R latency injection system"""
        v2r_config = self.config['v2r_latency']
        
        self.v2r_params = {
            'mode': v2r_config['delay_mode'],
            'delay_ms': v2r_config['delay_ms'],
            'jitter_ms': v2r_config['jitter_ms'],
            'drop_prob': v2r_config['drop_prob'],
            'queue_policy': v2r_config['queue_policy'],
            'seed': v2r_config['seed']
        }
        
        self.v2r_rng = random.Random(self.v2r_params['seed'])
        self.v2r_heap = []
        self.v2r_seq = 0
        self.v2r_lock = threading.Lock()
        
        # Start V2R scheduler thread
        self.v2r_scheduler_thread = threading.Thread(target=self._v2r_scheduler_loop, daemon=True)
        self.v2r_scheduler_thread.start()
        
        self.logger.info(f"V2R latency injection initialized: mode={self.v2r_params['mode']}, "
                        f"delay={self.v2r_params['delay_ms']}ms, jitter={self.v2r_params['jitter_ms']}ms")

    def _sample_v2r_delay_ms(self):
        """Sample V2R delay in milliseconds"""
        mode = self.v2r_params['mode']
        base = self.v2r_params['delay_ms']
        jit = self.v2r_params['jitter_ms']
        if mode == 'none':
            return 0
        elif mode == 'fixed':
            return max(0, base)
        elif mode == 'uniform':
            return max(0, base + self.v2r_rng.uniform(-jit, jit))
        elif mode == 'normal':
            return max(0, base + self.v2r_rng.gauss(0, jit))
        else:
            return 0

    def _enqueue_v2r_cmd(self, steering_deg, speed, channel=None, meta=None):
        """Enqueue V2R command with latency injection"""
        # Drop packet check
        if self.v2r_rng.random() < self.v2r_params['drop_prob']:
            self.log_timing_event("V2R_DROP", self.get_timestamp(), 0, 0, steering_deg, speed, 
                                  reason=f"drop_prob={self.v2r_params['drop_prob']}")
            return
            
        delay_ms = int(self._sample_v2r_delay_ms())
        due = time.monotonic() + delay_ms / 1000.0
        
        with self.v2r_lock:
            if self.v2r_params['queue_policy'] == 'replace':
                self.v2r_heap.clear()
            self.v2r_seq += 1
            heapq.heappush(self.v2r_heap, (due, self.v2r_seq, {
                'steer': steering_deg, 
                'speed': speed, 
                'inj_ms': delay_ms,
                'channel': channel,
                'meta': meta
            }))
            
        self.log_timing_event("V2R_ENQUEUE", self.get_timestamp(), 0, delay_ms, steering_deg, speed, 
                              reason=f"policy={self.v2r_params['queue_policy']}")

    def _v2r_scheduler_loop(self):
        """V2R scheduler main loop"""
        while not self.stop_event.is_set():
            now = time.monotonic()
            job = None
            
            with self.v2r_lock:
                if self.v2r_heap and self.v2r_heap[0][0] <= now:
                    _, _, job = heapq.heappop(self.v2r_heap)
                    
            if job:
                # 发送命令（使用透传模式），带上 channel/meta
                self._send_transceiver_command(job['steer'], job['speed'], self.trumpet_active,
                                               channel=job.get('channel'), meta=job.get('meta'))
                # Record injection actual effect
                self.log_timing_event("V2R_DEQUEUED_SEND", self.get_timestamp(), 0, job['inj_ms'], 
                                      job['steer'], job['speed'])
            else:
                self.stop_event.wait(0.001)

    # -------------------- 开环测试：入口与执行 --------------------
    def start_open_loop_test(self, channel='steer'):
        """启动开环测试线程"""
        if self.test_running:
            self.logger.warning("Open-loop test already running")
            return
        self.test_running = True
        self.test_stop_event.clear()
        # 强制切换到 MANUAL，防止 AUTO/SUT 回调覆盖
        with self.mode_lock:
            self.mode = self.MODE_MANUAL
        self.logger.info(f"Open-loop test starting on channel={channel}")
        self.open_loop_test_thread = threading.Thread(target=self.run_open_loop_tests, args=(channel,), daemon=True)
        self.open_loop_test_thread.start()

    def stop_open_loop_test(self):
        """停止开环测试"""
        if not self.test_running:
            self.logger.info("No open-loop test is running.")
            return
        self.logger.info("Stopping open-loop test...")
        self.test_stop_event.set()
        if self.open_loop_test_thread:
            self.open_loop_test_thread.join(timeout=3.0)
        self.test_running = False
        # 停车
        self.send_stop_command(force_send=True)
        self.logger.info("Open-loop test stopped")

    def _emit_meta_event(self, etype, channel, meta):
        """辅助：记录测试段边界事件（无 seq）"""
        self.enhanced_timing_logger.log_transceiver_event(
            event_type=etype,
            sequence_id=None,
            pc_time=time.perf_counter(),
            wall_time=time.time(),
            channel=channel,
            meta=meta
        )

    def run_open_loop_tests(self, channel='steer'):
        """
        执行开环测试序列：
          - channel='steer': 固定速度，转向阶跃
          - channel='long' : 固定转角，速度阶跃
          - channel='sine' : 转向小幅正弦扫频
        """
        try:
            # 安全起步：全停
            self.send_stop_command(force_send=True)
            time.sleep(0.5)

            session_id = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            if channel == 'steer':
                self._run_steer_step_plan(session_id)
            elif channel == 'long':
                self._run_long_step_plan(session_id)
            elif channel == 'sine':
                self._run_steer_sine_sweep(session_id)
            else:
                self.logger.error(f"Unknown test channel: {channel}")

        except Exception as e:
            self.logger.error(f"Open-loop test error: {e}", exc_info=True)
        finally:
            # 结束时安全停车
            self.send_stop_command(force_send=True)
            self.test_running = False
            self.logger.info("Open-loop test finished")

    def _run_steer_step_plan(self, session_id):
        """转向通道：速度固定 0.4 m/s，转角阶跃 [+10,0,-10,0]，每步 3.5 s，重复 3 轮"""
        speed_const = 0.4
        step_deg_seq = [10.0, 0.0, -10.0, 0.0]
        hold_sec = 3.5
        repeats = 3

        meta_header = f"session={session_id};plan=steer_step;speed={speed_const}"
        self._emit_meta_event("TEST_SESSION_BEGIN", "steer", meta_header)

        # 先把速度拉到常值
        self._emit_meta_event("TEST_SEG_BEGIN", "steer", f"{meta_header};seg=hold_speed")
        t0 = time.monotonic()
        while time.monotonic() - t0 < 2.0 and not self.test_stop_event.is_set():
            self._send_transceiver_command(0.0, speed_const, self.trumpet_active, channel='steer', meta='hold_speed')
            time.sleep(self.min_command_interval)
        self._emit_meta_event("TEST_SEG_END", "steer", f"{meta_header};seg=hold_speed")

        # 阶跃激励
        for rep in range(repeats):
            for idx, deg in enumerate(step_deg_seq):
                seg_meta = f"{meta_header};rep={rep+1};step={idx+1};deg={deg}"
                self._emit_meta_event("TEST_SEG_BEGIN", "steer", seg_meta)
                t0 = time.monotonic()
                while time.monotonic() - t0 < hold_sec and not self.test_stop_event.is_set():
                    self._send_transceiver_command(deg, speed_const, self.trumpet_active, channel='steer', meta=seg_meta)
                    time.sleep(self.min_command_interval)
                self._emit_meta_event("TEST_SEG_END", "steer", seg_meta)

        # 返回零位与停车
        self._emit_meta_event("TEST_SEG_BEGIN", "steer", f"{meta_header};seg=stop")
        t0 = time.monotonic()
        while time.monotonic() - t0 < 1.0 and not self.test_stop_event.is_set():
            self._send_transceiver_command(0.0, 0.0, self.trumpet_active, channel='steer', meta='stop')
            time.sleep(self.min_command_interval)
        self._emit_meta_event("TEST_SEG_END", "steer", f"{meta_header};seg=stop")
        self._emit_meta_event("TEST_SESSION_END", "steer", meta_header)

    def _run_long_step_plan(self, session_id):
        """纵向通道：转角固定 0°，速度阶跃 [0→0.6→0→-0.4→0]，每步 4.0 s，重复 2 轮"""
        steer_const = 0.0
        step_speed_seq = [0.0, 0.6, 0.0, -0.4, 0.0]
        hold_sec = 4.0
        repeats = 2

        meta_header = f"session={session_id};plan=long_step;steer={steer_const}"
        self._emit_meta_event("TEST_SESSION_BEGIN", "long", meta_header)

        for rep in range(repeats):
            for idx, spd in enumerate(step_speed_seq):
                seg_meta = f"{meta_header};rep={rep+1};step={idx+1};speed={spd}"
                self._emit_meta_event("TEST_SEG_BEGIN", "long", seg_meta)
                t0 = time.monotonic()
                while time.monotonic() - t0 < hold_sec and not self.test_stop_event.is_set():
                    self._send_transceiver_command(steer_const, spd, self.trumpet_active, channel='long', meta=seg_meta)
                    time.sleep(self.min_command_interval)
                self._emit_meta_event("TEST_SEG_END", "long", seg_meta)

        # 停车段
        self._emit_meta_event("TEST_SEG_BEGIN", "long", f"{meta_header};seg=stop")
        t0 = time.monotonic()
        while time.monotonic() - t0 < 1.0 and not self.test_stop_event.is_set():
            self._send_transceiver_command(0.0, 0.0, self.trumpet_active, channel='long', meta='stop')
            time.sleep(self.min_command_interval)
        self._emit_meta_event("TEST_SEG_END", "long", f"{meta_header};seg=stop")
        self._emit_meta_event("TEST_SESSION_END", "long", meta_header)

    def _run_steer_sine_sweep(self, session_id):
        """转向通道：小幅正弦扫频（幅值 5 deg，频率 0.2→2.0 Hz，按段递增）"""
        speed_const = 0.4
        amp_deg = 5.0
        freqs = [0.2, 0.5, 1.0, 1.5, 2.0]  # Hz
        seg_dur = 6.0

        meta_header = f"session={session_id};plan=steer_sine;speed={speed_const};amp={amp_deg}"
        self._emit_meta_event("TEST_SESSION_BEGIN", "steer", meta_header)

        # 提前进入匀速
        self._emit_meta_event("TEST_SEG_BEGIN", "steer", f"{meta_header};seg=hold_speed")
        t0 = time.monotonic()
        while time.monotonic() - t0 < 2.0 and not self.test_stop_event.is_set():
            self._send_transceiver_command(0.0, speed_const, self.trumpet_active, channel='steer', meta='hold_speed')
            time.sleep(self.min_command_interval)
        self._emit_meta_event("TEST_SEG_END", "steer", f"{meta_header};seg=hold_speed")

        for f in freqs:
            seg_meta = f"{meta_header};freq={f}"
            self._emit_meta_event("TEST_SEG_BEGIN", "steer", seg_meta)
            t0 = time.monotonic()
            while time.monotonic() - t0 < seg_dur and not self.test_stop_event.is_set():
                t = time.monotonic() - t0
                deg = amp_deg * math.sin(2*math.pi*f*t)
                self._send_transceiver_command(deg, speed_const, self.trumpet_active, channel='steer', meta=seg_meta)
                time.sleep(self.min_command_interval)
            self._emit_meta_event("TEST_SEG_END", "steer", seg_meta)

        # 停车
        self._emit_meta_event("TEST_SEG_BEGIN", "steer", f"{meta_header};seg=stop")
        t0 = time.monotonic()
        while time.monotonic() - t0 < 1.0 and not self.test_stop_event.is_set():
            self._send_transceiver_command(0.0, 0.0, self.trumpet_active, channel='steer', meta='stop')
            time.sleep(self.min_command_interval)
        self._emit_meta_event("TEST_SEG_END", "steer", f"{meta_header};seg=stop")
        self._emit_meta_event("TEST_SESSION_END", "steer", meta_header)

    # -------------------- 其余原有逻辑保留 --------------------
    def r2_button_detection(self):
        """Auto-detect R2 button code thread"""
        time.sleep(5)
        if not self.r2_button_detected and self.wheel_device:
            self.logger.info("Starting R2 button auto-detection process...")
            self.logger.info("Please press the R2 button on the steering wheel several times in the next 15 seconds")
            start_time = time.monotonic()
            button_counts = {}
            detected = False
            while time.monotonic() - start_time < 15 and not self.stop_event.is_set() and not detected:
                try:
                    event = self.wheel_device.read_one()
                    if event and event.type == ecodes.EV_KEY and event.value == 1:
                        if event.code not in button_counts:
                            button_counts[event.code] = 0
                        button_counts[event.code] += 1
                        self.logger.info(f"Detected button: code={event.code}, press count={button_counts[event.code]}")
                        if 290 <= event.code <= 315 and button_counts[event.code] >= 3:
                            self.logger.info(f"R2 button code identified: {event.code}")
                            with self.mode_lock:
                                old_r2_codes = [code for code, info in self.EVENT_CODE_TO_KEY[ecodes.EV_KEY].items() 
                                                if info.get("name") == "R2"]
                                for code in old_r2_codes:
                                    if code in self.EVENT_CODE_TO_KEY[ecodes.EV_KEY]:
                                        del self.EVENT_CODE_TO_KEY[ecodes.EV_KEY][code]
                                        self.logger.info(f"Removed old R2 mapping: {code}")
                                self.EVENT_CODE_TO_KEY[ecodes.EV_KEY][event.code] = {
                                    "name": "R2", 
                                    "meaning": "TO_WHEEL switch to wheel",
                                    "func": self.switch_to_wheel_mode
                                }
                                self.logger.info(f"Added new R2 mapping: {event.code}")
                                self.r2_button_codes = [event.code]
                                self.r2_button_detected = True
                                detected = True
                                self.logger.info("Testing R2 button function...")
                                prev_mode = self.mode
                                self.switch_to_wheel_mode()
                                if self.mode == self.MODE_WHEEL and prev_mode != self.MODE_WHEEL:
                                    self.logger.info("R2 button function test successful!")
                                else:
                                    self.logger.warning("R2 button function test failed")
                    time.sleep(0.01)
                except Exception as e:
                    self.logger.error(f"R2 button detection error: {e}")
                    time.sleep(0.1)
            if not detected:
                if button_counts:
                    self.logger.info("Unable to auto-identify R2 button, detected buttons:")
                    for code, count in button_counts.items():
                        self.logger.info(f"Button code: {code}, press count: {count}")
                    self.logger.info("Please manually set the correct R2 button code in the code")
                else:
                    self.logger.warning("No button presses detected, please ensure steering wheel is connected properly")
            self.logger.info("R2 button detection process ended")
        elif self.r2_button_detected:
            self.logger.info(f"R2 button already identified, code: {self.r2_button_codes}")
        else:
            self.logger.warning("Steering wheel device not initialized, cannot perform R2 button detection")

    def init_nrf_communication(self):
        """Initialize nRF communication (legacy method - kept for compatibility)"""
        try:
            self.logger.info("Starting legacy nRF communication initialization...")
            current_time = self.get_timestamp()
            packed_payload = struct.pack('<BIffB', self.MSG_TYPE_NRF_INIT, 
                                         current_time, 0.0, 0.0, 0x00)
            checksum = 0
            for byte_val in packed_payload:
                checksum ^= byte_val
            complete_msg = bytes([0x42]) + packed_payload + bytes([checksum])
            hex_msg = " ".join(f"{byte:02X}" for byte in complete_msg)
            self.logger.info(f"Sending legacy nRF init command HEX: {hex_msg} (Type: {self.MSG_TYPE_NRF_INIT})")
            self.ser.write(complete_msg)
            self.ser.flush()
            self.last_command_send_time = time.monotonic()
            self.logger.info("Legacy nRF initialization command sent")
            time.sleep(0.5)
            if self.ser.in_waiting > 0:
                response = self.ser.read(self.ser.in_waiting)
                hex_resp = " ".join(f"{byte:02X}" for byte in response)
                self.logger.info(f"Received legacy nRF init response (raw): {hex_resp}")
            return True
        except Exception as e:
            self.logger.error(f"Error initializing legacy nRF communication: {e}")
            return False

    def check_wheel_status(self):
        """Check steering wheel status thread"""
        self.logger.info("Steering wheel status check thread started")
        while not self.stop_event.is_set():
            if hasattr(self, 'wheel_thread') and self.wheel_thread is not None:
                if not self.wheel_thread.is_alive():
                    self.logger.warning("Steering wheel thread stopped running! Attempting to re-initialize...")
                    self.init_wheel_device()
            else:
                self.logger.warning("Steering wheel thread not initialized or None, attempting to initialize...")
                self.init_wheel_device()
            time.sleep(30)

    def init_wheel_device(self):
        """Initialize steering wheel device"""
        try:
            self.logger.info("Starting steering wheel device initialization...")
            device_path = self.find_wheel_device()
            if device_path:
                try:
                    if self.wheel_device and self.wheel_device.path != device_path:
                        try:
                            self.wheel_device.close()
                        except Exception as e:
                            self.logger.warning(f"Error closing existing wheel device: {e}")
                    if not self.wheel_device or self.wheel_device.path != device_path:
                        self.wheel_device = evdev.InputDevice(device_path)
                        self.logger.info(f"Successfully initialized wheel device: {self.wheel_device.name} ({self.wheel_device.path})")
                    if self.wheel_thread and self.wheel_thread.is_alive():
                        self.logger.info("Old wheel thread still running, new thread will replace its processing logic.")
                    self.wheel_thread = threading.Thread(target=self.wheel_event_listener, daemon=True)
                    self.wheel_thread.start()
                    self.logger.info("Started wheel event listening thread")
                except Exception as e:
                    self.logger.error(f"Error initializing wheel device instance: {e}", exc_info=True)
                    self.wheel_device = None
            else:
                self.logger.warning(f"Cannot find wheel device: {self.WHEEL_DEVICE_NAME}, wheel control will not be enabled")
                self.wheel_device = None
        except Exception as e:
            self.logger.error(f"Error initializing wheel device: {e}", exc_info=True)

    def find_wheel_device(self):
        """Find steering wheel device path"""
        self.logger.info(f"Looking for wheel device: {self.WHEEL_DEVICE_NAME}")
        try:
            devices = evdev.list_devices()
            if not devices:
                self.logger.warning("No input devices found in system (evdev).")
                return None
            for path in devices:
                try:
                    device = evdev.InputDevice(path)
                    if self.WHEEL_DEVICE_NAME.lower() in device.name.lower():
                        self.logger.info(f"Found wheel device: {device.name} ({path})")
                        return path
                    for keyword in self.WHEEL_KEYWORDS:
                        if keyword.lower() in device.name.lower():
                            self.logger.info(f"Found possible wheel device via keyword '{keyword}': {device.name} ({path})")
                            return path
                except Exception:
                    pass
        except Exception as e:
            self.logger.error(f"Error listing evdev input devices: {e}")
        return None

    def wheel_event_listener(self):
        """Steering wheel device event listening thread"""
        self.logger.info("========== Wheel event listening thread started ==========")
        if not self.wheel_device:
            self.logger.error("Wheel device not initialized, event listening thread exiting.")
            return
        
        self.logger.info("Wheel event mapping configuration:")
        for event_type, codes in self.EVENT_CODE_TO_KEY.items():
            event_type_name = "Key(EV_KEY)" if event_type == ecodes.EV_KEY else "Axis(EV_ABS)"
            self.logger.info(f"  Event type: {event_type_name}")
            for code, info in codes.items():
                code_name = ecodes.KEY.get(code, "Unknown key") if event_type == ecodes.EV_KEY else ecodes.ABS.get(code, "Unknown axis")
                func_name = info.get("func").__name__ if "func" in info else "No function"
                self.logger.info(f"    Code {code} ({code_name}): {info['name']} ({info.get('meaning', 'No description')}) -> {func_name}")
        
        try:
            self.logger.info("Device capability detection started...")
            capabilities = self.wheel_device.capabilities(verbose=True)
            for event_type, codes in capabilities.items():
                if event_type == ecodes.EV_ABS:
                    self.logger.info("Detected axis controllers:")
                    for item in codes:
                        if isinstance(item, tuple):
                            code, info = item
                            self.logger.info(f"  Axis code {code} ({ecodes.ABS.get(code, 'Unknown')}): {info}")
                        else:
                            self.logger.info(f"  Axis code: {item}")
                    wheel_mapped = False
                    gas_mapped = False
                    brake_mapped = False
                    g29_mappings = {
                        "wheel": [0],
                        "accelerator": [1, 5, 6],
                        "brake": [2, 4]
                    }
                    available_abs_codes = []
                    for item in codes:
                        if isinstance(item, tuple):
                            available_abs_codes.append(item[0])
                        else:
                            available_abs_codes.append(item)
                    for wheel_code in g29_mappings["wheel"]:
                        if wheel_code in available_abs_codes and not wheel_mapped:
                            if wheel_code in self.EVENT_CODE_TO_KEY[ecodes.EV_ABS]:
                                del self.EVENT_CODE_TO_KEY[ecodes.EV_ABS][wheel_code]
                            self.EVENT_CODE_TO_KEY[ecodes.EV_ABS][wheel_code] = {"name": "wheel", "func": self.map_wheel}
                            self.logger.info(f"Wheel mapped to axis code {wheel_code} ({ecodes.ABS.get(wheel_code, 'Unknown')})")
                            wheel_mapped = True
                    for accel_code in g29_mappings["accelerator"]:
                        if accel_code in available_abs_codes and not gas_mapped:
                            if accel_code in self.EVENT_CODE_TO_KEY[ecodes.EV_ABS]:
                                del self.EVENT_CODE_TO_KEY[ecodes.EV_ABS][accel_code]
                            self.EVENT_CODE_TO_KEY[ecodes.EV_ABS][accel_code] = {"name": "Accelerater", "func": self.map_accelerator}
                            self.logger.info(f"Accelerator mapped to axis code {accel_code} ({ecodes.ABS.get(accel_code, 'Unknown')})")
                            gas_mapped = True
                    for brake_code in g29_mappings["brake"]:
                        if brake_code in available_abs_codes and not brake_mapped:
                            if brake_code in self.EVENT_CODE_TO_KEY[ecodes.EV_ABS]:
                                del self.EVENT_CODE_TO_KEY[ecodes.EV_ABS][brake_code]
                            self.EVENT_CODE_TO_KEY[ecodes.EV_ABS][brake_code] = {"name": "Brake", "func": self.map_brake}
                            self.logger.info(f"Brake mapped to axis code {brake_code} ({ecodes.ABS.get(brake_code, 'Unknown')})")
                            brake_mapped = True
                    if not wheel_mapped or not gas_mapped or not brake_mapped:
                        self.logger.warning("Unable to fully map control axes, using generic mapping")
                        for axis_code in available_abs_codes:
                            if axis_code not in self.EVENT_CODE_TO_KEY[ecodes.EV_ABS]:
                                if axis_code == 0:
                                    self.EVENT_CODE_TO_KEY[ecodes.EV_ABS][axis_code] = {"name": "wheel", "func": self.map_wheel}
                                    self.logger.info(f"Generic mapping: X-axis(0) -> wheel")
                                elif axis_code in [2, 4]:
                                    self.EVENT_CODE_TO_KEY[ecodes.EV_ABS][axis_code] = {"name": "Brake", "func": self.map_brake}
                                    self.logger.info(f"Generic mapping: axis{axis_code} -> brake")
                                elif axis_code in [1, 5, 6]:
                                    self.EVENT_CODE_TO_KEY[ecodes.EV_ABS][axis_code] = {"name": "Accelerater", "func": self.map_accelerator}
                                    self.logger.info(f"Generic mapping: axis{axis_code} -> accelerator")
            self.logger.info("Final axis mapping:")
            for axis_code, info in self.EVENT_CODE_TO_KEY[ecodes.EV_ABS].items():
                self.logger.info(f"  Axis code {axis_code} -> {info['name']}")
            self.logger.info("Starting wheel event reading")
            last_debug_time = time.monotonic()
            for event in self.wheel_device.read_loop():
                if self.stop_event.is_set():
                    self.logger.info("Received stop signal, wheel event listening thread exiting")
                    break
                current_time = time.monotonic()
                if current_time - last_debug_time > 30:
                    self.logger.debug("Wheel event listening thread is running...")
                    last_debug_time = current_time
                if event.type == ecodes.EV_ABS:
                    self.logger.debug(f"Axis event: code={event.code}, value={event.value}")
                    if event.code in self.EVENT_CODE_TO_KEY[ecodes.EV_ABS]:
                        control = self.EVENT_CODE_TO_KEY[ecodes.EV_ABS][event.code]
                        with self.wheel_lock:
                            if self.wheel_values.get(control["name"]) != event.value:
                                self.wheel_values[control["name"]] = event.value
                                mapped_value = 0
                                if "func" in control:
                                    mapped_value = control["func"](event.value)
                                if control["name"] == "wheel":
                                    self.logger.debug(f"Wheel update: raw={event.value}, mapped={mapped_value:.2f}deg")
                                elif control["name"] == "Accelerater":
                                    if mapped_value > 0.05:
                                        self.logger.debug(f"Accelerator update: raw={event.value}, mapped={mapped_value:.2f}")
                                elif control["name"] == "Brake":
                                    if mapped_value > 0.05:
                                        self.logger.debug(f"Brake update: raw={event.value}, mapped={mapped_value:.2f}")
                    else:
                        self.logger.debug(f"Unmapped axis: code={event.code}, value={event.value}")
                elif event.type == ecodes.EV_KEY:
                    if event.value == 1:
                        self.logger.debug(f"Button pressed: code={event.code}")
                        if event.code in self.EVENT_CODE_TO_KEY[ecodes.EV_KEY]:
                            control = self.EVENT_CODE_TO_KEY[ecodes.EV_KEY][event.code]
                            message = f"Button {control['name']} ({control.get('meaning', '')}) pressed"
                            if self.mode == self.MODE_WHEEL and "ENTER" not in control["name"]:
                                self.logger.debug(message)
                            else:
                                self.logger.info(message)
                            if "func" in control:
                                if "ENTER" in control["name"]:
                                    self.logger.info(f"Detected horn button press: {control['name']}, code={event.code}")
                                control["func"]()
                        else:
                            self.logger.debug(f"Unmapped button: code={event.code}")
                    elif event.value == 0:
                        if event.code in self.EVENT_CODE_TO_KEY[ecodes.EV_KEY]:
                            control = self.EVENT_CODE_TO_KEY[ecodes.EV_KEY][event.code]
                            if "ENTER" in control["name"]:
                                self.logger.info(f"Detected horn button release: {control['name']}, code={event.code}")
                                self.release_trumpet()
                if self.mode == self.MODE_WHEEL:
                    pass
        except OSError as e:
            self.logger.error(f"Wheel event listening thread read error (device may be disconnected): {e}")
            self.wheel_device = None
        except Exception as e:
            self.logger.error(f"Wheel event listening thread unknown error: {e}", exc_info=True)
        finally:
            self.logger.info("Wheel event listening thread ended")

    def handle_enter_button(self):
        """Handle Enter button press event"""
        self.logger.info("ENTER button pressed - activating horn")
        with self.wheel_lock:
            self.trumpet_active = True
        current_speed = 0.0
        current_steering_angle = 0.0
        with self.wheel_lock:
            if self.mode == self.MODE_WHEEL:
                wheel_raw = self.wheel_values.get('wheel', 33000) 
                accel_raw = self.wheel_values.get('Accelerater', 255)
                brake_raw = self.wheel_values.get('Brake', 255) 
                current_steering_angle = self.map_wheel(wheel_raw)
                accel_mapped = self.map_accelerator(accel_raw)
                brake_mapped = self.map_brake(brake_raw)
                if brake_mapped > 0.05:
                    current_speed = -brake_mapped * 1.0
                elif accel_mapped > 0.05:
                    current_speed = accel_mapped * 1.8
                current_speed *= self.gear_direction
            else:
                current_steering_angle = self.steering_angle_deg
                current_speed = self.speed
        self.send_command_with_trumpet(current_steering_angle, current_speed, True, force_send=True)

    def release_trumpet(self):
        """Release horn"""
        self.logger.info("Horn button released - turning off horn")
        with self.wheel_lock:
            self.trumpet_active = False
        current_speed = 0.0
        current_steering_angle = 0.0
        with self.wheel_lock:
            if self.mode == self.MODE_WHEEL:
                wheel_raw = self.wheel_values.get('wheel', 33000) 
                accel_raw = self.wheel_values.get('Accelerater', 255)
                brake_raw = self.wheel_values.get('Brake', 255) 
                current_steering_angle = self.map_wheel(wheel_raw)
                accel_mapped = self.map_accelerator(accel_raw)
                brake_mapped = self.map_brake(brake_raw)
                if brake_mapped > 0.05:
                    current_speed = -brake_mapped * 1.0
                elif accel_mapped > 0.05:
                    current_speed = accel_mapped * 1.8
                current_speed *= self.gear_direction
            else:
                current_steering_angle = self.steering_angle_deg
                current_speed = self.speed
        self.send_command_with_trumpet(current_steering_angle, current_speed, False, force_send=True)

    def send_command_with_trumpet(self, steering_angle_deg, speed, trumpet_active, force_send=False):
        """Send control command with horn status, including rate limiting"""
        return self._send_transceiver_command(steering_angle_deg, speed, trumpet_active, force_send)

    def update_wheel_control(self, force_send=False):
        """Update control values based on wheel and pedal positions"""
        if self.mode != self.MODE_WHEEL:
            return
        with self.wheel_lock:
            wheel_raw = self.wheel_values.get('wheel', 33000) 
            accel_raw = self.wheel_values.get('Accelerater', 255)
            brake_raw = self.wheel_values.get('Brake', 255) 
            self.logger.debug(f"Current wheel raw values - wheel:{wheel_raw}, accelerator:{accel_raw}, brake:{brake_raw}")
            current_steering_angle = -self.map_wheel(wheel_raw)
            accel_mapped = self.map_accelerator(accel_raw)
            brake_mapped = self.map_brake(brake_raw)
            current_speed = 0.0
            if brake_mapped > 0.05:
                current_speed = -brake_mapped * 1.0
                if brake_mapped > 0.1 and time.monotonic() - self.last_wheel_status_log > 1.0:
                    self.logger.debug(f"Brake pedal: raw={brake_raw}, mapped={brake_mapped:.2f}")
                    self.last_wheel_status_log = time.monotonic()
            elif accel_mapped > 0.05:
                current_speed = accel_mapped * 1.8
                if accel_mapped > 0.1 and time.monotonic() - self.last_wheel_status_log > 1.0:
                    self.logger.debug(f"Accelerator pedal: raw={accel_raw}, mapped={accel_mapped:.2f}")
                    self.last_wheel_status_log = time.monotonic()
            current_speed *= self.gear_direction
            current_speed = round(max(-1.8, min(1.8, current_speed)), 3)
            current_steering_angle = round(current_steering_angle, 3)
        self.steering_angle_deg = current_steering_angle
        self.speed = current_speed
        value_changed = (self.last_sent_commands['speed'] != current_speed or 
                         self.last_sent_commands['steering_angle_deg'] != current_steering_angle)
        if value_changed or force_send:
            if value_changed:
                log_message = f"Wheel control update: angle={current_steering_angle}deg, speed={current_speed}m/s, gear={self.gear_direction}, horn={'on' if self.trumpet_active else 'off'}"
                self.logger.info(log_message)
            self._send_transceiver_command(current_steering_angle, current_speed, self.trumpet_active, force_send)

    def map_wheel(self, value): 
        """Map wheel value from evdev range to angle range"""
        normalized_pos = (value - 32767.0) / 32768.0 
        normalized_pos = max(-1.0, min(1.0, normalized_pos))
        steering_angle = normalized_pos * 25.0
        self.logger.debug(f"Wheel mapping: raw={value}, normalized={normalized_pos:.3f}, mapped_angle={steering_angle:.2f}deg")
        return steering_angle

    def map_brake(self, value): 
        """Map brake value to 0-1 range with appropriate non-linearity"""
        normalized = (255.0 - value) / 255.0
        mapped_value = max(0.0, min(1.0, normalized))
        result = mapped_value ** 1.5
        if mapped_value > 0.05:
            self.logger.debug(f"Brake mapping: raw={value}, normalized={normalized:.3f}, mapped={result:.3f}")
        return result

    def map_accelerator(self, value): 
        """Map accelerator value to 0-1 range with appropriate non-linearity"""
        normalized = (255.0 - value) / 255.0
        mapped_value = max(0.0, min(1.0, normalized))
        result = mapped_value ** 1.5
        if mapped_value > 0.05:
            self.logger.debug(f"Accelerator mapping: raw={value}, normalized={normalized:.3f}, mapped={result:.3f}")
        return result

    def set_forward_gear(self):
        """Set forward gear"""
        self.logger.info("Switching to forward gear")
        self.gear_direction = -1

    def set_reverse_gear(self):
        """Set reverse gear"""
        self.logger.info("Switching to reverse gear")
        self.gear_direction = 1

    def switch_to_wheel_mode(self):
        """Switch to wheel control mode"""
        with self.mode_lock:
            if self.mode == self.MODE_WHEEL: 
                return
            prev_mode = self.mode
            self.mode = self.MODE_WHEEL
            self.logger.info(f"Switched to WHEEL control mode (from {prev_mode})")
            self.handle_enter_button()  
            self.send_stop_command(force_send=True)
            self.last_sent_commands.update({'speed': None, 'steering_angle_deg': None})
            self.gear_direction = 0
            self.release_trumpet()
            self.update_wheel_control(force_send=True)

    def switch_to_auto_mode(self):
        """Switch to auto control mode"""
        with self.mode_lock:
            if self.mode == self.MODE_AUTO: 
                return
            prev_mode = self.mode
            self.mode = self.MODE_AUTO
            self.logger.info(f"Switched to AUTO control mode (from {prev_mode})")
            self.send_stop_command(force_send=True)
            self.last_sent_commands.update({'speed': None, 'steering_angle_deg': None})

    def keyboard_input_listener(self):
        """Keyboard input listening thread"""
        self.logger.debug("Keyboard input listening thread started")
        listener = keyboard.Listener(on_press=self.on_press, on_release=self.on_release)
        listener.start()
        self.logger.info("Keyboard listener started. Press ESC to exit. F1 to stop test, F2/F3/F4 to start tests.")
        self.stop_event.wait()
        listener.stop()
        self.logger.info("Keyboard listener stopped.")

    def on_press(self, key):
        if self.stop_event.is_set(): 
            return
        try:
            key_char = getattr(key, 'char', None)
            if key == keyboard.Key.space:
                self.logger.info("Space key pressed - sending stop command")
                self.send_stop_command(force_send=True)
                with self.cmd_lock:
                    self.speed = 0.0
                    self.steering_angle_deg = 0.0
            elif key == keyboard.Key.f1:
                self.logger.info("F1: Stop open-loop test")
                self.stop_open_loop_test()
            elif key == keyboard.Key.f2:
                self.logger.info("F2: Start open-loop STEER test sequence")
                self.start_open_loop_test(channel='steer')
            elif key == keyboard.Key.f3:
                self.logger.info("F3: Start open-loop LONG test sequence")
                self.start_open_loop_test(channel='long')
            elif key == keyboard.Key.f4:
                self.logger.info("F4: Start open-loop SINE SWEEP (steer)")
                self.start_open_loop_test(channel='sine')
            elif key == keyboard.Key.f5:
                self.logger.info("F5: Manual trigger time sync...")
                self.sync_attempts = 0
                self.sync_failed = False
                self.sync_failure_count = 0
                self.sync_time()
            elif key == keyboard.Key.f6:
                self.logger.info("F6: Manual trigger nRF initialization...")
                self.init_nrf_communication()
            elif key == keyboard.Key.f7: 
                self.logger.info("F7: Manual switch to wheel mode")
                self.switch_to_wheel_mode()
            elif key == keyboard.Key.f8: 
                self.logger.info("F8: Manual switch to auto mode")
                self.switch_to_auto_mode()
            elif key == keyboard.Key.f9:
                self.logger.info("F9: Simulate R2 button, switch to wheel mode")
                self.switch_to_wheel_mode()
            elif key == keyboard.Key.f10:
                self.logger.info("F10: Simulate horn button, activate horn")
                self.handle_enter_button()
            elif key == keyboard.Key.f11:
                self.logger.info("F11: Release horn")
                self.release_trumpet()
            elif key == keyboard.Key.f12:
                self.logger.info("F12: Output current wheel control values and axis mapping")
                with self.wheel_lock:
                    self.logger.info(f"Wheel values: {self.wheel_values}")
                    self.logger.info(f"Current speed: {self.speed}, steering angle: {self.steering_angle_deg}, horn: {self.trumpet_active}")
                    self.logger.info("Axis mapping:")
                    for axis_code, info in self.EVENT_CODE_TO_KEY[ecodes.EV_ABS].items():
                        self.logger.info(f"  Axis code {axis_code} -> {info['name']}")
                # 输出透传统计信息
                stats = self.transceiver_monitor.get_stats_and_clear()
                self.logger.info(f"Transceiver stats: sent={stats['total_sent']}, success={stats['total_success']}, failed={stats['total_failed']}")
            elif key_char:
                self.key_state.add(key_char.lower())
                if key_char.lower() == 'm': 
                    self.toggle_mode()
        except Exception as e:
            self.logger.error(f"Error handling key press event: {e}")

    def on_release(self, key):
        if self.stop_event.is_set(): 
            return
        try:
            key_char = getattr(key, 'char', None)
            if key_char:
                self.key_state.discard(key_char.lower())
            if key == keyboard.Key.esc:
                self.logger.info("ESC key pressed - program preparing to exit...")
                # 退出前若测试在跑，先停
                self.stop_open_loop_test()
                self.stop_event.set()
                rclpy.shutdown()
        except Exception as e:
            self.logger.error(f"Error handling key release event: {e}")

    def toggle_mode(self):
        """Switch control mode"""
        with self.mode_lock:
            prev_mode = self.mode
            if self.mode == self.MODE_AUTO:
                self.mode = self.MODE_MANUAL
                self.logger.info(f"Switched to MANUAL mode (keyboard control) (from {prev_mode})")
            elif self.mode == self.MODE_MANUAL:
                self.mode = self.MODE_AUTO
                self.logger.info(f"Switched to AUTO mode (Autoware control) (from {prev_mode})")
            else:
                self.mode = self.MODE_AUTO 
                self.logger.info(f"Switched to AUTO mode (Autoware control) (from {prev_mode})")
            self.send_stop_command(force_send=True)
            self.last_sent_commands.update({'speed': None, 'steering_angle_deg': None})
            with self.cmd_lock:
                self.speed = 0.0
                self.steering_angle_deg = 0.0

    def periodic_time_sync(self):
        """Periodic time sync thread"""
        while not self.stop_event.is_set():
            if self.sync_failed:
                self.logger.error("Too many time sync failures, performing safety stop and switching to manual mode")
                self.safety_stop_and_switch_to_manual()
                self.sync_failed = False
                self.sync_attempts = 0
                self.sync_failure_count = 0
                self.stop_event.wait(5.0)
            else:
                self.sync_time()
            self.stop_event.wait(10.0)

    def safety_stop_and_switch_to_manual(self):
        """Safety stop and switch to manual mode"""
        self.logger.warning("Performing safety stop and switching to manual mode")
        self.send_stop_command(force_send=True)
        with self.mode_lock:
            if self.mode != self.MODE_MANUAL:
                self.mode = self.MODE_MANUAL
                self.logger.info("Automatically switched to MANUAL mode due to time sync failure")
                with self.cmd_lock:
                    self.speed = 0.0
                    self.steering_angle_deg = 0.0
                self.last_sent_commands.update({'speed': None, 'steering_angle_deg': None})
        self.log_timing_event("SAFETY_STOP_SYNC_FAIL", self.get_timestamp(), 0, 0, 0, 0)

    def get_timestamp(self):
        """Get relative timestamp (milliseconds)"""
        return int(time.time() * 1000) - self.time_base

    def log_timing_event(self, event_type, pc_time, arduino_time, delay_ms, 
                         steering_angle=0.0, speed=0.0, mapped_steering=0.0, mapped_speed=0.0, reason=""):
        """Log timestamp event to log file"""
        if hasattr(self, 'enhanced_timing_logger'):
            self.enhanced_timing_logger.log_timing_event(
                event_type, pc_time, arduino_time, delay_ms, 
                steering_angle, speed, mapped_steering, mapped_speed, reason
            )

    def sync_time(self):
        """Sync time with Arduino (unified frame: [hdr][len][payload][chk])"""
        if self.stop_event.is_set(): 
            return
        with self.time_sync_lock:
            if self.sync_attempts >= self.sync_max_attempts:
                self.logger.warning(f"Reached maximum sync attempts ({self.sync_attempts}), temporarily giving up sync.")
                self.sync_failed = True
                return

            self.sync_attempts += 1
            current_time_ms = self.get_timestamp()
            # Build frame: [0x43][0x04][pc_time_ms(4)][chk]
            hdr = self.TIME_SYNC_HEADER
            payload = struct.pack('<I', current_time_ms)
            plen = len(payload)
            chk = (hdr ^ plen) ^ self._calculate_xor_checksum(payload)
            frame = struct.pack('<BB', hdr, plen) + payload + struct.pack('<B', chk)
            try:
                self.ser.write(frame)
                self.ser.flush()
                self.logger.info(f"Sent time sync request: PC time={current_time_ms} ms (attempt {self.sync_attempts}/{self.sync_max_attempts})")
                self.log_timing_event("SYNC_REQUEST_SENT", current_time_ms, 0, 0)
                self.last_sync_time = current_time_ms
                self.command_timestamps['sync_request_sent_at'] = time.monotonic()
            except Exception as e:
                self.logger.error(f"Error sending time sync request: {e}")

    def handle_sync_timeout(self):
        """Handle sync timeout"""
        with self.time_sync_lock:
            if self.sync_attempts >= self.sync_max_attempts:
                self.logger.error(f"Time sync timeout, attempts: {self.sync_attempts}/{self.sync_max_attempts}")
                self.sync_failed = True
                self.log_timing_event("SYNC_TIMEOUT", self.last_sync_time, 0, 0, reason="Max attempts reached")

    def calculate_checksum_with_timestamp(self, msg_type, timestamp, steering_tire_angle, speed):
        """Calculate checksum with timestamp"""
        data = struct.pack('<BIff', msg_type, timestamp, steering_tire_angle, speed)
        checksum = 0
        for byte_val in data:
            checksum ^= byte_val
        return checksum

    def listener_callback(self, msg: AckermannControlCommand):
        """Autoware control command callback handler（仅 AUTO 模式下有效）"""
        with self.mode_lock:
            if self.mode != self.MODE_AUTO:
                return

        steering_tire_angle_deg = round(math.degrees(msg.lateral.steering_tire_angle), 3)
        current_speed = round(msg.longitudinal.speed, 3)

        significant_change = (abs(steering_tire_angle_deg - self.pre_steering_tire_angle) > ANG_THRESHLOD or
                              abs(current_speed - self.pre_speed) > SPEED_THRESHOLD)
        repeated_command = (self.last_sent_commands['speed'] == current_speed and
                            self.last_sent_commands['steering_angle_deg'] == steering_tire_angle_deg)

        if significant_change and not repeated_command:
            self.logger.info(f'Autoware CMD change: angle={steering_tire_angle_deg:.2f} (old:{self.pre_steering_tire_angle:.2f}), '
                             f'speed={current_speed:.2f} (old:{self.pre_speed:.2f})')
            self.pre_steering_tire_angle = steering_tire_angle_deg
            self.pre_speed = current_speed
            self.steering_angle_deg = steering_tire_angle_deg
            self.speed = current_speed
            if self.v2r_params['mode'] != 'none':
                self._enqueue_v2r_cmd(steering_tire_angle_deg, current_speed)
            else:
                self._send_transceiver_command(steering_tire_angle_deg, current_speed, self.trumpet_active)

    def send_command(self, steering_angle_deg, speed, force_send=False):
        """Unified command sending function with rate limiting (now uses transceiver)"""
        return self._send_transceiver_command(steering_angle_deg, speed, self.trumpet_active, force_send)
            
    def send_stop_command(self, force_send=False):
        """Send stop command: speed=0, steering_angle=0"""
        self.logger.warning("Triggering stop command")
        stopped = self.send_command(0.0, 0.0, force_send=force_send)
        if stopped:
            with self.cmd_lock:
                self.pre_steering_tire_angle = 0.0
                self.pre_speed = 0.0
                self.steering_angle_deg = 0.0
                self.speed = 0.0

    def read_from_serial(self):
        """Serial reading thread"""
        self.logger.debug("Serial reading thread started")
        buffer = bytearray()
        while not self.stop_event.is_set() and self.ser and self.ser.is_open:
            try:
                if self.ser.in_waiting > 0:
                    data_chunk = self.ser.read(self.ser.in_waiting)
                    buffer.extend(data_chunk)

                while True:
                    processed_packet = False
                    if not buffer: 
                        break

                    header_byte = buffer[0]

                    # 透传响应 [0x71][len][payload][chk]
                    if header_byte == self.ARDUINO_TO_PC_RES:
                        if len(buffer) < 2: break
                        plen = buffer[1]
                        if len(buffer) < 2 + plen + 1: break
                        frame = buffer[:2 + plen + 1]
                        buffer = buffer[2 + plen + 1:]
                        hdr, plen_check, payload, chk_received = frame[0], frame[1], frame[2:2+plen], frame[2+plen]
                        chk_final = (hdr ^ plen_check) ^ self._calculate_xor_checksum(payload)
                        if chk_final == chk_received:
                            self._handle_transceiver_response(payload)
                        else:
                            self.logger.error(f"接收到校验和错误的透传帧！载荷: {payload.hex()}")
                        processed_packet = True

                    # 旧协议保留（0x42）
                    elif header_byte == 0x42:
                        if len(buffer) >= 11:
                            packet = buffer[:11]
                            self.data_queue.put(bytes(packet))
                            buffer = buffer[11:]
                            processed_packet = True
                        else:
                            break

                    # 时间同步 [0x43][len][payload][chk]
                    elif header_byte == self.TIME_SYNC_HEADER:
                        if len(buffer) < 2: break
                        plen = buffer[1]
                        total_len = 2 + plen + 1
                        if len(buffer) < total_len: break
                        frame = buffer[:total_len]
                        buffer = buffer[total_len:]
                        hdr, plen_check = frame[0], frame[1]
                        payload, chk_received = frame[2:2+plen_check], frame[2+plen_check]
                        chk_calc = (hdr ^ plen_check) ^ self._calculate_xor_checksum(payload)
                        if chk_calc != chk_received:
                            self.logger.warning(f"Time sync frame checksum mismatch. hdr=0x{hdr:02X}, plen={plen_check}, "
                                                f"calc=0x{chk_calc:02X}, recv=0x{chk_received:02X}")
                            processed_packet = True
                            continue
                        if plen_check != 8:
                            self.logger.warning(f"Unexpected TIME_SYNC payload length={plen_check}, raw={payload.hex()}")
                            processed_packet = True
                            continue
                        pc_time_echo, arduino_time_ack = struct.unpack('<II', payload)
                        # 桥接成旧接口 11 字节
                        fake = bytearray(11)
                        fake[0] = self.TIME_SYNC_HEADER
                        fake[1] = 0x01  # sync_type=ACK
                        fake[2:6] = struct.pack('<I', pc_time_echo)
                        fake[6:10] = struct.pack('<I', arduino_time_ack)
                        chk10 = 0
                        for i in range(10):
                            chk10 ^= fake[i]
                        fake[10] = chk10
                        self.process_time_sync_response(bytes(fake))
                        processed_packet = True

                    # ACK [0x44][len][payload][chk]（可选）
                    elif header_byte == self.ACK_HEADER:
                        if len(buffer) < 2: break
                        plen = buffer[1]
                        total_len = 2 + plen + 1
                        if len(buffer) < total_len: break
                        frame = buffer[:total_len]
                        buffer = buffer[total_len:]
                        hdr, plen_check = frame[0], frame[1]
                        payload, chk_received = frame[2:2+plen_check], frame[2+plen_check]
                        chk_calc = (hdr ^ plen_check) ^ self._calculate_xor_checksum(payload)
                        if chk_calc != chk_received:
                            self.logger.warning(f"ACK frame checksum mismatch. calc=0x{chk_calc:02X}, recv=0x{chk_received:02X}")
                            processed_packet = True
                            continue
                        if plen_check != 8:
                            self.logger.warning(f"Unexpected ACK payload length={plen_check}, raw={payload.hex()}")
                            processed_packet = True
                            continue
                        ack_type = payload[0]
                        pc_echo = struct.unpack('<I', payload[2:6])[0]
                        ard_ms_16 = struct.unpack('<H', payload[6:8])[0]
                        ard_ms_32 = ard_ms_16
                        # 桥接成旧接口 11 字节
                        fake = bytearray(11)
                        fake[0] = self.ACK_HEADER
                        fake[1] = ack_type
                        fake[2:6] = struct.pack('<I', pc_echo)
                        fake[6:10] = struct.pack('<I', ard_ms_32)
                        chk10 = 0
                        for i in range(10):
                            chk10 ^= fake[i]
                        fake[10] = chk10
                        self.process_ack_response(bytes(fake))
                        processed_packet = True

                    elif header_byte == self.SYNC_FAILURE_HEADER:
                        if len(buffer) >= 7:
                            packet = buffer[:7]
                            self.process_sync_failure_response(bytes(packet))
                            buffer = buffer[7:]
                            processed_packet = True
                        else: 
                            break

                    elif header_byte == self.DECODING_STATUS_HEADER:
                        if len(buffer) >= 16:
                            packet = buffer[:16]
                            self.process_decoding_status(bytes(packet))
                            buffer = buffer[16:]
                            processed_packet = True
                        else: 
                            break
                    
                    else:
                        self.logger.warning(f"Serial received unknown packet header: 0x{header_byte:02X}. Discarding byte. Buffer: {buffer.hex(' ')}")
                        buffer = buffer[1:]
                        processed_packet = True

                    if not processed_packet:
                        break
            
            except serial.SerialException as se:
                self.logger.error(f"Serial read error: {se}. Thread exiting.")
                self.stop_event.set()
                break
            except Exception as e:
                self.logger.error(f"Unknown error reading serial: {e}", exc_info=True)
                self.stop_event.wait(0.01)
            
            if not self.ser or not self.ser.is_open:
                self.logger.info("Serial port closed, reading thread exiting.")
                break
            self.stop_event.wait(0.005)

        self.logger.info("Serial reading thread terminated.")

    def process_decoding_status(self, data: bytes):
        """Process decoding status information"""
        try:
            if len(data) != 16 or data[0] != self.DECODING_STATUS_HEADER or data[15] != 0xAA:
                self.logger.warning(f"Decoding status data format error: length={len(data)}, header=0x{data[0]:02X}, end=0x{data[15]:02X}")
                return
            checksum = 0
            for i in range(1, 14): 
                checksum ^= data[i]
            if checksum != data[14]:
                self.logger.warning(f"Decoding status message checksum incorrect: calculated=0x{checksum:02X}, received=0x{data[14]:02X}")
                return
            status_flag = data[1]
            orig_steering = struct.unpack('<f', data[2:6])[0]
            orig_speed = struct.unpack('<f', data[6:10])[0]
            mapped_steering = data[10]
            mapped_speed = data[11]
            trumpet_status = data[12]
            log_message = f"Decoding status: Orig(S:{orig_steering:.2f}, V:{orig_speed:.2f}), " + \
                          f"Mapped(S:{mapped_steering}, V:{mapped_speed}), Trumpet:{trumpet_status}, Flag:{status_flag}"
            if self.mode == self.MODE_WHEEL:
                self.logger.debug(log_message)
            else:
                self.logger.info(log_message)
            self.log_timing_event("DECODING_STATUS_RECV", 0, 0, 0, orig_steering, orig_speed, 
                                  mapped_steering, mapped_speed, f"Flag:{status_flag}")
        except Exception as e:
            self.logger.error(f"Failed to parse decoding status response: {e}")

    def process_sync_failure_response(self, data: bytes):
        """Process sync failure response"""
        try:
            if len(data) != 7 or data[0] != self.SYNC_FAILURE_HEADER:
                self.logger.warning(f"Sync failure response data format error: length={len(data)}, header=0x{data[0]:02X}")
                return
            checksum = 0
            for i in range(0, 6): 
                checksum ^= data[i]
            if checksum != data[6]:
                self.logger.warning(f"Sync failure response checksum incorrect: calculated=0x{checksum:02X}, received=0x{data[6]:02X}")
                return
            failure_reason = data[1]
            arduino_time = struct.unpack('<I', data[2:6])[0]
            reason_text = {0x01: "timeout", 0x02: "buffer full"}.get(failure_reason, "unknown")
            self.logger.error(f"Arduino reported time sync failure - reason: {reason_text} (0x{failure_reason:02X}), Arduino time: {arduino_time} ms")
            with self.time_sync_lock:
                self.sync_failure_count += 1
                if self.sync_failure_count >= self.max_sync_failures:
                    self.logger.critical(f"Multiple sync failures detected ({self.sync_failure_count}). Activating emergency safety procedures.")
                    self.sync_failed = True
            self.log_timing_event("SYNC_FAIL_ARD_RECV", self.get_timestamp(), arduino_time, 0, reason=reason_text)
        except Exception as e:
            self.logger.error(f"Error parsing sync failure response: {e}")

    def process_time_sync_response(self, data: bytes):
        """Process time sync response"""
        try:
            if len(data) != 11 or data[0] != self.TIME_SYNC_HEADER:
                self.logger.warning(f"Time sync response data format error: length={len(data)}, header=0x{data[0]:02X}")
                return
            checksum = 0
            for i in range(0, 10): 
                checksum ^= data[i]
            if checksum != data[10]:
                self.logger.warning(f"Time sync response checksum incorrect: calculated=0x{checksum:02X}, received=0x{data[10]:02X}")
                return
            sync_type = data[1]
            pc_time_echo = struct.unpack('<I', data[2:6])[0]
            arduino_time_ack = struct.unpack('<I', data[6:10])[0]
            if sync_type == 0x01:
                with self.time_sync_lock:
                    self.time_synced = True
                    self.pc_arduino_offset = pc_time_echo - arduino_time_ack 
                    self.sync_attempts = 0
                    self.sync_failed = False
                    self.sync_failure_count = 0
                rtt_ms = (time.monotonic() - self.command_timestamps.get('sync_request_sent_at', time.monotonic())) * 1000
                self.logger.info(f"Time sync successful - PC time echo: {pc_time_echo}, Arduino ack time: {arduino_time_ack}, estimated offset: {self.pc_arduino_offset} ms, RTT: {rtt_ms:.2f} ms")
                self.log_timing_event("SYNC_ACK_RECV", pc_time_echo, arduino_time_ack, rtt_ms)
            else:
                self.logger.warning(f"Received unknown time sync response type: 0x{sync_type:02X}")
        except Exception as e:
            self.logger.error(f"Failed to parse time sync response: {e}")

    def process_ack_response(self, data: bytes):
        """Process ACK response"""
        try:
            if len(data) != 11 or data[0] != self.ACK_HEADER:
                self.logger.warning(f"ACK response data format error: length={len(data)}, header=0x{data[0]:02X}")
                return
            checksum = 0
            for i in range(0, 10): 
                checksum ^= data[i]
            if checksum != data[10]:
                self.logger.warning(f"ACK response checksum incorrect: calculated=0x{checksum:02X}, received=0x{data[10]:02X}")
                return
            ack_type = data[1]
            pc_timestamp_echo = struct.unpack('<I', data[2:6])[0]
            arduino_time_ack = struct.unpack('<I', data[6:10])[0]
            current_pc_relative_time = self.get_timestamp()
            processing_delay = current_pc_relative_time - pc_timestamp_echo
            ack_type_str = {self.ACK_RECEIVED: "CMD_RECV_BY_ARD", self.ACK_SENT: "CMD_SENT_BY_NRF"}.get(ack_type, "Unknown ACK")
            log_message = f"{ack_type_str} confirmation - PC command timestamp: {pc_timestamp_echo}, Arduino ack time: {arduino_time_ack}, total delay estimate: {processing_delay} ms"
            if self.mode == self.MODE_WHEEL:
                self.logger.debug(log_message)
            else:
                self.logger.info(log_message)
            self.log_timing_event(ack_type_str, pc_timestamp_echo, arduino_time_ack, processing_delay)
        except Exception as e:
            self.logger.error(f"Failed to parse ACK response: {e}")

    def process_serial_data(self):
        """Process data queue from serial reading (legacy method - kept for compatibility)"""
        self.logger.debug("Data processing thread started")

    def main_loop(self):
        """Main control loop thread"""
        self.logger.debug("Main control loop thread started")
        wheel_control_interval = 1.0 / 25.0
        last_wheel_control_time = time.monotonic()
        manual_control_interval = self.min_command_interval
        last_manual_control_time = time.monotonic()

        while not self.stop_event.is_set() and rclpy.ok():
            current_monotonic_time = time.monotonic()
            current_mode = self.mode
            if current_mode == self.MODE_MANUAL:
                # 手动模式下，这里允许键盘保持/微调，但 valid 测试主要由 open-loop 线程驱动
                if current_monotonic_time - last_manual_control_time >= manual_control_interval:
                    # 如果没有 open-loop 在跑，允许键盘控制（可按需简化/禁用）
                    last_manual_control_time = current_monotonic_time
            elif current_mode == self.MODE_WHEEL:
                if current_monotonic_time - last_wheel_control_time >= wheel_control_interval:
                    with self.wheel_lock:
                        self.logger.debug(f"Wheel control values: wheel={self.wheel_values.get('wheel', 0)}, " +
                                          f"Accelerator={self.wheel_values.get('Accelerater', 0)}, " +
                                          f"Brake={self.wheel_values.get('Brake', 0)}")
                    self.update_wheel_control(force_send=True)
                    last_wheel_control_time = current_monotonic_time
            self.stop_event.wait(0.005)
        self.logger.info("Main control loop thread terminated.")

    def stop_and_exit(self):
        """Stop all threads and cleanup resources"""
        if hasattr(self, 'stop_event') and not self.stop_event.is_set():
            self.logger.info("Stopping node and cleaning up resources...")
            # 若测试在跑，先停
            self.stop_open_loop_test()
            self.stop_event.set()

            if hasattr(self, 'ser') and self.ser and self.ser.is_open:
                try:
                    self.logger.info("Sending final stop command...")
                    self.send_stop_command(force_send=True)
                    time.sleep(0.1)
                except Exception as e:
                    self.logger.warning(f"Error sending final stop command: {e}")
            
            thread_timeout = 1.0
            threads_to_join = [
                getattr(self, 'keyboard_thread', None),
                getattr(self, 'main_loop_thread', None),
                getattr(self, 'read_thread', None),
                getattr(self, 'process_thread', None),
                getattr(self, 'sync_time_thread', None),
                getattr(self, 'wheel_status_thread', None),
                getattr(self, 'wheel_thread', None),
                getattr(self, 'r2_detect_thread', None),
                getattr(self, 'v2r_scheduler_thread', None),
                getattr(self, 'transceiver_stats_thread', None),
                getattr(self, 'open_loop_test_thread', None)
            ]

            for thread in threads_to_join:
                if thread and thread.is_alive():
                    self.logger.debug(f"Waiting for thread {getattr(thread, 'name', 'T')} to terminate...")
                    thread.join(timeout=thread_timeout)
                    if thread.is_alive():
                        self.logger.warning(f"Thread termination timeout.")

            if hasattr(self, 'wheel_device') and self.wheel_device:
                try: 
                    self.wheel_device.close()
                    self.logger.info("Wheel device closed")
                except: 
                    pass
            
            if hasattr(self, 'ser') and self.ser and self.ser.is_open:
                try: 
                    self.ser.close()
                    self.logger.info(f"Serial port {self.ser.portstr} closed")
                except: 
                    pass

            # 输出最终统计摘要
            if hasattr(self, 'transceiver_monitor'):
                final_stats = self.transceiver_monitor.get_stats_and_clear()
                if final_stats['total_sent'] > 0:
                    success_rate = (final_stats['total_success'] / final_stats['total_sent']) * 100
                    self.logger.info("------ Transceiver Final Summary ------")
                    self.logger.info(f"Total Packets Sent: {final_stats['total_sent']}")
                    self.logger.info(f"Wireless Success: {final_stats['total_success']}")
                    self.logger.info(f"Wireless Failures: {final_stats['total_failed']}")
                    self.logger.info(f"Overall Success Rate: {success_rate:.2f}%")
                    
            if hasattr(self, 'enhanced_timing_logger'):
                self.logger.info(f"Timing logs saved to:")
                self.logger.info(f"  - Legacy format: {self.enhanced_timing_logger.timing_csv_file}")
                self.logger.info(f"  - Transceiver format: {self.enhanced_timing_logger.transceiver_csv_file}")

            self.logger.info("Node cleanup completed.")

    def destroy_node(self):
        """Override Node's destroy_node method to ensure resources are properly released"""
        self.logger.info("Node destroying...")
        self.stop_and_exit()
        super().destroy_node()
        self.logger.info("Node destroyed.")

def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = IntegratedControlPublisher()
        node.main_loop_thread = threading.Thread(target=node.main_loop, name="MainLoopThread", daemon=True)
        node.main_loop_thread.start()
        print_initial_instructions(node)
        rclpy.spin(node)
    except KeyboardInterrupt:
        if node:
            node.get_logger().info('Received keyboard interrupt signal (Ctrl+C), exiting...')
    except Exception as e:
        if node: 
            node.get_logger().fatal(f"Uncaught critical error during node initialization or operation: {e}", exc_info=True)
        else: 
            logging.fatal(f"Uncaught critical error during node initialization: {e}", exc_info=True)
    finally:
        if node:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        print("Program exited.")
        sys.exit(0)

def print_initial_instructions(node):
    print("\n========== Integrated Control Publisher (VALID, with Open-loop Tests) ==========")
    print(f"Current mode: {node.mode}")
    print(f"Log files located at: {os.path.abspath(node.config['logging']['log_dir'])}")
    print(f"V2R latency injection: mode={node.v2r_params['mode']}, delay={node.v2r_params['delay_ms']}ms")
    print(f"Minimum command interval: {node.min_command_interval*1000:.0f} ms")
    print("Control commands:")
    print("  - F1: Stop current open-loop test")
    print("  - F2: Start open-loop STEER step test")
    print("  - F3: Start open-loop LONG step test")
    print("  - F4: Start open-loop STEER sine sweep")
    print("  - 'Space': Emergency stop")
    print("  - 'F5': Manual time sync")
    print("  - 'F6': Legacy nRF init")
    print("  - 'F7': Wheel mode, 'F8': Auto (SUT) mode, 'F9': Sim R2")
    print("  - 'F10/F11': Horn on/off, 'F12': Dump stats")
    print("  - 'Esc': Exit program")
    print("===================================================")
    print("Enhanced features:")
    print("  - Open-loop test meta events (TEST_SESSION/SEG BEGIN/END) with channel/meta")
    print("  - ROS-time unified timeline via /clock anchor")
    print("  - Three-layer latency monitoring (E2E, Serial, nRF)")
    print("===================================================\n")
    print("After program starts, it will set ROS-time anchor on first /clock")
    print("Fusion pipeline will use ros_time to align V2R with R2V/Planner/GTS\n")

if __name__ == '__main__':
    main()
