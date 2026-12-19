#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
try:
    from autoware_control_msgs.msg import Control as AutowareControlCommand
except ImportError:
    from autoware_auto_control_msgs.msg import AckermannControlCommand as AutowareControlCommand
from rosgraph_msgs.msg import Clock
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
        self.latency_e2e_period = deque()
        self.latency_serial_period = deque()
        self.latency_nrf_period = deque()
        self.total_sent = 0
        self.total_success = 0
        self.total_serial_timeout = 0  # 串口超时（Arduino没响应）
        self.total_nrf_failed = 0      # 无线失败（nRF报告失败）
        self.stats_lock = threading.Lock()
        
    def get_next_sequence_id(self):
        with self.stats_lock:
            seq = self.sequence_id
            self.sequence_id = (self.sequence_id + 1) & 0xFFFFFFFF
            return seq
            
    def add_pending_request(self, seq, send_time_e2e, send_time_serial, steering_angle, speed, trumpet_on):
        self.pending_requests[seq] = {
            'send_time_e2e': send_time_e2e,
            'send_time_serial': send_time_serial,
            'steering_angle': steering_angle,
            'speed': speed,
            'trumpet_on': trumpet_on
        }
        with self.stats_lock:
            self.total_sent += 1
            
    def handle_latency_result(self, seq, nrf_latency_us, nrf_fail_flag):
        if seq in self.pending_requests:
            request_info = self.pending_requests.pop(seq)
            now = time.perf_counter()
            e2e_latency_ms = (now - request_info['send_time_e2e']) * 1000
            serial_latency_ms = (now - request_info['send_time_serial']) * 1000
            with self.stats_lock:
                if nrf_latency_us != nrf_fail_flag:
                    self.total_success += 1
                    self.latency_e2e_period.append(e2e_latency_ms)
                    self.latency_serial_period.append(serial_latency_ms)
                    self.latency_nrf_period.append(nrf_latency_us)
                else:
                    self.total_nrf_failed += 1  # nRF无线失败
            return {
                'e2e_latency_ms': e2e_latency_ms,
                'serial_latency_ms': serial_latency_ms,
                'nrf_latency_us': nrf_latency_us if nrf_latency_us != nrf_fail_flag else None,
                'request_info': request_info,
                'success': nrf_latency_us != nrf_fail_flag
            }
        else:
            return None
            
    def cleanup_timed_out_requests(self):
        now = time.perf_counter()
        timed_out_seqs = []
        for seq, request_info in self.pending_requests.items():
            if now - request_info['send_time_e2e'] > self.request_timeout_sec:
                timed_out_seqs.append(seq)
        if timed_out_seqs:
            with self.stats_lock:
                for seq in timed_out_seqs:
                    if seq in self.pending_requests:
                        self.pending_requests.pop(seq)
                        self.total_serial_timeout += 1  # 串口超时
                        
    def get_stats_and_clear(self):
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
            'total_serial_timeout': self.total_serial_timeout,
            'total_nrf_failed': self.total_nrf_failed
        }

# =============================================================================
# 增强的时序日志记录器
# =============================================================================
class EnhancedTimingLogger:
    def __init__(self, log_dir="logs"):
        self.log_dir = log_dir
        os.makedirs(log_dir, exist_ok=True)
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        self.timing_csv_file = os.path.join(log_dir, f"timing_log_{timestamp}.csv")
        self.transceiver_csv_file = os.path.join(log_dir, f"transceiver_latency_{timestamp}.csv")
        self.wall_anchor = time.time()
        self.perf_anchor = time.perf_counter()
        self.ros_anchor = None
        self._init_timing_csv()
        self._init_transceiver_csv()
        self._csv_lock = threading.Lock()
        logging.info(f"时序日志: {self.timing_csv_file}")
        logging.info(f"透传延迟日志: {self.transceiver_csv_file}")

    def set_ros_anchor(self, ros_time_now: float):
        with self._csv_lock:
            self.ros_anchor = float(ros_time_now)
            self.wall_anchor = time.time()
            self.perf_anchor = time.perf_counter()
            try:
                with open(self.transceiver_csv_file, 'a', newline='', encoding='utf-8') as f:
                    writer = csv.writer(f)
                    writer.writerow(['#meta', '', f"{self.perf_anchor:.6f}", f"{self.wall_anchor:.6f}", f"{self.ros_anchor:.9f}", '', '', '', '', '', '', ''])
            except Exception as e:
                logging.error(f"Error appending meta anchor: {e}")

    def _estimate_ros_time(self, wall_time: float = None, perf_time: float = None):
        if self.ros_anchor is None: return None
        if wall_time is not None: return self.ros_anchor + (wall_time - self.wall_anchor)
        if perf_time is not None: return self.ros_anchor + (perf_time - self.perf_anchor)
        return None

    def _init_timing_csv(self):
        with open(self.timing_csv_file, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['timestamp', 'event_type', 'pc_time', 'arduino_time', 'delay_ms', 'steering_angle', 'speed', 'mapped_steering', 'mapped_speed', 'reason'])

    def _init_transceiver_csv(self):
        with open(self.transceiver_csv_file, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['event_type', 'sequence_id', 'pc_time', 'wall_time', 'ros_time', 'delay_ms', 'nrf_latency_us', 'steering_angle', 'speed', 'trumpet_on', 'e2e_latency_ms', 'serial_latency_ms'])
            writer.writerow(['#meta', '', f"{self.perf_anchor:.6f}", f"{self.wall_anchor:.6f}", f"{self.ros_anchor:.9f}" if self.ros_anchor is not None else "", '', '', '', '', '', '', ''])

    def log_timing_event(self, event_type, pc_time, arduino_time, delay_ms, steering_angle=0.0, speed=0.0, mapped_steering=0.0, mapped_speed=0.0, reason=""):
        with self._csv_lock:
            try:
                with open(self.timing_csv_file, 'a', newline='', encoding='utf-8') as f:
                    writer = csv.writer(f)
                    log_entry_timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
                    writer.writerow([log_entry_timestamp, event_type, pc_time, arduino_time, delay_ms, f"{steering_angle:.3f}", f"{speed:.3f}", mapped_steering, mapped_speed, reason])
            except Exception as e:
                logging.error(f"Error writing timing log: {e}")

    def log_transceiver_event(self, event_type, sequence_id, pc_time, arduino_time=None, delay_ms=None, nrf_latency_us=None, steering_angle=None, speed=None, trumpet_on=None, e2e_latency_ms=None, serial_latency_ms=None, wall_time=None, ros_time=None):
        wt = wall_time if wall_time is not None else time.time()
        rt = ros_time if ros_time is not None else self._estimate_ros_time(wall_time=wt, perf_time=pc_time)
        with self._csv_lock:
            try:
                with open(self.transceiver_csv_file, 'a', newline='', encoding='utf-8') as f:
                    writer = csv.writer(f)
                    writer.writerow([event_type, sequence_id if sequence_id is not None else "", f"{pc_time:.6f}" if pc_time is not None else "", f"{wt:.6f}" if wt is not None else "", f"{rt:.9f}" if rt is not None else "", f"{delay_ms:.3f}" if delay_ms is not None else "", nrf_latency_us if nrf_latency_us is not None else "", f"{steering_angle:.3f}" if steering_angle is not None else "", f"{speed:.3f}" if speed is not None else "", trumpet_on if trumpet_on is not None else "", f"{e2e_latency_ms:.3f}" if e2e_latency_ms is not None else "", f"{serial_latency_ms:.3f}" if serial_latency_ms is not None else ""])
            except Exception as e:
                logging.error(f"Error writing transceiver log: {e}")

# =============================================================================
# IntegratedControlPublisher 节点
# =============================================================================
class IntegratedControlPublisher(Node):

    MODE_AUTO = 'AUTO'
    MODE_MANUAL = 'MANUAL'

    # 透传协议定义
    PC_TO_ARDUINO_CMD = 0x70
    ARDUINO_TO_PC_RES = 0x71
    HDR_STATUS_REP = 0x60
    DEBUG_MSG_HEADER = 0x80
    TIME_SYNC_HEADER = 0x43  # [恢复] 时间同步
    ACK_HEADER = 0x44        # [恢复] ACK
    NRF_FAIL_FLAG = 0xFFFFFFFF
    
    # 键盘模拟控制参数
    MAX_STEER_ANGLE = 25.0
    MAX_SPEED = 1.8
    STEER_RATE = 60.0
    CENTER_RATE = 40.0
    ACCEL_RATE = 1.5
    COAST_RATE = 0.8
    BRAKE_RATE = 10.0

    def __init__(self):
        super().__init__('integrated_control_publisher')

        self.stop_event = threading.Event()
        self.config = self._load_config()
        self._setup_logging()
        self.logger.info("=== Integrated Control Publisher Starting ===")
        
        self._init_interpolator()
        self._init_transceiver_monitor()
        self._init_v2r_latency()
        
        log_dir = self.config['logging']['log_dir']
        if not os.path.exists(log_dir):
            os.makedirs(log_dir)
        
        self.enhanced_timing_logger = EnhancedTimingLogger(log_dir)
        self.timing_log_path = self.enhanced_timing_logger.timing_csv_file
            
        self.log_lock = threading.Lock()
        self.stop_flag = False
        
        self.declare_parameter('port', '/dev/ttyUSB0')
        self.declare_parameter('baudrate', 115200)
        self.declare_parameter('timeout', 0.5)
        self.declare_parameter('min_command_interval_ms', 30)

        port = self.get_parameter('port').get_parameter_value().string_value
        baudrate = self.get_parameter('baudrate').get_parameter_value().integer_value
        timeout = self.get_parameter('timeout').get_parameter_value().double_value
        self.min_command_interval = self.get_parameter('min_command_interval_ms').get_parameter_value().integer_value / 1000.0
        
        self.logger.info(f"Parameters: port={port}, baudrate={baudrate}, timeout={timeout}s")
        
        self.pre_steering_tire_angle = 0.0
        self.pre_speed = 0.0
        self.cmd_lock = threading.Lock()
        self.steering_angle_deg = 0.0
        self.speed = 0.0
        self.mode = self.MODE_AUTO
        self.mode_lock = threading.RLock()
        
        self.time_base = int(time.time() * 1000)
        
        # [恢复] 时间同步相关变量
        self.time_sync_lock = threading.Lock()
        self.time_synced = False
        self.pc_arduino_offset = 0
        self.last_sync_time = 0
        self.sync_request_time = 0

        self.last_sent_commands = {'steering_angle_deg': None, 'speed': None}
        self.last_command_send_time = 0
        self.trumpet_active = False

        self.key_state = set()
        self.sim_steering = 0.0
        self.sim_speed_mag = 0.0
        self.gear_direction = 1

        self.serial_write_lock = threading.Lock()

        self._manual_last_cmd = None
        self._manual_last_send_mono = 0.0
        self._manual_repeat_send_interval_sec = 0.05

        try:
            self.ser = serial.Serial(port, baudrate, timeout=timeout)
            if self.ser.is_open:
                self.logger.info(f"Successfully opened serial port: {port}")
            else:
                raise Exception(f"Unable to open serial port: {port}")
        except Exception as e:
            self.logger.error(f"Error opening serial port: {e}")
            sys.exit(1)

        time.sleep(2)

        self.clock_subscription = self.create_subscription(Clock, '/clock', self._clock_cb, 10)
        self._ros_anchor_set = False

        if self._wait_for_arduino_ready():
            self.logger.info("Arduino已就绪，透传模式初始化成功")
        else:
            self.logger.error("Arduino初始化失败！无法建立透传通信，程序退出。")
            self.logger.error("请检查：1) Arduino是否连接到 /dev/ttyUSB0  2) nRF模块是否正常  3) 串口权限是否正确")
            sys.exit(1)

        self.logger.info("Current mode: AUTO")

        self.read_thread = threading.Thread(target=self.read_from_serial, daemon=True)
        self.read_thread.start()
        
        self.transceiver_stats_thread = threading.Thread(target=self._transceiver_stats_reporter, daemon=True)
        self.transceiver_stats_thread.start()

        self.keyboard_thread = threading.Thread(target=self.keyboard_input_listener, daemon=True)
        self.keyboard_thread.start()

        # [恢复] 启动时间同步线程
        self.sync_time_thread = threading.Thread(target=self.periodic_time_sync, daemon=True)
        self.sync_time_thread.start()

        self.subscription = self.create_subscription(AutowareControlCommand, '/control/command/control_cmd', self.listener_callback, 1)

        self.logger.info("Sending initial stop command")
        self.send_stop_command()

    def _clock_cb(self, msg: Clock):
        if not self._ros_anchor_set and hasattr(self, 'enhanced_timing_logger') and self.enhanced_timing_logger:
            ros_time_now = msg.clock.sec + msg.clock.nanosec * 1e-9
            self.enhanced_timing_logger.set_ros_anchor(ros_time_now)
            self._ros_anchor_set = True
            self.logger.info(f"ROS anchor set: ros_time={ros_time_now:.9f}")

    def _init_interpolator(self):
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
        self.transceiver_monitor = TransceiverLatencyMonitor(self.logger)
        self.logger.info("透传延迟监控器初始化完成")

    def _build_nrf_payload(self, steering_angle, speed, trumpet_on):
        abs_angle = abs(steering_angle)
        p_val = self.interpolator.get_p(abs_angle)
        if steering_angle < 0: mapped_steering = int(120 - p_val)
        else: mapped_steering = int(120 + p_val)
        mapped_steering = max(0, min(255, mapped_steering))
        
        abs_speed = abs(speed)
        mapped_val = map_speed_sigmoid(abs_speed)
        if speed < 0: mapped_speed = int(128 - mapped_val)
        else: mapped_speed = int(128 + mapped_val)
        mapped_speed = max(0, min(255, mapped_speed))
        
        tx_buf = bytearray(10)
        tx_buf[0] = 0x55
        tx_buf[1] = 0x7E
        tx_buf[2] = 0x01
        tx_buf[3] = mapped_steering & 0xFF
        tx_buf[4] = 0x01 if trumpet_on else 0x00
        tx_buf[5] = mapped_speed & 0xFF
        tx_buf[6] = 0x00
        checksum = 0
        for i in range(2, 7): checksum ^= tx_buf[i]
        tx_buf[7] = checksum
        tx_buf[8] = 0x7E
        tx_buf[9] = 0x55
        return bytes(tx_buf), mapped_steering, mapped_speed

    def _calculate_xor_checksum(self, data: bytes) -> int:
        chk = 0
        for byte in data: chk ^= byte
        return chk

    def _wait_for_arduino_ready(self, timeout_sec=5.0):
        self.logger.info("正在等待Arduino就绪信号...")
        start_time = time.time()
        buffer = bytearray()
        while time.time() - start_time < timeout_sec:
            if self.ser.in_waiting > 0:
                buffer.extend(self.ser.read(self.ser.in_waiting))
                start_index = buffer.find(bytes([self.HDR_STATUS_REP]))
                if start_index != -1 and len(buffer) >= start_index + 4:
                    frame = buffer[start_index : start_index + 4]
                    hdr, plen, payload_byte, chk = frame[0], frame[1], frame[2], frame[3]
                    if plen == 1:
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

    def _send_transceiver_command(self, steering_angle, speed, trumpet_on, force_send=False):
        current_monotonic_time = time.monotonic()
        if not force_send and (current_monotonic_time - self.last_command_send_time < self.min_command_interval):
            return False
        try:
            send_time_e2e = time.perf_counter()
            nrf_payload, mapped_steering, mapped_speed = self._build_nrf_payload(steering_angle, speed, trumpet_on)
            seq = self.transceiver_monitor.get_next_sequence_id()
            pc_payload = struct.pack('<I', seq) + nrf_payload
            hdr = self.PC_TO_ARDUINO_CMD
            plen = len(pc_payload)
            chk_final = (hdr ^ plen) ^ self._calculate_xor_checksum(pc_payload)
            frame = struct.pack('<BB', hdr, plen) + pc_payload + struct.pack('<B', chk_final)
            send_time_serial = time.perf_counter()
            self.transceiver_monitor.add_pending_request(seq, send_time_e2e, send_time_serial, steering_angle, speed, trumpet_on)
            with self.serial_write_lock:
                self.ser.write(frame)
            self.last_command_send_time = current_monotonic_time
            self.enhanced_timing_logger.log_transceiver_event(event_type="CMD_SENT", sequence_id=seq, pc_time=send_time_e2e, steering_angle=steering_angle, speed=speed, trumpet_on=trumpet_on, wall_time=time.time())
            self.log_timing_event("CMD_SENT", self.get_timestamp(), 0, 0, steering_angle, speed, mapped_steering, mapped_speed)
            self.last_sent_commands['speed'] = speed
            self.last_sent_commands['steering_angle_deg'] = steering_angle
            return True
        except Exception as e:
            self.logger.error(f"Error sending transceiver command: {e}")
            return False

    def _handle_transceiver_response(self, payload):
        if len(payload) < 8: return
        seq, nrf_latency_us = struct.unpack('<II', payload)
        result = self.transceiver_monitor.handle_latency_result(seq, nrf_latency_us, self.NRF_FAIL_FLAG)
        if result:
            now_pc = time.perf_counter()
            now_wall = time.time()
            self.enhanced_timing_logger.log_transceiver_event(event_type="CMD_RECEIVED", sequence_id=seq, pc_time=now_pc, delay_ms=result['serial_latency_ms'], nrf_latency_us=result['nrf_latency_us'], steering_angle=result['request_info']['steering_angle'], speed=result['request_info']['speed'], trumpet_on=result['request_info']['trumpet_on'], e2e_latency_ms=result['e2e_latency_ms'], serial_latency_ms=result['serial_latency_ms'], wall_time=now_wall)
            if result['success']:
                self.enhanced_timing_logger.log_transceiver_event(event_type="CMD_SENT_BY_NRF", sequence_id=seq, pc_time=time.perf_counter(), delay_ms=result['e2e_latency_ms'], nrf_latency_us=result['nrf_latency_us'], steering_angle=result['request_info']['steering_angle'], speed=result['request_info']['speed'], trumpet_on=result['request_info']['trumpet_on'], e2e_latency_ms=result['e2e_latency_ms'], serial_latency_ms=result['serial_latency_ms'], wall_time=time.time())
                self.log_timing_event("CMD_SENT_BY_NRF", self.get_timestamp(), 0, result['e2e_latency_ms'], result['request_info']['steering_angle'], result['request_info']['speed'])
            else:
                self.enhanced_timing_logger.log_transceiver_event(event_type="CMD_FAILED", sequence_id=seq, pc_time=time.perf_counter(), delay_ms=result['e2e_latency_ms'], steering_angle=result['request_info']['steering_angle'], speed=result['request_info']['speed'], trumpet_on=result['request_info']['trumpet_on'], e2e_latency_ms=result['e2e_latency_ms'], serial_latency_ms=result['serial_latency_ms'], wall_time=time.time())

    def _transceiver_stats_reporter(self):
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
            nrf_avg = sum(nrf_lat) / len(nrf_lat) if nrf_lat else 0
            if success_count > 0:
                serial_timeout = stats['total_serial_timeout']
                nrf_failed = stats['total_nrf_failed']
                serial_loss_rate = (serial_timeout / stats['total_sent'] * 100) if stats['total_sent'] > 0 else 0
                nrf_loss_rate = (nrf_failed / stats['total_sent'] * 100) if stats['total_sent'] > 0 else 0
                stats_line = (f"\r[Transceiver] RATE: {rate:.1f}/s | E2E: {e2e_avg:.2f}/{e2e_max:.2f}ms | Serial: {serial_avg:.2f}ms | nRF: {nrf_avg:.0f}us | Success: {stats['total_success']}/{stats['total_sent']} | SerialLoss: {serial_loss_rate:.1f}% | nRFLoss: {nrf_loss_rate:.1f}%   ")
                print(stats_line, end="", flush=True)

    def _load_config(self):
        config_path = os.path.join(os.path.dirname(__file__), 'config', 'v2r_latency_config.yaml')
        try:
            with open(config_path, 'r') as f: config = yaml.safe_load(f)
            return config
        except FileNotFoundError:
            default_config = {'v2r_latency': {'delay_mode': 'none', 'delay_ms': 0, 'jitter_ms': 0, 'drop_prob': 0.0, 'queue_policy': 'replace', 'seed': 12345}, 'logging': {'console_level': 'INFO', 'file_level': 'DEBUG', 'enable_timing_log': True, 'log_dir': 'logs'}}
            config_dir = os.path.dirname(config_path)
            if not os.path.exists(config_dir): os.makedirs(config_dir)
            with open(config_path, 'w') as f: yaml.dump(default_config, f, default_flow_style=False)
            return default_config
        except Exception:
            return {'v2r_latency': {'delay_mode': 'none', 'delay_ms': 0, 'jitter_ms': 0, 'drop_prob': 0.0, 'queue_policy': 'replace', 'seed': 12345}, 'logging': {'console_level': 'INFO', 'file_level': 'DEBUG', 'enable_timing_log': True, 'log_dir': 'logs'}}

    def _setup_logging(self):
        log_dir = self.config['logging']['log_dir']
        if not os.path.exists(log_dir): os.makedirs(log_dir)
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
        v2r_config = self.config['v2r_latency']
        self.v2r_params = {'mode': v2r_config['delay_mode'], 'delay_ms': v2r_config['delay_ms'], 'jitter_ms': v2r_config['jitter_ms'], 'drop_prob': v2r_config['drop_prob'], 'queue_policy': v2r_config['queue_policy'], 'seed': v2r_config['seed']}
        self.v2r_rng = random.Random(self.v2r_params['seed'])
        self.v2r_heap = []
        self.v2r_seq = 0
        self.v2r_lock = threading.Lock()
        self.v2r_scheduler_thread = threading.Thread(target=self._v2r_scheduler_loop, daemon=True)
        self.v2r_scheduler_thread.start()
        self.logger.info(f"V2R latency injection initialized: mode={self.v2r_params['mode']}")

    def _sample_v2r_delay_ms(self):
        mode = self.v2r_params['mode']
        base = self.v2r_params['delay_ms']
        jit = self.v2r_params['jitter_ms']
        if mode == 'none': return 0
        elif mode == 'fixed': return max(0, base)
        elif mode == 'uniform': return max(0, base + self.v2r_rng.uniform(-jit, jit))
        elif mode == 'normal': return max(0, base + self.v2r_rng.gauss(0, jit))
        return 0

    def _enqueue_v2r_cmd(self, steering_deg, speed):
        if self.v2r_rng.random() < self.v2r_params['drop_prob']:
            self.log_timing_event("V2R_DROP", self.get_timestamp(), 0, 0, steering_deg, speed, reason=f"drop_prob={self.v2r_params['drop_prob']}")
            return
        delay_ms = int(self._sample_v2r_delay_ms())
        due = time.monotonic() + delay_ms / 1000.0
        with self.v2r_lock:
            if self.v2r_params['queue_policy'] == 'replace': self.v2r_heap.clear()
            self.v2r_seq += 1
            heapq.heappush(self.v2r_heap, (due, self.v2r_seq, {'steer': steering_deg, 'speed': speed, 'inj_ms': delay_ms}))
        self.log_timing_event("V2R_ENQUEUE", self.get_timestamp(), 0, delay_ms, steering_deg, speed, reason=f"policy={self.v2r_params['queue_policy']}")

    def _v2r_scheduler_loop(self):
        while not self.stop_event.is_set():
            now = time.monotonic()
            job = None
            with self.v2r_lock:
                if self.v2r_heap and self.v2r_heap[0][0] <= now:
                    _, _, job = heapq.heappop(self.v2r_heap)
            if job:
                self._send_transceiver_command(job['steer'], job['speed'], self.trumpet_active)
                self.log_timing_event("V2R_DEQUEUED_SEND", self.get_timestamp(), 0, job['inj_ms'], job['steer'], job['speed'])
            else:
                self.stop_event.wait(0.001)

    # [恢复] 周期性时间同步线程
    def periodic_time_sync(self):
        while not self.stop_event.is_set():
            self.sync_time()
            self.stop_event.wait(10.0)

    # [恢复] 发送时间同步请求
    def sync_time(self):
        if self.stop_event.is_set(): return
        with self.time_sync_lock:
            current_time_ms = self.get_timestamp()
            # Frame: [0x43][0x04][Time(4)][Chk]
            hdr = self.TIME_SYNC_HEADER
            payload = struct.pack('<I', current_time_ms)
            plen = len(payload)
            chk = (hdr ^ plen) ^ self._calculate_xor_checksum(payload)
            frame = struct.pack('<BB', hdr, plen) + payload + struct.pack('<B', chk)
            try:
                with self.serial_write_lock:
                    self.ser.write(frame)
                self.logger.info(f"Sent time sync request: PC time={current_time_ms} ms")
                self.log_timing_event("SYNC_REQUEST_SENT", current_time_ms, 0, 0)
                self.sync_request_time = time.monotonic()
            except Exception as e:
                self.logger.error(f"Error sending time sync request: {e}")

    def keyboard_input_listener(self):
        self.logger.debug("Keyboard input listening thread started")
        listener = keyboard.Listener(on_press=self.on_press, on_release=self.on_release)
        listener.start()
        self.logger.info("Keyboard listener started. Press ESC to exit.")
        self.stop_event.wait()
        listener.stop()
        self.logger.info("Keyboard listener stopped.")

    def on_press(self, key):
        if self.stop_event.is_set(): return
        try:
            key_char = getattr(key, 'char', None)
            if key_char:
                char_lower = key_char.lower()
                self.key_state.add(char_lower)
                if char_lower == 'w':
                    self.gear_direction = 1
                    self.logger.info("Gear: Forward (D)")
                elif char_lower == 's':
                    self.gear_direction = -1
                    self.logger.info("Gear: Reverse (R)")
                elif char_lower == 'm':
                    self.toggle_mode()
                elif char_lower == 't':
                    self.trumpet_active = True
                    self.logger.info("Horn ON")
            
            if key == keyboard.Key.shift: self.key_state.add('shift')
            elif key == keyboard.Key.space: self.key_state.add('space')
            elif key == keyboard.Key.f5: # [恢复] F5 手动触发同步
                self.logger.info("F5: Manual trigger time sync...")
                self.sync_time()
        except Exception as e:
            self.logger.error(f"Error handling key press event: {e}")

    def on_release(self, key):
        if self.stop_event.is_set(): return
        try:
            key_char = getattr(key, 'char', None)
            if key_char:
                char_lower = key_char.lower()
                self.key_state.discard(char_lower)
                if char_lower == 't':
                    self.trumpet_active = False
                    self.logger.info("Horn OFF")
            if key == keyboard.Key.shift: self.key_state.discard('shift')
            elif key == keyboard.Key.space: self.key_state.discard('space')
            elif key == keyboard.Key.esc:
                self.logger.info("ESC key pressed - program preparing to exit...")
                self.stop_event.set()
                rclpy.shutdown()
        except Exception as e:
            self.logger.error(f"Error handling key release event: {e}")

    def toggle_mode(self):
        with self.mode_lock:
            prev_mode = self.mode
            if self.mode == self.MODE_AUTO:
                self.mode = self.MODE_MANUAL
                self.logger.info(f"Switched to MANUAL mode (from {prev_mode})")
                self.sim_speed_mag = 0.0
                self.sim_steering = 0.0
            else:
                self.mode = self.MODE_AUTO
                self.logger.info(f"Switched to AUTO mode (from {prev_mode})")
            self.send_stop_command(force_send=True)

    def get_timestamp(self):
        return int(time.time() * 1000) - self.time_base

    def log_timing_event(self, event_type, pc_time, arduino_time, delay_ms, steering_angle=0.0, speed=0.0, mapped_steering=0.0, mapped_speed=0.0, reason=""):
        if hasattr(self, 'enhanced_timing_logger'):
            self.enhanced_timing_logger.log_timing_event(event_type, pc_time, arduino_time, delay_ms, steering_angle, speed, mapped_steering, mapped_speed, reason)

    def listener_callback(self, msg: AutowareControlCommand):
        with self.mode_lock:
            if self.mode != self.MODE_AUTO: return
        steering_tire_angle_deg = round(math.degrees(msg.lateral.steering_tire_angle), 3)
        if hasattr(msg.longitudinal, "velocity"):
            current_speed = round(msg.longitudinal.velocity, 3)
        else:
            current_speed = round(msg.longitudinal.speed, 3)
        significant_change = (abs(steering_tire_angle_deg - self.pre_steering_tire_angle) > ANG_THRESHLOD or abs(current_speed - self.pre_speed) > SPEED_THRESHOLD)
        repeated_command = (self.last_sent_commands['speed'] == current_speed and self.last_sent_commands['steering_angle_deg'] == steering_tire_angle_deg)
        if significant_change and not repeated_command:
            self.pre_steering_tire_angle = steering_tire_angle_deg
            self.pre_speed = current_speed
            self.steering_angle_deg = steering_tire_angle_deg
            self.speed = current_speed
            if self.v2r_params['mode'] != 'none': self._enqueue_v2r_cmd(steering_tire_angle_deg, current_speed)
            else: self._send_transceiver_command(steering_tire_angle_deg, current_speed, self.trumpet_active)

    def send_stop_command(self, force_send=False):
        self.logger.warning("Triggering stop command")
        stopped = self._send_transceiver_command(0.0, 0.0, self.trumpet_active, force_send=force_send)
        if stopped:
            with self.cmd_lock:
                self.pre_steering_tire_angle = 0.0
                self.pre_speed = 0.0
                self.steering_angle_deg = 0.0
                self.speed = 0.0

    def read_from_serial(self):
        self.logger.debug("Serial reading thread started")
        buffer = bytearray()
        while not self.stop_event.is_set() and self.ser and self.ser.is_open:
            try:
                if self.ser.in_waiting > 0:
                    data_chunk = self.ser.read(self.ser.in_waiting)
                    buffer.extend(data_chunk)
                while True:
                    processed_packet = False
                    if not buffer: break
                    header_byte = buffer[0]

                    # 透传响应 [0x71]
                    if header_byte == self.ARDUINO_TO_PC_RES:
                        if len(buffer) < 2: break
                        plen = buffer[1]
                        if len(buffer) < 2 + plen + 1: break
                        frame = buffer[:2 + plen + 1]
                        buffer = buffer[2 + plen + 1:]
                        hdr, plen_check, payload, chk_received = frame[0], frame[1], frame[2:2+plen], frame[2+plen]
                        chk_final = (hdr ^ plen_check) ^ self._calculate_xor_checksum(payload)
                        if chk_final == chk_received: self._handle_transceiver_response(payload)
                        else: self.logger.error(f"接收到校验和错误的透传帧！载荷: {payload.hex()}")
                        processed_packet = True

                    # 状态报告 [0x60]
                    elif header_byte == self.HDR_STATUS_REP:
                        if len(buffer) < 4: break
                        frame = buffer[:4]
                        buffer = buffer[4:]
                        processed_packet = True

                    # 调试消息 [0x80]
                    elif header_byte == self.DEBUG_MSG_HEADER:
                        if len(buffer) < 2: break
                        plen = buffer[1]
                        total_len = 2 + plen + 1
                        if len(buffer) < total_len: break
                        frame = buffer[:total_len]
                        buffer = buffer[total_len:]
                        msg_bytes = frame[2:2+plen]
                        chk_received = frame[total_len-1]
                        chk_calc = (frame[0] ^ frame[1]) ^ self._calculate_xor_checksum(msg_bytes)
                        if chk_calc == chk_received:
                            try:
                                msg_str = msg_bytes.decode('utf-8', errors='ignore')
                                self.logger.debug(f"[Arduino Debug] {msg_str}")
                            except: pass
                        processed_packet = True

                    # [恢复] 时间同步响应 [0x43]
                    elif header_byte == self.TIME_SYNC_HEADER:
                        if len(buffer) < 2: break
                        plen = buffer[1]
                        total_len = 2 + plen + 1
                        if len(buffer) < total_len: break
                        frame = buffer[:total_len]
                        buffer = buffer[total_len:]
                        hdr, plen_check, payload, chk_received = frame[0], frame[1], frame[2:2+plen], frame[2+plen]
                        chk_calc = (hdr ^ plen_check) ^ self._calculate_xor_checksum(payload)
                        if chk_calc == chk_received and plen_check == 9:
                            pc_time_echo = struct.unpack('<I', payload[1:5])[0]
                            arduino_time = struct.unpack('<I', payload[5:9])[0]
                            rtt = (time.monotonic() - self.sync_request_time) * 1000
                            self.logger.info(f"Time Sync: PC={pc_time_echo}, Ard={arduino_time}, RTT={rtt:.2f}ms")
                            self.log_timing_event("SYNC_ACK_RECV", pc_time_echo, arduino_time, rtt)
                        processed_packet = True

                    # [恢复] ACK响应 [0x44]
                    elif header_byte == self.ACK_HEADER:
                        if len(buffer) < 2: break
                        plen = buffer[1]
                        total_len = 2 + plen + 1
                        if len(buffer) < total_len: break
                        frame = buffer[:total_len]
                        buffer = buffer[total_len:]
                        hdr, plen_check, payload, chk_received = frame[0], frame[1], frame[2:2+plen], frame[2+plen]
                        chk_calc = (hdr ^ plen_check) ^ self._calculate_xor_checksum(payload)
                        if chk_calc == chk_received and plen_check == 9:
                            pc_time_echo = struct.unpack('<I', payload[1:5])[0]
                            self.logger.info(f"ACK Recv: Echo PC Time={pc_time_echo}")
                        processed_packet = True
                    
                    else:
                        buffer = buffer[1:]
                        processed_packet = True

                    if not processed_packet: break
            except serial.SerialException as se:
                self.logger.error(f"Serial read error: {se}. Thread exiting.")
                self.stop_event.set()
                break
            except Exception as e:
                self.logger.error(f"Unknown error reading serial: {e}", exc_info=True)
                self.stop_event.wait(0.01)
            self.stop_event.wait(0.005)
        self.logger.info("Serial reading thread terminated.")

    def main_loop(self):
        self.logger.debug("Main control loop thread started")
        last_loop_time = time.monotonic()
        while not self.stop_event.is_set() and rclpy.ok():
            current_time = time.monotonic()
            dt = current_time - last_loop_time
            last_loop_time = current_time
            if dt > 0.1: dt = 0.1
            current_mode = self.mode
            if current_mode == self.MODE_MANUAL:
                with self.cmd_lock:
                    if 'd' in self.key_state: self.sim_steering -= self.STEER_RATE * dt
                    elif 'a' in self.key_state: self.sim_steering += self.STEER_RATE * dt
                    else:
                        if self.sim_steering > 0:
                            self.sim_steering -= self.CENTER_RATE * dt
                            if self.sim_steering < 0: self.sim_steering = 0
                        elif self.sim_steering < 0:
                            self.sim_steering += self.CENTER_RATE * dt
                            if self.sim_steering > 0: self.sim_steering = 0
                    self.sim_steering = max(-self.MAX_STEER_ANGLE, min(self.MAX_STEER_ANGLE, self.sim_steering))
                    if 'space' in self.key_state: self.sim_speed_mag -= self.BRAKE_RATE * dt
                    elif 'shift' in self.key_state: self.sim_speed_mag += self.ACCEL_RATE * dt
                    else: self.sim_speed_mag -= self.COAST_RATE * dt
                    self.sim_speed_mag = max(0.0, min(self.MAX_SPEED, self.sim_speed_mag))
                    final_speed = self.sim_speed_mag * self.gear_direction
                    self.steering_angle_deg = round(self.sim_steering, 3)
                    self.speed = round(final_speed, 3)

                    cmd = (self.steering_angle_deg, self.speed, bool(self.trumpet_active))
                    now_mono = time.monotonic()
                    if cmd != self._manual_last_cmd or (now_mono - self._manual_last_send_mono) >= self._manual_repeat_send_interval_sec:
                        if self._send_transceiver_command(self.steering_angle_deg, self.speed, self.trumpet_active):
                            self._manual_last_cmd = cmd
                            self._manual_last_send_mono = now_mono
            self.stop_event.wait(0.005)
        self.logger.info("Main control loop thread terminated.")

    def stop_and_exit(self):
        if hasattr(self, 'stop_event') and not self.stop_event.is_set():
            self.logger.info("Stopping node and cleaning up resources...")
            self.stop_event.set()
            if hasattr(self, 'ser') and self.ser and self.ser.is_open:
                try:
                    self.logger.info("Sending final stop command...")
                    self.send_stop_command(force_send=True)
                    time.sleep(0.1)
                except Exception as e: self.logger.warning(f"Error sending final stop command: {e}")
            thread_timeout = 1.0
            threads_to_join = [getattr(self, name, None) for name in ['keyboard_thread', 'main_loop_thread', 'read_thread', 'transceiver_stats_thread', 'v2r_scheduler_thread', 'sync_time_thread']]
            for thread in threads_to_join:
                if thread and thread.is_alive(): thread.join(timeout=thread_timeout)
            if hasattr(self, 'ser') and self.ser and self.ser.is_open:
                try: self.ser.close()
                except: pass
            if hasattr(self, 'transceiver_monitor'):
                final_stats = self.transceiver_monitor.get_stats_and_clear()
                if final_stats['total_sent'] > 0:
                    success_rate = (final_stats['total_success'] / final_stats['total_sent']) * 100
                    serial_timeout_rate = (final_stats['total_serial_timeout'] / final_stats['total_sent']) * 100
                    nrf_failed_rate = (final_stats['total_nrf_failed'] / final_stats['total_sent']) * 100
                    self.logger.info("------ Transceiver Final Summary ------")
                    self.logger.info(f"Total Packets Sent: {final_stats['total_sent']}")
                    self.logger.info(f"Wireless Success: {final_stats['total_success']} ({success_rate:.2f}%)")
                    self.logger.info(f"Serial Timeout (PC→Arduino): {final_stats['total_serial_timeout']} ({serial_timeout_rate:.2f}%)")
                    self.logger.info(f"nRF Failed (Arduino→Car): {final_stats['total_nrf_failed']} ({nrf_failed_rate:.2f}%)")
                    self.logger.info(f"Overall Success Rate: {success_rate:.2f}%")
            self.logger.info("Node cleanup completed.")

    def destroy_node(self):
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
        if node: node.get_logger().info('Received keyboard interrupt signal (Ctrl+C), exiting...')
    except Exception as e:
        if node: node.get_logger().fatal(f"Uncaught critical error: {e}", exc_info=True)
        else: logging.fatal(f"Uncaught critical error: {e}", exc_info=True)
    finally:
        if node: node.destroy_node()
        if rclpy.ok(): rclpy.shutdown()
        print("Program exited.")
        sys.exit(0)

def print_initial_instructions(node):
    print("\n========== Integrated Control Publisher (Keyboard Analog Sim + Time Sync) ==========")
    print(f"Current mode: {node.mode}")
    print(f"Log files located at: {os.path.abspath(node.config['logging']['log_dir'])}")
    print(f"Transceiver mode: PC-side algorithm processing, Arduino transparent forwarding")
    print("Control commands (Global Keyboard Listener):")
    print("  - 'm': Toggle Mode (AUTO <-> MANUAL)")
    print("  - 'w': Set Gear to FORWARD (State)")
    print("  - 's': Set Gear to REVERSE (State)")
    print("  - 'shift': Throttle (Analog simulation, hold to accelerate)")
    print("  - 'space': Brake (0/1 Signal, hold to stop)")
    print("  - 'a': Steer Left (Analog simulation)")
    print("  - 'd': Steer Right (Analog simulation)")
    print("  - 't': Horn (Hold to honk)")
    print("  - 'F5': Manual Time Sync")
    print("  - 'Esc': Exit program")
    print("===================================================")
    print("Restored features:")
    print("  - Time Sync (0x43) & ACK (0x44) protocol")
    print("  - Periodic sync thread active (10s interval)")
    print("===================================================\n")

if __name__ == '__main__':
    main()
