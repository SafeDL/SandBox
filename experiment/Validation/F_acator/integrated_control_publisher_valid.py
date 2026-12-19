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

# =========================
# 全局参数与实用函数
# =========================

ANG_THRESHLOD = 0.2
SPEED_THRESHOLD = 0.1
STEER_TEST_SPEED_MPS = 0.6
LONG_TEST_STEP_SEQ_MPS = [0.0, 0.6, 0.8, 1.0, 0.5, 0.0, -0.5, -1.0, 0.0]
STEER_SINE_SPEED_MPS = 0.6

def clamp(v, lo, hi):
    return max(lo, min(hi, v))

class AngleToPInterpolator:
    def __init__(self):
        self.points = []
    def add_point(self, angle_val, p_val):
        if not self.points or angle_val >= self.points[-1][0]:
            self.points.append((angle_val, p_val)); return
        for i, (a, _) in enumerate(self.points):
            if angle_val < a:
                self.points.insert(i, (angle_val, p_val)); return
    def get_p(self, angle_val):
        if not self.points: return 0.0
        if angle_val <= self.points[0][0]: return self.points[0][1]
        if angle_val >= self.points[-1][0]: return self.points[-1][1]
        for i in range(len(self.points)-1):
            a0, p0 = self.points[i]
            a1, p1 = self.points[i+1]
            if a0 <= angle_val < a1:
                return p0 + (p1 - p0) * (angle_val - a0) / (a1 - a0)
        return self.points[-1][1]

def map_speed_sigmoid(speed, min_speed=0.20, max_speed=1.3, min_mapped=5.0, max_mapped=40.0):
    if speed <= 0.05: return 0
    speed = min(speed, max_speed)
    norm_s = (speed - min_speed) / (max_speed - min_speed)
    sig_s = 1.0 / (1.0 + math.exp(-10.0 * (norm_s - 0.5)))
    return int(sig_s * (max_mapped - min_mapped) + min_mapped)

def map_speed_deadzone_linear(speed_mps: float,
                              v_deadzone_mps: float = 0.8,
                              v_fullscale_mps: float = 1.5,
                              mapped_min: int = 40,
                              mapped_max: int = 127) -> int:
    v = abs(speed_mps)
    if v < v_deadzone_mps:
        return 0
    if v >= v_fullscale_mps:
        return mapped_max
    ratio = (v - v_deadzone_mps) / max(1e-6, (v_fullscale_mps - v_deadzone_mps))
    mapped = int(round(mapped_min + ratio * (mapped_max - mapped_min)))
    return max(0, min(mapped_max, mapped))

class TransceiverLatencyMonitor:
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
        self.total_failed = 0
        self.stats_lock = threading.Lock()
    def get_next_sequence_id(self):
        with self.stats_lock:
            seq = self.sequence_id
            self.sequence_id = (self.sequence_id + 1) & 0xFFFFFFFF
            return seq
    def add_pending_request(self, seq, send_time_e2e, send_time_serial, steering_angle, speed, trumpet_on, ros_time_sent=None):
        self.pending_requests[seq] = {
            'send_time_e2e': send_time_e2e,
            'send_time_serial': send_time_serial,
            'steering_angle': steering_angle,
            'speed': speed,
            'trumpet_on': trumpet_on,
            'ros_time_sent': ros_time_sent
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
        now = time.perf_counter()
        timed_out = []
        for seq, request_info in self.pending_requests.items():
            if now - request_info['send_time_e2e'] > self.request_timeout_sec:
                timed_out.append(seq)
        if timed_out:
            self.logger.warning(f"请求超时，序列号: {timed_out}")
            with self.stats_lock:
                for seq in timed_out:
                    if seq in self.pending_requests:
                        self.pending_requests.pop(seq)
                        self.total_failed += 1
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
            'total_failed': self.total_failed
        }

class EnhancedTimingLogger:
    """
    增强型 CSV 记录器：
    - 优先写入 ROS 时间（若可得），否则写 wall/perf 并附带锚点。
    - 兼容你分析脚本的 transceiver_latency_*.csv 列头。
    """
    def __init__(self, log_dir="logs", ros_clock_getter=None, logger=None):
        self.log_dir = log_dir
        os.makedirs(log_dir, exist_ok=True)
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        self.transceiver_csv_file = os.path.join(log_dir, f"transceiver_latency_{ts}.csv")
        self.timing_csv_file = os.path.join(log_dir, f"timing_log_{ts}.csv")
        self._csv_lock = threading.Lock()
        self.ros_clock_getter = ros_clock_getter
        self.logger = logger
        # 初始化 CSV
        with open(self.transceiver_csv_file, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow([
                'event_type','sequence_id',
                'pc_time','wall_time','ros_time',
                'delay_ms','nrf_latency_us',
                'steering_angle','speed','trumpet_on',
                'e2e_latency_ms','serial_latency_ms',
                'channel','meta'
            ])
        with open(self.timing_csv_file, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow([
                'timestamp','event_type','pc_time','arduino_time','delay_ms',
                'steering_angle','speed','mapped_steering','mapped_speed','reason'
            ])
        if logger:
            logger.info(f"Transceiver CSV: {self.transceiver_csv_file}")
            logger.info(f"Timing CSV: {self.timing_csv_file}")

    def _ros_time_now(self):
        try:
            if self.ros_clock_getter:
                return float(self.ros_clock_getter())
        except Exception:
            pass
        return None

    def log_timing_event(self, event_type, pc_time, arduino_time, delay_ms,
                         steering_angle=0.0, speed=0.0, mapped_steering=0.0, mapped_speed=0.0, reason=""):
        with self._csv_lock:
            try:
                with open(self.timing_csv_file, 'a', newline='', encoding='utf-8') as f:
                    writer = csv.writer(f)
                    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
                    writer.writerow([
                        ts, event_type, pc_time, arduino_time, delay_ms,
                        f"{steering_angle:.3f}", f"{speed:.3f}", mapped_steering, mapped_speed, reason
                    ])
            except Exception as e:
                if self.logger: self.logger.error(f"Error writing timing log: {e}")

    def log_transceiver_event(self, event_type, sequence_id=None, pc_time=None,
                              delay_ms=None, nrf_latency_us=None,
                              steering_angle=None, speed=None, trumpet_on=None,
                              e2e_latency_ms=None, serial_latency_ms=None,
                              wall_time=None, ros_time=None, channel=None, meta=None):
        wt = wall_time if wall_time is not None else time.time()
        rt = ros_time if ros_time is not None else self._ros_time_now()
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
                if self.logger: self.logger.error(f"Error writing transceiver log: {e}")

class IntegratedControlPublisher(Node):

    MODE_AUTO = 'AUTO'
    MODE_MANUAL = 'MANUAL'
    MODE_WHEEL = 'WHEEL'

    TIME_SYNC_HEADER = 0x43
    ACK_HEADER = 0x44
    ACK_RECEIVED = 0x10
    ACK_SENT = 0x11
    SYNC_FAILURE_HEADER = 0x45
    MSG_TYPE_COMMAND = 0x01
    MSG_TYPE_NRF_INIT = 0x02

    DECODING_STATUS_HEADER = 0x46
    PC_TO_ARDUINO_CMD = 0x70
    ARDUINO_TO_PC_RES = 0x71
    HDR_STATUS_REP = 0x60
    NRF_FAIL_FLAG = 0xFFFFFFFF

    WHEEL_DEVICE_NAME = "Logitech G29 Driving Force Racing Wheel"
    WHEEL_KEYWORDS = ["g29", "logitech", "wheel", "driving force"]

    def __init__(self):
        super().__init__('integrated_control_publisher_valid')

        self.stop_event = threading.Event()
        self.config = self._load_config()
        self._setup_logging()

        self.logger.info("=== Integrated Control Publisher (VALID, ROS-time unified) Starting ===")

        # 参数：串口 & 发送节流 & 符号约定
        self.declare_parameter('port', '/dev/ttyUSB0')
        self.declare_parameter('baudrate', 115200)
        self.declare_parameter('timeout', 0.5)
        self.declare_parameter('sync_max_attempts', 3)
        self.declare_parameter('sync_timeout', 0.1)
        self.declare_parameter('min_command_interval_ms', 20)
        self.declare_parameter('steer_sign', 1)  # 新增：统一转角符号，左正右负，默认 +1

        port = self.get_parameter('port').get_parameter_value().string_value
        baudrate = self.get_parameter('baudrate').get_parameter_value().integer_value
        timeout = self.get_parameter('timeout').get_parameter_value().double_value
        self.sync_max_attempts = self.get_parameter('sync_max_attempts').get_parameter_value().integer_value
        self.sync_timeout = self.get_parameter('sync_timeout').get_parameter_value().double_value
        self.min_command_interval = self.get_parameter('min_command_interval_ms').get_parameter_value().integer_value / 1000.0
        self.steer_sign = int(self.get_parameter('steer_sign').get_parameter_value().integer_value)
        if self.steer_sign not in (-1, 1):
            self.steer_sign = 1

        # 统一 ROS 时间获取函数，供 Logger 调用
        self._ros_time_fn = lambda: self.get_clock().now().nanoseconds * 1e-9
        self.enhanced_timing_logger = EnhancedTimingLogger(
            log_dir=self.config['logging']['log_dir'],
            ros_clock_getter=self._ros_time_fn,
            logger=self.logger
        )
        self.timing_log_path = self.enhanced_timing_logger.timing_csv_file

        self._init_interpolator()
        self._init_transceiver_monitor()
        self._init_v2r_latency()

        self.log_lock = threading.Lock()
        self.stop_flag = False

        # 状态
        self.pre_steering_tire_angle = 0.0
        self.pre_speed = 0.0
        self.data_queue = queue.Queue()
        self.cmd_lock = threading.Lock()
        self.steering_angle_deg = 0.0
        self.speed = 0.0
        self.mode = self.MODE_AUTO
        self.mode_lock = threading.RLock()
        self.last_wheel_status_log = 0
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

        self.last_command_store = {}
        self.last_command_lock = threading.Lock()
        self.last_sent_commands = {'steering_angle_deg': None, 'speed': None}
        self.last_command_send_time = 0

        # 方向盘设备与按键
        self.wheel_device = None
        self.wheel_thread = None
        self.wheel_lock = threading.Lock()
        self.wheel_values = {'wheel': 33000, 'Accelerater': 255, 'Brake': 255, 'Gear_Forward': 0, 'Gear_Push_Back': 0}
        self.last_wheel_values = self.wheel_values.copy()
        self.gear_direction = 1
        self.trumpet_active = False
        self.trumpet_timer = None
        self.key_state = set()
        self.r2_button_codes = [294]
        self.r2_button_detected = False

        # 串口
        try:
            self.ser = serial.Serial(port, baudrate, timeout=timeout)
            if self.ser.is_open:
                self.logger.info(f"Opened serial port: {port}")
            else:
                raise Exception(f"Unable to open serial port: {port}")
        except Exception as e:
            self.logger.error(f"Error opening serial port: {e}")
            sys.exit(1)

        time.sleep(2)

        # /clock 订阅（此版本仅用来确保 ROS 时钟可用；时间直接用 rclpy now）
        self.clock_subscription = self.create_subscription(Clock, '/clock', self._clock_cb, 10)
        self._ros_anchor_set = False

        # 事件映射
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

        # Arduino 就绪
        if self._wait_for_arduino_ready():
            self.logger.info("Arduino ready (nRF initialized).")
        else:
            self.logger.warning("Arduino init failed, continue running.")

        self.logger.info(f"Current mode: {self.mode}; steer_sign={self.steer_sign} (left-positive)")

        # 线程
        self.read_thread = threading.Thread(target=self.read_from_serial, daemon=True)
        self.read_thread.start()

        self.transceiver_stats_thread = threading.Thread(target=self._transceiver_stats_reporter, daemon=True)
        self.transceiver_stats_thread.start()

        self.keyboard_thread = threading.Thread(target=self.keyboard_input_listener, daemon=True)
        self.keyboard_thread.start()

        # 订阅 Autoware 控制命令
        self.subscription = self.create_subscription(
            AckermannControlCommand,
            '/control/command/control_cmd',
            self.listener_callback,
            10
        )

        self.sync_time_thread = threading.Thread(target=self.periodic_time_sync, daemon=True)
        self.sync_time_thread.start()

        self.init_wheel_device()

        self.wheel_status_thread = threading.Thread(target=self.check_wheel_status, daemon=True)
        self.wheel_status_thread.start()

        self.r2_detect_thread = threading.Thread(target=self.r2_button_detection, daemon=True)
        self.r2_detect_thread.start()

        # 开环测试
        self.test_running = False
        self.test_stop_event = threading.Event()
        self.open_loop_test_thread = None

        self.logger.info("Sending initial stop command")
        self.send_stop_command()

    def _clock_cb(self, msg: Clock):
        if not self._ros_anchor_set:
            ros_time_now = msg.clock.sec + msg.clock.nanosec * 1e-9
            self._ros_anchor_set = True
            self.logger.info(f"/clock active, ros_time first seen={ros_time_now:.9f}")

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

    def _init_v2r_latency(self):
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
        self.v2r_scheduler_thread = threading.Thread(target=self._v2r_scheduler_loop, daemon=True)
        self.v2r_scheduler_thread.start()
        self.logger.info(f"V2R latency injection: mode={self.v2r_params['mode']}, delay={self.v2r_params['delay_ms']}ms, jitter={self.v2r_params['jitter_ms']}ms")

    def _sample_v2r_delay_ms(self):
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

    # =========================
    # 统一 ROS 时间写 CSV 的关键函数
    # =========================
    def _ros_time_now(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _build_nrf_payload(self, steering_angle, speed, trumpet_on):
        abs_angle = abs(steering_angle)
        p_val = self.interpolator.get_p(abs_angle)
        mapped_steering = int(120 + (p_val if steering_angle >= 0 else -p_val))
        mapped_steering = clamp(mapped_steering, 0, 255)

        abs_speed = abs(speed)
        mapped_val = map_speed_sigmoid(abs_speed)
        mapped_speed = int(128 + (mapped_val if speed >= 0 else -mapped_val))
        mapped_speed = clamp(mapped_speed, 0, 255)

        tx_buf = bytearray(10)
        tx_buf[0] = 0x55
        tx_buf[1] = 0x7E
        tx_buf[2] = 0x01
        tx_buf[3] = mapped_steering & 0xFF
        tx_buf[4] = 0x01 if trumpet_on else 0x00
        tx_buf[5] = mapped_speed & 0xFF
        tx_buf[6] = 0x00
        checksum = 0
        for i in range(2, 7):
            checksum ^= tx_buf[i]
        tx_buf[7] = checksum
        tx_buf[8] = 0x7E
        tx_buf[9] = 0x55
        return bytes(tx_buf), mapped_steering, mapped_speed

    def _calculate_xor_checksum(self, data: bytes) -> int:
        chk = 0
        for b in data:
            chk ^= b
        return chk

    def _wait_for_arduino_ready(self, timeout_sec=5.0):
        self.logger.info("等待 Arduino 就绪...")
        t0 = time.time()
        buf = bytearray()
        while time.time() - t0 < timeout_sec:
            if self.ser.in_waiting > 0:
                buf.extend(self.ser.read(self.ser.in_waiting))
                idx = buf.find(bytes([self.HDR_STATUS_REP]))
                if idx != -1 and len(buf) >= idx + 4:
                    frame = buf[idx:idx+4]
                    hdr, plen, payload, chk = frame[0], frame[1], frame[2], frame[3]
                    if plen == 1:
                        chk_calc = (hdr ^ plen) ^ self._calculate_xor_checksum(bytes([payload]))
                        if chk_calc == chk:
                            if payload == 0x01:
                                return True
                            else:
                                return False
            time.sleep(0.01)
        return False

    # ============ 关键：发送命令并记录多版本事件（AUTOWARE_CB 已在回调里） ============
    def _send_transceiver_command(self, steering_angle, speed, trumpet_on, force_send=False, channel=None, meta=None):
        current_monotonic_time = time.monotonic()
        if not force_send and (current_monotonic_time - self.last_command_send_time < self.min_command_interval):
            return False
        try:
            # PC 意图时刻（靠近上层控制发生）
            pc_intent_time = time.perf_counter()
            ros_now = self._ros_time_now()

            # 记录 CMD_SENT（尽早）
            self.enhanced_timing_logger.log_transceiver_event(
                event_type="CMD_SENT",
                sequence_id=None,
                pc_time=pc_intent_time,
                steering_angle=steering_angle,
                speed=speed,
                trumpet_on=trumpet_on,
                wall_time=time.time(),
                ros_time=ros_now,
                channel=channel, meta=meta
            )

            # 构建帧
            nrf_payload, mapped_steering, mapped_speed = self._build_nrf_payload(steering_angle, speed, trumpet_on)
            seq = self.transceiver_monitor.get_next_sequence_id()
            pc_payload = struct.pack('<I', seq) + nrf_payload
            hdr = self.PC_TO_ARDUINO_CMD
            plen = len(pc_payload)
            chk_final = (hdr ^ plen) ^ self._calculate_xor_checksum(pc_payload)
            frame = struct.pack('<BB', hdr, plen) + pc_payload + struct.pack('<B', chk_final)

            send_time_serial = time.perf_counter()

            # 记录 pending，附带 ros_time_sent
            self.transceiver_monitor.add_pending_request(
                seq, pc_intent_time, send_time_serial, steering_angle, speed, trumpet_on, ros_time_sent=ros_now
            )

            # 写串口
            self.ser.write(frame)
            self.last_command_send_time = current_monotonic_time

            # V2R 队列出队时也会记录 V2R_DEQUEUED_SEND（见调度器），此处仅发射帧
            self.log_timing_event("CMD_SENT", self.get_timestamp(), 0, 0, steering_angle, speed, mapped_steering, mapped_speed)

            if self.mode == self.MODE_WHEEL:
                self.logger.debug(f"Transceiver send: seq={seq}, angle={steering_angle:.3f}, speed={speed:.3f}, horn={'on' if trumpet_on else 'off'}")
            else:
                self.logger.info(f"Transceiver send: seq={seq}, angle={steering_angle:.3f}, speed={speed:.3f}, horn={'on' if trumpet_on else 'off'}")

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
            now_ros = self._ros_time_now()
            # CMD_RECEIVED（Arduino响应已回到PC）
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
                wall_time=now_wall,
                ros_time=now_ros
            )
            # CMD_SENT_BY_NRF（无线发射确认）
            if result['success']:
                self.enhanced_timing_logger.log_transceiver_event(
                    event_type="CMD_SENT_BY_NRF",
                    sequence_id=seq,
                    pc_time=time.perf_counter(),
                    delay_ms=result['e2e_latency_ms'],
                    nrf_latency_us=result['nrf_latency_us'],
                    steering_angle=result['request_info']['steering_angle'],
                    speed=result['request_info']['speed'],
                    trumpet_on=result['request_info']['trumpet_on'],
                    e2e_latency_ms=result['e2e_latency_ms'],
                    serial_latency_ms=result['serial_latency_ms'],
                    wall_time=time.time(),
                    ros_time=self._ros_time_now()
                )
                self.log_timing_event("CMD_SENT_BY_NRF", self.get_timestamp(), 0, result['e2e_latency_ms'],
                                      result['request_info']['steering_angle'], result['request_info']['speed'])
            else:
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
                    wall_time=time.time(),
                    ros_time=self._ros_time_now()
                )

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
            os.makedirs(os.path.dirname(config_path), exist_ok=True)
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
        log_dir = self.config['logging']['log_dir']
        os.makedirs(log_dir, exist_ok=True)
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        comm_log_filename = os.path.join(log_dir, f"comm_details_{ts}.log")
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

    def _enqueue_v2r_cmd(self, steering_deg, speed, channel=None, meta=None):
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
        while not self.stop_event.is_set():
            now = time.monotonic()
            job = None
            with self.v2r_lock:
                if self.v2r_heap and self.v2r_heap[0][0] <= now:
                    _, _, job = heapq.heappop(self.v2r_heap)
            if job:
                # 记录 V2R_DEQUEUED_SEND（作为输入事件之一）
                self.enhanced_timing_logger.log_transceiver_event(
                    event_type="V2R_DEQUEUED_SEND",
                    sequence_id=None,
                    pc_time=time.perf_counter(),
                    steering_angle=job['steer'],
                    speed=job['speed'],
                    trumpet_on=self.trumpet_active,
                    wall_time=time.time(),
                    ros_time=self._ros_time_now(),
                    channel=job.get('channel'),
                    meta=job.get('meta')
                )
                self._send_transceiver_command(job['steer'], job['speed'], self.trumpet_active,
                                               channel=job.get('channel'), meta=job.get('meta'))
                self.log_timing_event("V2R_DEQUEUED_SEND", self.get_timestamp(), 0, job['inj_ms'],
                                      job['steer'], job['speed'])
            else:
                self.stop_event.wait(0.001)

    # ============ 开环测试，仅记录 meta begin/end 事件（含 ros_time） ============
    def _emit_meta_event(self, etype, channel, meta):
        self.enhanced_timing_logger.log_transceiver_event(
            event_type=etype,
            sequence_id=None,
            pc_time=time.perf_counter(),
            wall_time=time.time(),
            ros_time=self._ros_time_now(),
            channel=channel,
            meta=meta
        )

    def start_open_loop_test(self, channel='steer'):
        if self.test_running:
            self.logger.warning("Open-loop test already running")
            return
        self.test_running = True
        self.test_stop_event.clear()
        with self.mode_lock:
            self.mode = self.MODE_MANUAL
        self.logger.info(f"Open-loop test starting on channel={channel}")
        self.open_loop_test_thread = threading.Thread(target=self.run_open_loop_tests, args=(channel,), daemon=True)
        self.open_loop_test_thread.start()

    def stop_open_loop_test(self):
        if not self.test_running:
            self.logger.info("No open-loop test is running.")
            return
        self.logger.info("Stopping open-loop test...")
        self.test_stop_event.set()
        if self.open_loop_test_thread:
            self.open_loop_test_thread.join(timeout=3.0)
        self.test_running = False
        self.send_stop_command(force_send=True)
        self.logger.info("Open-loop test stopped")

    def run_open_loop_tests(self, channel='steer'):
        try:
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
            self.send_stop_command(force_send=True)
            self.test_running = False
            self.logger.info("Open-loop test finished")

    def _run_steer_step_plan(self, session_id):
        speed_const = STEER_TEST_SPEED_MPS
        step_deg_seq = [10.0, 0.0, -10.0, 0.0]
        hold_sec = 3.5
        repeats = 3
        meta_header = f"session={session_id};plan=steer_step;speed={speed_const}"
        self._emit_meta_event("TEST_SESSION_BEGIN", "steer", meta_header)
        self._emit_meta_event("TEST_SEG_BEGIN", "steer", f"{meta_header};seg=hold_speed")
        t0 = time.monotonic()
        while time.monotonic() - t0 < 2.0 and not self.test_stop_event.is_set():
            self._send_transceiver_command(0.0, speed_const, self.trumpet_active, channel='steer', meta='hold_speed')
            time.sleep(self.min_command_interval)
        self._emit_meta_event("TEST_SEG_END", "steer", f"{meta_header};seg=hold_speed")
        for rep in range(repeats):
            for idx, deg in enumerate(step_deg_seq):
                seg_meta = f"{meta_header};rep={rep+1};step={idx+1};deg={deg}"
                self._emit_meta_event("TEST_SEG_BEGIN", "steer", seg_meta)
                t0 = time.monotonic()
                while time.monotonic() - t0 < hold_sec and not self.test_stop_event.is_set():
                    self._send_transceiver_command(deg, speed_const, self.trumpet_active, channel='steer', meta=seg_meta)
                    time.sleep(self.min_command_interval)
                self._emit_meta_event("TEST_SEG_END", "steer", seg_meta)
        self._emit_meta_event("TEST_SEG_BEGIN", "steer", f"{meta_header};seg=stop")
        t0 = time.monotonic()
        while time.monotonic() - t0 < 1.0 and not self.test_stop_event.is_set():
            self._send_transceiver_command(0.0, 0.0, self.trumpet_active, channel='steer', meta='stop')
            time.sleep(self.min_command_interval)
        self._emit_meta_event("TEST_SEG_END", "steer", f"{meta_header};seg=stop")
        self._emit_meta_event("TEST_SESSION_END", "steer", meta_header)

    def _run_long_step_plan(self, session_id):
        steer_const = 0.0
        step_speed_seq = list(LONG_TEST_STEP_SEQ_MPS)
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
        self._emit_meta_event("TEST_SEG_BEGIN", "long", f"{meta_header};seg=stop")
        t0 = time.monotonic()
        while time.monotonic() - t0 < 1.0 and not self.test_stop_event.is_set():
            self._send_transceiver_command(0.0, 0.0, self.trumpet_active, channel='long', meta='stop')
            time.sleep(self.min_command_interval)
        self._emit_meta_event("TEST_SEG_END", "long", f"{meta_header};seg=stop")
        self._emit_meta_event("TEST_SESSION_END", "long", meta_header)

    def _run_steer_sine_sweep(self, session_id):
        speed_const = STEER_SINE_SPEED_MPS
        amp_deg = 5.0
        freqs = [0.2, 0.5, 1.0, 1.5, 2.0]
        seg_dur = 6.0
        meta_header = f"session={session_id};plan=steer_sine;speed={speed_const};amp={amp_deg}"
        self._emit_meta_event("TEST_SESSION_BEGIN", "steer", meta_header)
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
        self._emit_meta_event("TEST_SEG_BEGIN", "steer", f"{meta_header};seg=stop")
        t0 = time.monotonic()
        while time.monotonic() - t0 < 1.0 and not self.test_stop_event.is_set():
            self._send_transceiver_command(0.0, 0.0, self.trumpet_active, channel='steer', meta='stop')
            time.sleep(self.min_command_interval)
        self._emit_meta_event("TEST_SEG_END", "steer", f"{meta_header};seg=stop")
        self._emit_meta_event("TEST_SESSION_END", "steer", meta_header)

    # ============ Wheel 相关：统一符号为左正 ============
    def r2_button_detection(self):
        time.sleep(5)
        if not self.r2_button_detected and self.wheel_device:
            self.logger.info("Starting R2 button auto-detection process...")
            start_time = time.monotonic()
            button_counts = {}
            detected = False
            while time.monotonic() - start_time < 15 and not self.stop_event.is_set() and not detected:
                try:
                    event = self.wheel_device.read_one()
                    if event and event.type == ecodes.EV_KEY and event.value == 1:
                        button_counts[event.code] = button_counts.get(event.code, 0) + 1
                        if 290 <= event.code <= 315 and button_counts[event.code] >= 3:
                            with self.mode_lock:
                                old_r2_codes = [code for code, info in self.EVENT_CODE_TO_KEY[ecodes.EV_KEY].items()
                                                if info.get("name") == "R2"]
                                for code in old_r2_codes:
                                    if code in self.EVENT_CODE_TO_KEY[ecodes.EV_KEY]:
                                        del self.EVENT_CODE_TO_KEY[ecodes.EV_KEY][code]
                                self.EVENT_CODE_TO_KEY[ecodes.EV_KEY][event.code] = {
                                    "name": "R2",
                                    "meaning": "TO_WHEEL switch to wheel",
                                    "func": self.switch_to_wheel_mode
                                }
                                self.r2_button_codes = [event.code]
                                self.r2_button_detected = True
                                detected = True
                    time.sleep(0.01)
                except Exception as e:
                    self.logger.error(f"R2 button detection error: {e}")
                    time.sleep(0.1)

    def init_nrf_communication(self):
        try:
            self.logger.info("Starting legacy nRF communication initialization...")
            current_time = self.get_timestamp()
            packed_payload = struct.pack('<BIffB', self.MSG_TYPE_NRF_INIT, current_time, 0.0, 0.0, 0x00)
            checksum = 0
            for byte_val in packed_payload:
                checksum ^= byte_val
            complete_msg = bytes([0x42]) + packed_payload + bytes([checksum])
            self.ser.write(complete_msg)
            self.ser.flush()
            self.last_command_send_time = time.monotonic()
            time.sleep(0.5)
            if self.ser.in_waiting > 0:
                _ = self.ser.read(self.ser.in_waiting)
            return True
        except Exception as e:
            self.logger.error(f"Error initializing legacy nRF communication: {e}")
            return False

    def check_wheel_status(self):
        self.logger.info("Steering wheel status check thread started")
        while not self.stop_event.is_set():
            if hasattr(self, 'wheel_thread') and self.wheel_thread is not None:
                if not self.wheel_thread.is_alive():
                    self.logger.warning("Wheel thread stopped. Re-init...")
                    self.init_wheel_device()
            else:
                self.logger.warning("Wheel thread not initialized. Init...")
                self.init_wheel_device()
            time.sleep(30)

    def init_wheel_device(self):
        try:
            self.logger.info("Initializing wheel device...")
            device_path = self.find_wheel_device()
            if device_path:
                try:
                    if self.wheel_device and self.wheel_device.path != device_path:
                        try:
                            self.wheel_device.close()
                        except Exception as e:
                            self.logger.warning(f"Error closing old wheel device: {e}")
                    if not self.wheel_device or self.wheel_device.path != device_path:
                        self.wheel_device = evdev.InputDevice(device_path)
                        self.logger.info(f"Wheel device: {self.wheel_device.name} ({self.wheel_device.path})")
                    if self.wheel_thread and self.wheel_thread.is_alive():
                        self.logger.info("Old wheel thread still running; starting new listener.")
                    self.wheel_thread = threading.Thread(target=self.wheel_event_listener, daemon=True)
                    self.wheel_thread.start()
                except Exception as e:
                    self.logger.error(f"Error initializing wheel device instance: {e}", exc_info=True)
                    self.wheel_device = None
            else:
                self.logger.warning(f"Cannot find wheel device: {self.WHEEL_DEVICE_NAME}")
                self.wheel_device = None
        except Exception as e:
            self.logger.error(f"Error initializing wheel device: {e}", exc_info=True)

    def find_wheel_device(self):
        try:
            devices = evdev.list_devices()
            if not devices:
                self.logger.warning("No input devices found (evdev).")
                return None
            for path in devices:
                try:
                    device = evdev.InputDevice(path)
                    if self.WHEEL_DEVICE_NAME.lower() in device.name.lower():
                        return path
                    for keyword in self.WHEEL_KEYWORDS:
                        if keyword.lower() in device.name.lower():
                            return path
                except Exception:
                    pass
        except Exception as e:
            self.logger.error(f"Error listing evdev devices: {e}")
        return None

    def wheel_event_listener(self):
        self.logger.info("Wheel event listening thread started")
        if not self.wheel_device:
            self.logger.error("Wheel device not initialized, exiting wheel listener.")
            return
        try:
            for event in self.wheel_device.read_loop():
                if self.stop_event.is_set():
                    break
                if event.type == ecodes.EV_ABS:
                    if event.code in self.EVENT_CODE_TO_KEY[ecodes.EV_ABS]:
                        control = self.EVENT_CODE_TO_KEY[ecodes.EV_ABS][event.code]
                        with self.wheel_lock:
                            if self.wheel_values.get(control["name"]) != event.value:
                                self.wheel_values[control["name"]] = event.value
                        # 在 update_wheel_control 统一处理
                elif event.type == ecodes.EV_KEY:
                    if event.value == 1 and event.code in self.EVENT_CODE_TO_KEY[ecodes.EV_KEY]:
                        control = self.EVENT_CODE_TO_KEY[ecodes.EV_KEY][event.code]
                        if "func" in control:
                            if "ENTER" in control["name"]:
                                self.handle_enter_button()
                            else:
                                control["func"]()
                    elif event.value == 0 and event.code in self.EVENT_CODE_TO_KEY[ecodes.EV_KEY]:
                        control = self.EVENT_CODE_TO_KEY[ecodes.EV_KEY][event.code]
                        if "ENTER" in control["name"]:
                            self.release_trumpet()
                if self.mode == self.MODE_WHEEL:
                    self.update_wheel_control(force_send=True)
        except OSError as e:
            self.logger.error(f"Wheel read error: {e}")
            self.wheel_device = None
        except Exception as e:
            self.logger.error(f"Wheel listener unknown error: {e}", exc_info=True)
        finally:
            self.logger.info("Wheel event listening thread ended")

    def handle_enter_button(self):
        self.logger.info("Horn ON")
        with self.wheel_lock:
            self.trumpet_active = True
        self._send_current_state_with_horn(True)

    def release_trumpet(self):
        self.logger.info("Horn OFF")
        with self.wheel_lock:
            self.trumpet_active = False
        self._send_current_state_with_horn(False)

    def _send_current_state_with_horn(self, active: bool):
        with self.wheel_lock:
            mode = self.mode
            if mode == self.MODE_WHEEL:
                wheel_raw = self.wheel_values.get('wheel', 33000)
                accel_raw = self.wheel_values.get('Accelerater', 255)
                brake_raw = self.wheel_values.get('Brake', 255)
                angle = self.map_wheel(wheel_raw) * self.steer_sign
                accel_mapped = self.map_accelerator(accel_raw)
                brake_mapped = self.map_brake(brake_raw)
                speed = 0.0
                if brake_mapped > 0.05:
                    speed = -brake_mapped * 1.0
                elif accel_mapped > 0.05:
                    speed = accel_mapped * 1.8
                speed *= self.gear_direction
            else:
                angle = self.steering_angle_deg * self.steer_sign
                speed = self.speed
        self._send_transceiver_command(angle, speed, active, force_send=True)

    def update_wheel_control(self, force_send=False):
        if self.mode != self.MODE_WHEEL:
            return
        with self.wheel_lock:
            wheel_raw = self.wheel_values.get('wheel', 33000)
            accel_raw = self.wheel_values.get('Accelerater', 255)
            brake_raw = self.wheel_values.get('Brake', 255)
            current_steering_angle = self.map_wheel(wheel_raw) * self.steer_sign  # 左正
            accel_mapped = self.map_accelerator(accel_raw)
            brake_mapped = self.map_brake(brake_raw)
            current_speed = 0.0
            if brake_mapped > 0.05:
                current_speed = -brake_mapped * 1.0
            elif accel_mapped > 0.05:
                current_speed = accel_mapped * 1.8
            current_speed *= self.gear_direction
            current_speed = round(clamp(current_speed, -1.8, 1.8), 3)
            current_steering_angle = round(current_steering_angle, 3)
        self.steering_angle_deg = current_steering_angle
        self.speed = current_speed
        value_changed = (self.last_sent_commands['speed'] != current_speed or
                         self.last_sent_commands['steering_angle_deg'] != current_steering_angle)
        if value_changed or force_send:
            self.logger.info(f"Wheel: angle={current_steering_angle}deg, speed={current_speed}m/s, gear={self.gear_direction}, horn={'on' if self.trumpet_active else 'off'}")
            self._send_transceiver_command(current_steering_angle, current_speed, self.trumpet_active, force_send)

    def map_wheel(self, value):
        # 将右转—原厂编码方向映射为角度，并定义左转为正：normalization 使 value>32767 为右，最终返回左正（乘 steer_sign 在上层统一）
        normalized_pos = (value - 32767.0) / 32768.0
        normalized_pos = clamp(normalized_pos, -1.0, 1.0)
        steering_angle = normalized_pos * 25.0  # 右正左负
        # 注意：上层统一乘 steer_sign，若 steer_sign=+1 则左正需反号，此处保持车机原始映射，避免双重不一致
        # 为了直观，还是直接改为左正：反号
        return -steering_angle  # 左正

    def map_brake(self, value):
        normalized = (255.0 - value) / 255.0
        mapped_value = clamp(normalized, 0.0, 1.0)
        return mapped_value ** 1.5

    def map_accelerator(self, value):
        normalized = (255.0 - value) / 255.0
        mapped_value = clamp(normalized, 0.0, 1.0)
        return mapped_value ** 1.5

    def set_forward_gear(self):
        self.logger.info("Gear: forward")
        self.gear_direction = -1

    def set_reverse_gear(self):
        self.logger.info("Gear: reverse")
        self.gear_direction = 1

    def switch_to_wheel_mode(self):
        with self.mode_lock:
            if self.mode == self.MODE_WHEEL:
                return
            prev_mode = self.mode
            self.mode = self.MODE_WHEEL
            self.logger.info(f"Switched to WHEEL mode (from {prev_mode}), steer_sign={self.steer_sign}")
            self.send_stop_command(force_send=True)
            self.last_sent_commands.update({'speed': None, 'steering_angle_deg': None})
            self.gear_direction = 0
            self.release_trumpet()
            self.update_wheel_control(force_send=True)

    def switch_to_auto_mode(self):
        with self.mode_lock:
            if self.mode == self.MODE_AUTO:
                return
            prev_mode = self.mode
            self.mode = self.MODE_AUTO
            self.logger.info(f"Switched to AUTO mode (from {prev_mode})")
            self.send_stop_command(force_send=True)
            self.last_sent_commands.update({'speed': None, 'steering_angle_deg': None})

    def keyboard_input_listener(self):
        self.logger.debug("Keyboard listener started")
        listener = keyboard.Listener(on_press=self.on_press, on_release=self.on_release)
        listener.start()
        self.logger.info("Keyboard hints: ESC exit; Space stop; F1 stop test; F2 steer test; F3 long test; F4 sine test.")
        self.stop_event.wait()
        listener.stop()
        self.logger.info("Keyboard listener stopped.")

    def on_press(self, key):
        if self.stop_event.is_set(): return
        try:
            key_char = getattr(key, 'char', None)
            if key == keyboard.Key.space:
                self.logger.info("Space: stop command")
                self.send_stop_command(force_send=True)
                with self.cmd_lock:
                    self.speed = 0.0
                    self.steering_angle_deg = 0.0
            elif key == keyboard.Key.f1:
                self.logger.info("F1: Stop open-loop test")
                self.stop_open_loop_test()
            elif key == keyboard.Key.f2:
                self.logger.info("F2: Start STEER test")
                self.start_open_loop_test(channel='steer')
            elif key == keyboard.Key.f3:
                self.logger.info("F3: Start LONG test")
                self.start_open_loop_test(channel='long')
            elif key == keyboard.Key.f4:
                self.logger.info("F4: Start STEER sine sweep")
                self.start_open_loop_test(channel='sine')
            elif key == keyboard.Key.f5:
                self.logger.info("F5: Manual time sync")
                self.sync_attempts = 0
                self.sync_failed = False
                self.sync_failure_count = 0
                self.sync_time()
            elif key == keyboard.Key.f6:
                self.logger.info("F6: Legacy nRF init")
                self.init_nrf_communication()
            elif key == keyboard.Key.f7:
                self.logger.info("F7: Wheel mode")
                self.switch_to_wheel_mode()
            elif key == keyboard.Key.f8:
                self.logger.info("F8: Auto mode")
                self.switch_to_auto_mode()
            elif key == keyboard.Key.f9:
                self.logger.info("F9: Sim R2 to wheel mode")
                self.switch_to_wheel_mode()
            elif key == keyboard.Key.f10:
                self.handle_enter_button()
            elif key == keyboard.Key.f11:
                self.release_trumpet()
            elif key == keyboard.Key.f12:
                with self.wheel_lock:
                    self.logger.info(f"Wheel values: {self.wheel_values}")
                    self.logger.info(f"Current speed: {self.speed}, steering: {self.steering_angle_deg}, horn: {self.trumpet_active}")
                stats = self.transceiver_monitor.get_stats_and_clear()
                self.logger.info(f"Transceiver stats: sent={stats['total_sent']}, success={stats['total_success']}, failed={stats['total_failed']}")
            elif key_char:
                self.key_state.add(key_char.lower())
                if key_char.lower() == 'm':
                    self.toggle_mode()
        except Exception as e:
            self.logger.error(f"Error handling key press: {e}")

    def on_release(self, key):
        if self.stop_event.is_set(): return
        try:
            key_char = getattr(key, 'char', None)
            if key_char:
                self.key_state.discard(key_char.lower())
            if key == keyboard.Key.esc:
                self.logger.info("ESC: exit...")
                self.stop_open_loop_test()
                self.stop_event.set()
                rclpy.shutdown()
        except Exception as e:
            self.logger.error(f"Error handling key release: {e}")

    def toggle_mode(self):
        with self.mode_lock:
            prev_mode = self.mode
            if self.mode == self.MODE_AUTO:
                self.mode = self.MODE_MANUAL
                self.logger.info(f"Switched to MANUAL (from {prev_mode})")
            elif self.mode == self.MODE_MANUAL:
                self.mode = self.MODE_AUTO
                self.logger.info(f"Switched to AUTO (from {prev_mode})")
            else:
                self.mode = self.MODE_AUTO
                self.logger.info(f"Switched to AUTO (from {prev_mode})")
            self.send_stop_command(force_send=True)
            self.last_sent_commands.update({'speed': None, 'steering_angle_deg': None})
            with self.cmd_lock:
                self.speed = 0.0
                self.steering_angle_deg = 0.0

    def periodic_time_sync(self):
        while not self.stop_event.is_set():
            if self.sync_failed:
                self.logger.error("Time sync failures exceeded. Safety stop and switch to MANUAL.")
                self.safety_stop_and_switch_to_manual()
                self.sync_failed = False
                self.sync_attempts = 0
                self.sync_failure_count = 0
                self.stop_event.wait(5.0)
            else:
                self.sync_time()
            self.stop_event.wait(10.0)

    def safety_stop_and_switch_to_manual(self):
        self.logger.warning("Safety stop -> MANUAL")
        self.send_stop_command(force_send=True)
        with self.mode_lock:
            if self.mode != self.MODE_MANUAL:
                self.mode = self.MODE_MANUAL
                with self.cmd_lock:
                    self.speed = 0.0
                    self.steering_angle_deg = 0.0
                self.last_sent_commands.update({'speed': None, 'steering_angle_deg': None})
        self.log_timing_event("SAFETY_STOP_SYNC_FAIL", self.get_timestamp(), 0, 0, 0, 0)

    def get_timestamp(self):
        return int(time.time() * 1000) - self.time_base

    def log_timing_event(self, *args, **kwargs):
        if hasattr(self, 'enhanced_timing_logger'):
            self.enhanced_timing_logger.log_timing_event(*args, **kwargs)

    def sync_time(self):
        if self.stop_event.is_set(): return
        with self.time_sync_lock:
            if self.sync_attempts >= self.sync_max_attempts:
                self.logger.warning(f"Reached maximum sync attempts ({self.sync_attempts}), giving up.")
                self.sync_failed = True
                return
            self.sync_attempts += 1
            current_time_ms = self.get_timestamp()
            hdr = self.TIME_SYNC_HEADER
            payload = struct.pack('<I', current_time_ms)
            plen = len(payload)
            chk = (hdr ^ plen) ^ self._calculate_xor_checksum(payload)
            frame = struct.pack('<BB', hdr, plen) + payload + struct.pack('<B', chk)
            try:
                self.ser.write(frame)
                self.ser.flush()
                self.logger.info(f"Sent time sync request: {current_time_ms} ms (attempt {self.sync_attempts}/{self.sync_max_attempts})")
                self.log_timing_event("SYNC_REQUEST_SENT", current_time_ms, 0, 0)
                self.last_sync_time = current_time_ms
                self.command_timestamps['sync_request_sent_at'] = time.monotonic()
            except Exception as e:
                self.logger.error(f"Error sending time sync request: {e}")

    def handle_sync_timeout(self):
        with self.time_sync_lock:
            if self.sync_attempts >= self.sync_max_attempts:
                self.logger.error(f"Time sync timeout, attempts: {self.sync_attempts}/{self.sync_max_attempts}")
                self.sync_failed = True
                self.log_timing_event("SYNC_TIMEOUT", self.last_sync_time, 0, 0, reason="Max attempts reached")

    def calculate_checksum_with_timestamp(self, msg_type, timestamp, steering_tire_angle, speed):
        data = struct.pack('<BIff', msg_type, timestamp, steering_tire_angle, speed)
        checksum = 0
        for byte_val in data:
            checksum ^= byte_val
        return checksum

    # ============ Autoware 回调：新增 AUTOWARE_CB 事件（ROS 时间） ============
    def listener_callback(self, msg: AckermannControlCommand):
        with self.mode_lock:
            if self.mode != self.MODE_AUTO:
                return

        # 角度采用左正：Autoware 的 steering_tire_angle 约定通常左正，保留 steer_sign 以快速验证
        steering_tire_angle_deg = round(math.degrees(msg.lateral.steering_tire_angle), 3) * self.steer_sign
        current_speed = round(msg.longitudinal.speed, 3)

        # 记录 AUTOWARE_CB（作为最靠近控制意图的事件）
        self.enhanced_timing_logger.log_transceiver_event(
            event_type="AUTOWARE_CB",
            sequence_id=None,
            pc_time=time.perf_counter(),
            steering_angle=steering_tire_angle_deg,
            speed=current_speed,
            trumpet_on=self.trumpet_active,
            wall_time=time.time(),
            ros_time=self._ros_time_now(),
            channel='auto',
            meta='autoware_callback'
        )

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
                self._enqueue_v2r_cmd(steering_tire_angle_deg, current_speed, channel='auto', meta='autoware_v2r')
            else:
                self._send_transceiver_command(steering_tire_angle_deg, current_speed, self.trumpet_active, channel='auto', meta='autoware_direct')

    def send_command(self, steering_angle_deg, speed, force_send=False):
        return self._send_transceiver_command(steering_angle_deg, speed, self.trumpet_active, force_send)

    def send_stop_command(self, force_send=False):
        self.logger.warning("Stop command")
        stopped = self.send_command(0.0, 0.0, force_send=force_send)
        if stopped:
            with self.cmd_lock:
                self.pre_steering_tire_angle = 0.0
                self.pre_speed = 0.0
                self.steering_angle_deg = 0.0
                self.speed = 0.0

    # ============ 串口接收 ============
    def read_from_serial(self):
        self.logger.debug("Serial reading thread started")
        buffer = bytearray()
        while not self.stop_event.is_set() and self.ser and self.ser.is_open:
            try:
                if self.ser.in_waiting > 0:
                    data_chunk = self.ser.read(self.ser.in_waiting)
                    buffer.extend(data_chunk)
                while True:
                    processed = False
                    if not buffer:
                        break
                    header = buffer[0]
                    if header == self.ARDUINO_TO_PC_RES:
                        if len(buffer) < 2: break
                        plen = buffer[1]
                        if len(buffer) < 2 + plen + 1: break
                        frame = buffer[:2 + plen + 1]
                        buffer = buffer[2 + plen + 1:]
                        hdr, plen_check = frame[0], frame[1]
                        payload, chk_recv = frame[2:2+plen], frame[2+plen]
                        chk_calc = (hdr ^ plen_check) ^ self._calculate_xor_checksum(payload)
                        if chk_calc == chk_recv:
                            self._handle_transceiver_response(payload)
                        else:
                            self.logger.error(f"Bad checksum on transceiver frame, payload={payload.hex()}")
                        processed = True
                    elif header == 0x42:
                        if len(buffer) >= 11:
                            packet = buffer[:11]
                            self.data_queue.put(bytes(packet))
                            buffer = buffer[11:]
                            processed = True
                        else:
                            break
                    elif header == self.TIME_SYNC_HEADER:
                        if len(buffer) < 2: break
                        plen = buffer[1]
                        total = 2 + plen + 1
                        if len(buffer) < total: break
                        frame = buffer[:total]
                        buffer = buffer[total:]
                        hdr, plen_check = frame[0], frame[1]
                        payload, chk_recv = frame[2:2+plen_check], frame[2+plen_check]
                        chk_calc = (hdr ^ plen_check) ^ self._calculate_xor_checksum(payload)
                        if chk_calc != chk_recv:
                            processed = True
                            continue
                        if plen_check != 8:
                            processed = True
                            continue
                        pc_time_echo, arduino_time_ack = struct.unpack('<II', payload)
                        fake = bytearray(11)
                        fake[0] = self.TIME_SYNC_HEADER
                        fake[1] = 0x01
                        fake[2:6] = struct.pack('<I', pc_time_echo)
                        fake[6:10] = struct.pack('<I', arduino_time_ack)
                        chk10 = 0
                        for i in range(10):
                            chk10 ^= fake[i]
                        fake[10] = chk10
                        self.process_time_sync_response(bytes(fake))
                        processed = True
                    elif header == self.ACK_HEADER:
                        if len(buffer) < 2: break
                        plen = buffer[1]
                        total = 2 + plen + 1
                        if len(buffer) < total: break
                        frame = buffer[:total]
                        buffer = buffer[total:]
                        hdr, plen_check = frame[0], frame[1]
                        payload, chk_recv = frame[2:2+plen_check], frame[2+plen_check]
                        chk_calc = (hdr ^ plen_check) ^ self._calculate_xor_checksum(payload)
                        if chk_calc != chk_recv:
                            processed = True
                            continue
                        if plen_check != 8:
                            processed = True
                            continue
                        ack_type = payload[0]
                        pc_echo = struct.unpack('<I', payload[2:6])[0]
                        ard_ms_16 = struct.unpack('<H', payload[6:8])[0]
                        ard_ms_32 = ard_ms_16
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
                        processed = True
                    elif header == self.SYNC_FAILURE_HEADER:
                        if len(buffer) >= 7:
                            packet = buffer[:7]
                            self.process_sync_failure_response(bytes(packet))
                            buffer = buffer[7:]
                            processed = True
                        else:
                            break
                    elif header == self.DECODING_STATUS_HEADER:
                        if len(buffer) >= 16:
                            packet = buffer[:16]
                            self.process_decoding_status(bytes(packet))
                            buffer = buffer[16:]
                            processed = True
                        else:
                            break
                    else:
                        self.logger.warning(f"Unknown header 0x{header:02X}, drop byte.")
                        buffer = buffer[1:]
                        processed = True
                    if not processed:
                        break
            except serial.SerialException as se:
                self.logger.error(f"Serial read error: {se}. Exiting.")
                self.stop_event.set()
                break
            except Exception as e:
                self.logger.error(f"Serial read unknown error: {e}", exc_info=True)
                self.stop_event.wait(0.01)
            if not self.ser or not self.ser.is_open:
                self.logger.info("Serial closed, reader exiting.")
                break
            self.stop_event.wait(0.005)
        self.logger.info("Serial reading thread terminated.")

    def process_decoding_status(self, data: bytes):
        try:
            if len(data) != 16 or data[0] != self.DECODING_STATUS_HEADER or data[15] != 0xAA:
                return
            checksum = 0
            for i in range(1, 14):
                checksum ^= data[i]
            if checksum != data[14]:
                return
            status_flag = data[1]
            orig_steering = struct.unpack('<f', data[2:6])[0]
            orig_speed = struct.unpack('<f', data[6:10])[0]
            mapped_steering = data[10]
            mapped_speed = data[11]
            trumpet_status = data[12]
            msg = f"Decoding status: Orig(S:{orig_steering:.2f}, V:{orig_speed:.2f}), Mapped(S:{mapped_steering}, V:{mapped_speed}), Trumpet:{trumpet_status}, Flag:{status_flag}"
            if self.mode == self.MODE_WHEEL: self.logger.debug(msg)
            else: self.logger.info(msg)
            self.log_timing_event("DECODING_STATUS_RECV", 0, 0, 0, orig_steering, orig_speed, mapped_steering, mapped_speed, f"Flag:{status_flag}")
        except Exception as e:
            self.logger.error(f"Failed to parse decoding status: {e}")

    def process_sync_failure_response(self, data: bytes):
        try:
            if len(data) != 7 or data[0] != self.SYNC_FAILURE_HEADER:
                return
            checksum = 0
            for i in range(0, 6):
                checksum ^= data[i]
            if checksum != data[6]:
                return
            failure_reason = data[1]
            arduino_time = struct.unpack('<I', data[2:6])[0]
            reason_text = {0x01: "timeout", 0x02: "buffer full"}.get(failure_reason, "unknown")
            self.logger.error(f"Arduino sync failure: {reason_text}, Arduino time: {arduino_time} ms")
            with self.time_sync_lock:
                self.sync_failure_count += 1
                if self.sync_failure_count >= self.max_sync_failures:
                    self.logger.critical(f"Multiple sync failures ({self.sync_failure_count}). Safety stop.")
                    self.sync_failed = True
            self.log_timing_event("SYNC_FAIL_ARD_RECV", self.get_timestamp(), arduino_time, 0, reason=reason_text)
        except Exception as e:
            self.logger.error(f"Error parsing sync failure: {e}")

    def process_time_sync_response(self, data: bytes):
        try:
            if len(data) != 11 or data[0] != self.TIME_SYNC_HEADER:
                return
            checksum = 0
            for i in range(0, 10):
                checksum ^= data[i]
            if checksum != data[10]:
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
                self.logger.info(f"Time sync OK: offset={self.pc_arduino_offset} ms, RTT={rtt_ms:.2f} ms")
                self.log_timing_event("SYNC_ACK_RECV", pc_time_echo, arduino_time_ack, rtt_ms)
        except Exception as e:
            self.logger.error(f"Failed to parse time sync response: {e}")

    def process_ack_response(self, data: bytes):
        try:
            if len(data) != 11 or data[0] != self.ACK_HEADER:
                return
            checksum = 0
            for i in range(0, 10):
                checksum ^= data[i]
            if checksum != data[10]:
                return
            ack_type = data[1]
            pc_timestamp_echo = struct.unpack('<I', data[2:6])[0]
            arduino_time_ack = struct.unpack('<I', data[6:10])[0]
            current_pc_relative_time = self.get_timestamp()
            processing_delay = current_pc_relative_time - pc_timestamp_echo
            ack_type_str = {self.ACK_RECEIVED: "CMD_RECV_BY_ARD", self.ACK_SENT: "CMD_SENT_BY_NRF"}.get(ack_type, "Unknown ACK")
            self.logger.info(f"{ack_type_str}: PC ts {pc_timestamp_echo}, Arduino {arduino_time_ack}, delay {processing_delay} ms")
            self.log_timing_event(ack_type_str, pc_timestamp_echo, arduino_time_ack, processing_delay)
        except Exception as e:
            self.logger.error(f"Failed to parse ACK response: {e}")

    def process_serial_data(self):
        self.logger.debug("Data processing thread started")

    def main_loop(self):
        self.logger.debug("Main loop thread started")
        wheel_control_interval = 1.0 / 25.0
        last_wheel_control_time = time.monotonic()
        manual_control_interval = self.min_command_interval
        last_manual_control_time = time.monotonic()
        while not self.stop_event.is_set() and rclpy.ok():
            current_monotonic_time = time.monotonic()
            current_mode = self.mode
            if current_mode == self.MODE_MANUAL:
                if current_monotonic_time - last_manual_control_time >= manual_control_interval:
                    last_manual_control_time = current_monotonic_time
            elif current_mode == self.MODE_WHEEL:
                if current_monotonic_time - last_wheel_control_time >= wheel_control_interval:
                    self.update_wheel_control(force_send=True)
                    last_wheel_control_time = current_monotonic_time
            self.stop_event.wait(0.005)
        self.logger.info("Main loop thread terminated.")

    def stop_and_exit(self):
        if hasattr(self, 'stop_event') and not self.stop_event.is_set():
            self.logger.info("Stopping and cleanup...")
            self.stop_open_loop_test()
            self.stop_event.set()
            if hasattr(self, 'ser') and self.ser and self.ser.is_open:
                try:
                    self.logger.info("Final stop command...")
                    self.send_stop_command(force_send=True)
                    time.sleep(0.1)
                except Exception as e:
                    self.logger.warning(f"Error sending final stop: {e}")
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
                    self.logger.debug(f"Joining thread {getattr(thread, 'name', 'T')}...")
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
                self.logger.info(f"Timing logs:")
                self.logger.info(f"  - Legacy: {self.enhanced_timing_logger.timing_csv_file}")
                self.logger.info(f"  - Transceiver: {self.enhanced_timing_logger.transceiver_csv_file}")
            self.logger.info("Cleanup done.")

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
        if node:
            node.get_logger().info('KeyboardInterrupt, exiting...')
    except Exception as e:
        if node:
            node.get_logger().fatal(f"Critical error: {e}", exc_info=True)
        else:
            logging.fatal(f"Critical error during init: {e}", exc_info=True)
    finally:
        if node:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        print("Program exited.")
        sys.exit(0)

def print_initial_instructions(node):
    print("\n========== Integrated Control Publisher (VALID, ROS-time unified) ==========")
    print(f"Current mode: {node.mode}")
    print(f"Log dir: {os.path.abspath(node.config['logging']['log_dir'])}")
    print(f"V2R latency: mode={node.v2r_params['mode']}, delay={node.v2r_params['delay_ms']}ms")
    print(f"Min command interval: {node.min_command_interval*1000:.0f} ms")
    print(f"steer_sign={node.steer_sign} (left-positive)")
    print("Controls:")
    print("  - F1: Stop open-loop")
    print("  - F2: Start STEER step")
    print("  - F3: Start LONG step")
    print("  - F4: Start STEER sine sweep")
    print("  - Space: Emergency stop")
    print("  - F5: Manual time sync")
    print("  - F6: Legacy nRF init")
    print("  - F7: Wheel mode, F8: Auto mode, F9: Sim R2")
    print("  - F10/F11: Horn on/off, F12: Dump stats")
    print("  - Esc: Exit")
    print("Notes:")
    print("  - AUTOWARE_CB, CMD_SENT, V2R_DEQUEUED_SEND, CMD_SENT_BY_NRF, CMD_RECEIVED all recorded with ROS time")
    print("  - Use your analysis script to choose input event priority (e.g., AUTOWARE_CB > CMD_SENT > V2R_DEQUEUED_SEND > CMD_SENT_BY_NRF)")
    print("===================================================\n")

if __name__ == '__main__':
    main()