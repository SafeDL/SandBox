#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import serial
import struct
import time
import threading
import logging
import math
import argparse
import csv
import os
from collections import deque
from datetime import datetime

# =============================================================================
# 第一部分：移植过来的算法 (现在由PC负责)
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
# 第二部分：日志记录器
# =============================================================================
class TimingLogger:
    """延迟时序日志记录器"""
    def __init__(self, log_dir="logs"):
        self.log_dir = log_dir
        os.makedirs(log_dir, exist_ok=True)
        
        # 生成时间戳
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # CSV文件路径
        self.csv_file = os.path.join(log_dir, f"timing_log_{timestamp}.csv")
        
        # 初始化CSV文件
        self._init_csv()
        
        # 文件锁
        self._csv_lock = threading.Lock()
        
        logging.info(f"时序日志将保存到: {self.csv_file}")

    def _init_csv(self):
        """初始化CSV文件头部"""
        with open(self.csv_file, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow([
                'event_type',           # 事件类型
                'sequence_id',          # 序列号
                'pc_time',             # PC时间戳 (perf_counter)
                'arduino_time',        # Arduino时间戳 (micros)
                'delay_ms',            # 延迟 (ms)
                'nrf_latency_us',      # NRF延迟 (us)
                'steering_angle',      # 转向角度
                'speed',               # 速度
                'trumpet_on'           # 喇叭状态
            ])

    def log_event(self, event_type, sequence_id, pc_time, arduino_time=None, 
                  delay_ms=None, nrf_latency_us=None, steering_angle=None, 
                  speed=None, trumpet_on=None):
        """记录事件到CSV"""
        with self._csv_lock:
            with open(self.csv_file, 'a', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerow([
                    event_type,
                    sequence_id,
                    f"{pc_time:.6f}" if pc_time is not None else "",
                    arduino_time if arduino_time is not None else "",
                    f"{delay_ms:.3f}" if delay_ms is not None else "",
                    nrf_latency_us if nrf_latency_us is not None else "",
                    f"{steering_angle:.3f}" if steering_angle is not None else "",
                    f"{speed:.3f}" if speed is not None else "",
                    trumpet_on if trumpet_on is not None else ""
                ])

# =============================================================================
# 第三部分：主通信控制器
# =============================================================================

logging.basicConfig(
    level=logging.INFO, 
    format='%(asctime)s.%(msecs)03d [%(levelname)s] %(message)s', 
    datefmt='%H:%M:%S'
)

# --- PC <-> Arduino 协议定义 ---
PC_TO_ARDUINO_CMD = 0x70
ARDUINO_TO_PC_RES = 0x71
HDR_STATUS_REP = 0x60
NRF_FAIL_FLAG = 0xFFFFFFFF

def calculate_xor_checksum(data: bytes) -> int:
    """计算字节数组的异或校验和"""
    chk = 0
    for byte in data:
        chk ^= byte
    return chk

class TransceiverController:
    def __init__(self, port, baudrate=115200, rate_hz=50, log_dir="logs"):
        try:
            self.ser = serial.Serial(port, baudrate, timeout=0.1)
        except serial.SerialException as e:
            logging.critical(f"无法打开串口 {port}: {e}")
            exit(1)
            
        self.rate_hz = rate_hz
        self.request_timeout_sec = 2.0
        
        self.stop_event = threading.Event()
        self.rx_thread = threading.Thread(target=self._rx_loop, daemon=True)
        self.stats_thread = threading.Thread(target=self._stats_reporter, daemon=True)
        
        # 初始化插值器
        self.interpolator = AngleToPInterpolator()
        self.setup_interpolator()

        # 初始化日志记录器
        self.timing_logger = TimingLogger(log_dir)

        # 统计相关
        self.stats_lock = threading.Lock()
        self.sequence_id = 0
        self.pending_requests = {}
        self.total_sent = 0
        self.total_success = 0
        self.total_failed = 0
        
        # 延迟统计
        self.latency_e2e_period = deque()  # 端到端延迟
        self.latency_serial_period = deque()  # 串口延迟
        self.latency_nrf_period = deque()    # NRF延迟

        # 当前测试参数（用于日志记录）
        self.current_steering_angle = 0.0
        self.current_speed = 0.0
        self.current_trumpet_on = False

    def setup_interpolator(self):
        """设置插值器参数（从Arduino代码移植）"""
        self.interpolator.add_point(0, 0)
        self.interpolator.add_point(2, 8)
        self.interpolator.add_point(5, 15)
        self.interpolator.add_point(8, 20)
        self.interpolator.add_point(14, 50)
        self.interpolator.add_point(15, 60)
        self.interpolator.add_point(20, 85)
        self.interpolator.add_point(25, 100)
        self.interpolator.add_point(30, 120)
        logging.info("插值器设置完成。")

    def _wait_for_arduino_ready(self, timeout_sec=5.0):
        """等待Arduino就绪信号"""
        logging.info("正在等待Arduino就绪信号...")
        start_time = time.time()
        buffer = bytearray()
        
        while time.time() - start_time < timeout_sec:
            if self.ser.in_waiting > 0:
                buffer.extend(self.ser.read(self.ser.in_waiting))
                
                # 查找状态报告帧
                start_index = buffer.find(HDR_STATUS_REP)
                if start_index != -1 and len(buffer) >= start_index + 4:
                    frame = buffer[start_index : start_index + 4]
                    hdr, plen, payload_byte, chk = frame[0], frame[1], frame[2], frame[3]
                    
                    if plen == 1:
                        chk_calc = calculate_xor_checksum(bytes([hdr, plen, payload_byte]))
                        if chk_calc == chk:
                            if payload_byte == 0x01:
                                logging.info("Arduino已就绪 (nRF模块初始化成功)。")
                                return True
                            else:
                                logging.error("Arduino报告nRF模块初始化失败！")
                                return False
            time.sleep(0.01)
        
        logging.error(f"在 {timeout_sec} 秒内未收到Arduino的就绪信号。")
        return False

    def start_test_run(self, steering_angle, speed, trumpet_on):
        """开始测试运行"""
        # 保存当前测试参数
        self.current_steering_angle = steering_angle
        self.current_speed = speed
        self.current_trumpet_on = trumpet_on
        
        if not self._wait_for_arduino_ready():
            self.stop()
            return

        self.rx_thread.start()
        self.stats_thread.start()
        logging.info(f"串口 {self.ser.port} 已打开，开始以 {self.rate_hz} Hz 的频率发送控制命令。")
        logging.info(f"测试参数: 转向角度={steering_angle}°, 速度={speed}, 喇叭={'开' if trumpet_on else '关'}")
        
        interval = 1.0 / self.rate_hz
        try:
            while not self.stop_event.is_set():
                self.send_control_command(steering_angle, speed, trumpet_on)
                time.sleep(interval)
        except KeyboardInterrupt:
            logging.info("检测到 Ctrl+C，正在停止...")
        finally:
            self.stop()
    
    def stop(self):
        """停止控制器"""
        if not self.stop_event.is_set():
            self.stop_event.set()
            if self.rx_thread.is_alive(): self.rx_thread.join()
            if self.stats_thread.is_alive(): self.stats_thread.join()
            if self.ser and self.ser.is_open: self.ser.close()
            logging.info("通信已停止。")
            self._print_final_summary()

    def _build_nrf_payload(self, steering_angle, speed, trumpet_on):
        """构建NRF载荷（按照原Arduino的set_txbuff格式）"""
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
        
        # 计算校验和（从tx_buf[2]到tx_buf[6]）
        checksum = 0
        for i in range(2, 7):
            checksum ^= tx_buf[i]
        tx_buf[7] = checksum
        
        tx_buf[8] = 0x7E  # 包尾帧1
        tx_buf[9] = 0x55  # 包尾帧2
        
        return bytes(tx_buf)

    def send_control_command(self, steering_angle, speed, trumpet_on):
        """发送控制命令"""
        # 记录发送时间（用于计算端到端延迟）
        send_time_e2e = time.perf_counter()
        
        # 构建NRF载荷
        nrf_payload = self._build_nrf_payload(steering_angle, speed, trumpet_on)
        
        # 获取序列号
        with self.stats_lock:
            seq = self.sequence_id
            self.sequence_id = (self.sequence_id + 1) & 0xFFFFFFFF
        
        # 构建PC到Arduino的载荷：序列号 + NRF载荷
        pc_payload = struct.pack('<I', seq) + nrf_payload
        
        # 构建完整帧
        hdr = PC_TO_ARDUINO_CMD
        plen = len(pc_payload)
        chk_header_payload = hdr ^ plen
        chk_payload = calculate_xor_checksum(pc_payload)
        chk_final = chk_header_payload ^ chk_payload
        
        frame = struct.pack('<BB', hdr, plen) + pc_payload + struct.pack('<B', chk_final)
        
        # 记录串口发送时间
        send_time_serial = time.perf_counter()
        
        # 发送帧
        self.pending_requests[seq] = {
            'send_time_e2e': send_time_e2e,
            'send_time_serial': send_time_serial,
            'steering_angle': steering_angle,
            'speed': speed,
            'trumpet_on': trumpet_on
        }
        self.ser.write(frame)
        
        # 记录命令发送事件
        self.timing_logger.log_event(
            event_type="CMD_SENT",
            sequence_id=seq,
            pc_time=send_time_e2e,
            steering_angle=steering_angle,
            speed=speed,
            trumpet_on=trumpet_on
        )
        
        with self.stats_lock:
            self.total_sent += 1

    def _handle_latency_result(self, payload):
        """处理延迟结果"""
        if len(payload) < 8: return
        seq, nrf_latency_us = struct.unpack('<II', payload)

        if seq in self.pending_requests:
            request_info = self.pending_requests.pop(seq)
            
            # 计算延迟
            now = time.perf_counter()
            e2e_latency_ms = (now - request_info['send_time_e2e']) * 1000
            serial_latency_ms = (now - request_info['send_time_serial']) * 1000
            
            # 记录接收事件
            self.timing_logger.log_event(
                event_type="CMD_RECEIVED",
                sequence_id=seq,
                pc_time=now,
                delay_ms=serial_latency_ms,
                nrf_latency_us=nrf_latency_us if nrf_latency_us != NRF_FAIL_FLAG else None,
                steering_angle=request_info['steering_angle'],
                speed=request_info['speed'],
                trumpet_on=request_info['trumpet_on']
            )
            
            # 如果NRF发送成功，记录发送完成事件（这个用于分析代码）
            if nrf_latency_us != NRF_FAIL_FLAG:
                self.timing_logger.log_event(
                    event_type="CMD_SENT_BY_NRF",
                    sequence_id=seq,
                    pc_time=now,
                    delay_ms=e2e_latency_ms,  # 这里是完整的端到端延迟
                    nrf_latency_us=nrf_latency_us,
                    steering_angle=request_info['steering_angle'],
                    speed=request_info['speed'],
                    trumpet_on=request_info['trumpet_on']
                )
            
            with self.stats_lock:
                if nrf_latency_us != NRF_FAIL_FLAG:
                    self.total_success += 1
                    self.latency_e2e_period.append(e2e_latency_ms)
                    self.latency_serial_period.append(serial_latency_ms)
                    self.latency_nrf_period.append(nrf_latency_us)
                else:
                    self.total_failed += 1
                    # 记录失败事件
                    self.timing_logger.log_event(
                        event_type="CMD_FAILED",
                        sequence_id=seq,
                        pc_time=now,
                        delay_ms=e2e_latency_ms,
                        steering_angle=request_info['steering_angle'],
                        speed=request_info['speed'],
                        trumpet_on=request_info['trumpet_on']
                    )
        else:
            logging.warning(f"收到未知或已超时的序列号 {seq} 的响应")

    def _cleanup_timed_out_requests(self):
        """清理超时的请求"""
        now = time.perf_counter()
        timed_out_seqs = []
        
        for seq, request_info in self.pending_requests.items():
            if now - request_info['send_time_e2e'] > self.request_timeout_sec:
                timed_out_seqs.append(seq)
        
        if timed_out_seqs:
            logging.warning(f"请求超时，序列号: {timed_out_seqs}")
            with self.stats_lock:
                for seq in timed_out_seqs:
                    if seq in self.pending_requests:
                        request_info = self.pending_requests.pop(seq)
                        self.total_failed += 1
                        
                        # 记录超时事件
                        self.timing_logger.log_event(
                            event_type="CMD_TIMEOUT",
                            sequence_id=seq,
                            pc_time=now,
                            delay_ms=self.request_timeout_sec * 1000,
                            steering_angle=request_info['steering_angle'],
                            speed=request_info['speed'],
                            trumpet_on=request_info['trumpet_on']
                        )

    def _rx_loop(self):
        """接收循环"""
        buffer = bytearray()
        while not self.stop_event.is_set():
            try:
                if self.ser.in_waiting > 0:
                    buffer.extend(self.ser.read(self.ser.in_waiting))
                
                # 查找响应帧
                start_index = buffer.find(ARDUINO_TO_PC_RES)
                if start_index == -1:
                    if len(buffer) > 256: buffer = bytearray()
                    time.sleep(0.001)
                    continue

                if start_index > 0:
                    buffer = buffer[start_index:]

                if len(buffer) < 2: continue
                plen = buffer[1]
                if len(buffer) < 2 + plen + 1: continue

                frame = buffer[:2 + plen + 1]
                buffer = buffer[2 + plen + 1:]

                hdr, plen_check, payload, chk_received = frame[0], frame[1], frame[2:2+plen], frame[2+plen]
                
                chk_header_payload = hdr ^ plen_check
                chk_payload = calculate_xor_checksum(payload)
                chk_final = chk_header_payload ^ chk_payload

                if chk_final == chk_received:
                    self._handle_latency_result(payload)
                else:
                    logging.error(f"接收到校验和错误帧！载荷: {payload.hex()}")

            except serial.SerialException as e:
                logging.critical(f"串口通信发生致命错误: {e}，线程退出。")
                self.stop_event.set()
                break
            except Exception as e:
                logging.error(f"RX Loop 发生未知错误: {e}")

    def _stats_reporter(self):
        """统计报告器"""
        while not self.stop_event.wait(1.0):
            self._cleanup_timed_out_requests()
            
            with self.stats_lock:
                e2e_lat = list(self.latency_e2e_period)
                serial_lat = list(self.latency_serial_period)
                nrf_lat = list(self.latency_nrf_period)
                success_count = len(e2e_lat)
                self.latency_e2e_period.clear()
                self.latency_serial_period.clear()
                self.latency_nrf_period.clear()

            rate = success_count / 1.0
            e2e_avg = sum(e2e_lat) / len(e2e_lat) if e2e_lat else 0
            e2e_max = max(e2e_lat) if e2e_lat else 0
            serial_avg = sum(serial_lat) / len(serial_lat) if serial_lat else 0
            serial_max = max(serial_lat) if serial_lat else 0
            nrf_avg = sum(nrf_lat) / len(nrf_lat) if nrf_lat else 0
            nrf_max = max(nrf_lat) if nrf_lat else 0

            stats_line = (f"\rRATE: {rate:.1f}/s | "
                          f"E2E: {e2e_avg:.2f}/{e2e_max:.2f}ms | "
                          f"Serial: {serial_avg:.2f}/{serial_max:.2f}ms | "
                          f"nRF: {nrf_avg:.0f}/{nrf_max:.0f}us   ")
            print(stats_line, end="", flush=True)

    def _print_final_summary(self):
        """打印最终统计摘要"""
        print()
        if self.total_sent > 0:
            success_rate = (self.total_success / self.total_sent) * 100
            logging.info("------ Final Summary ------")
            logging.info(f"Total Packets Sent: {self.total_sent}")
            logging.info(f"Wireless Success: {self.total_success}")
            logging.info(f"Wireless Failures (No ACK or Timeout): {self.total_failed}")
            logging.info(f"Overall Success Rate: {success_rate:.2f}%")
            logging.info(f"Timing log saved to: {self.timing_logger.csv_file}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="PC to Arduino Transceiver Controller")
    parser.add_argument('--port', type=str, default='/dev/ttyUSB0', help="Serial port name")
    parser.add_argument('--rate', type=int, default=50, help="Send rate in Hz")
    parser.add_argument('--angle', type=float, default=15.0, help="Steering angle for the test")
    parser.add_argument('--speed', type=float, default=0.6, help="Speed for the test")
    parser.add_argument('--trumpet', action='store_true', help="Enable the trumpet during the test")
    parser.add_argument('--log-dir', type=str, default='logs', help="Directory for log files")
    args = parser.parse_args()

    controller = TransceiverController(args.port, rate_hz=args.rate, log_dir=args.log_dir)
    controller.start_test_run(
        steering_angle=args.angle,
        speed=args.speed,
        trumpet_on=args.trumpet
    )