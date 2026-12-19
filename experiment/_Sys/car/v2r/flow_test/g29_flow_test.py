#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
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
from collections import deque
import csv
from threading import Lock
import argparse
import json
import numpy as np
import matplotlib.pyplot as plt
from dataclasses import dataclass
from typing import List, Dict, Optional

@dataclass
class TestResult:
    """测试结果数据类"""
    test_name: str
    duration_seconds: float
    packets_sent: int
    packets_received: int
    success_rate: float
    avg_latency_ms: float
    max_latency_ms: float
    min_latency_ms: float
    packets_per_second: float
    error_count: int
    timeout_count: int
    
class FlowTestLogger:
    """专用流量测试日志器"""
    def __init__(self, test_name: str):
        self.test_name = test_name
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # 创建测试结果目录
        self.results_dir = f"flow_test_results_{timestamp}"
        os.makedirs(self.results_dir, exist_ok=True)
        
        # 初始化CSV文件
        self.latency_csv = os.path.join(self.results_dir, f"latency_{test_name}.csv")
        self.stats_csv = os.path.join(self.results_dir, f"arduino_stats_{test_name}.csv")
        self.summary_json = os.path.join(self.results_dir, f"summary_{test_name}.json")
        
        # 初始化CSV文件头
        with open(self.latency_csv, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(["timestamp", "packet_id", "send_time", "ack_time", 
                           "latency_ms", "success", "test_phase"])
        
        with open(self.stats_csv, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(["timestamp", "packets_received", "packets_processed", 
                           "checksum_errors", "nrf_success", "nrf_failures", 
                           "max_processing_us", "avg_processing_us", "packets_per_second"])
        
        self.latency_data = []
        self.arduino_stats = []
        self.lock = Lock()
        
    def log_packet(self, packet_id: int, send_time: float, ack_time: Optional[float], 
                   success: bool, test_phase: str):
        """记录数据包延迟"""
        timestamp = datetime.datetime.now().isoformat()
        latency_ms = (ack_time - send_time) * 1000 if ack_time else 0
        
        with self.lock:
            record = [timestamp, packet_id, send_time, ack_time or 0, latency_ms, success, test_phase]
            self.latency_data.append(record)
            
            # 批量写入
            if len(self.latency_data) >= 100:
                self._flush_latency_data()
    
    def log_arduino_stats(self, stats: Dict):
        """记录Arduino统计数据"""
        timestamp = datetime.datetime.now().isoformat()
        
        with self.lock:
            record = [
                timestamp,
                stats.get('packets_received', 0),
                stats.get('packets_processed', 0),
                stats.get('checksum_errors', 0),
                stats.get('nrf_success', 0),
                stats.get('nrf_failures', 0),
                stats.get('max_processing_us', 0),
                stats.get('avg_processing_us', 0),
                stats.get('packets_per_second', 0)
            ]
            self.arduino_stats.append(record)
    
    def _flush_latency_data(self):
        """批量写入延迟数据"""
        if not self.latency_data:
            return
            
        with open(self.latency_csv, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerows(self.latency_data)
        self.latency_data.clear()
    
    def finalize(self, test_result: TestResult):
        """完成测试并生成报告"""
        # 写入剩余数据
        self._flush_latency_data()
        
        if self.arduino_stats:
            with open(self.stats_csv, 'a', newline='') as f:
                writer = csv.writer(f)
                writer.writerows(self.arduino_stats)
        
        # 生成总结报告
        summary = {
            "test_name": test_result.test_name,
            "duration_seconds": test_result.duration_seconds,
            "packets_sent": test_result.packets_sent,
            "packets_received": test_result.packets_received,
            "success_rate": test_result.success_rate,
            "avg_latency_ms": test_result.avg_latency_ms,
            "max_latency_ms": test_result.max_latency_ms,
            "min_latency_ms": test_result.min_latency_ms,
            "packets_per_second": test_result.packets_per_second,
            "error_count": test_result.error_count,
            "timeout_count": test_result.timeout_count,
            "generated_at": datetime.datetime.now().isoformat()
        }
        
        with open(self.summary_json, 'w') as f:
            json.dump(summary, f, indent=2)
        
        print(f"测试结果已保存到: {self.results_dir}")
        return self.results_dir

class FlowTester:
    """流量测试控制器"""
    
    # 测试模式
    TEST_MODE_NORMAL = 0x00
    TEST_MODE_HIGH_FREQ = 0x01  
    TEST_MODE_BURST = 0x02
    TEST_MODE_STRESS = 0x03
    
    # Arduino消息类型
    MSG_TYPE_FLOW_TEST = 0x03
    CMD_HEADER = 0x42
    ACK_HEADER = 0x44
    ACK_RECEIVED = 0x10
    ACK_SENT = 0x11
    
    def __init__(self, serial_port: serial.Serial):
        self.ser = serial_port
        self.pending_packets = {}  # packet_id -> send_time
        self.received_acks = {}    # packet_id -> receive_time
        self.packet_counter = 0
        self.lock = Lock()
        
        # 测试配置
        self.test_configs = {
            "normal": {
                "mode": self.TEST_MODE_NORMAL,
                "duration": 30,
                "send_rate": 10,  # 10 Hz
                "description": "正常频率测试 (10Hz, 30秒)"
            },
            "high_freq": {
                "mode": self.TEST_MODE_HIGH_FREQ,
                "duration": 60,
                "send_rate": 25,  # 25 Hz
                "description": "高频测试 (25Hz, 60秒)"
            },
            "burst": {
                "mode": self.TEST_MODE_BURST,
                "duration": 45,
                "send_rate": 50,  # 50 Hz
                "description": "突发测试 (50Hz, 45秒)"
            },
            "stress": {
                "mode": self.TEST_MODE_STRESS,
                "duration": 120,
                "send_rate": 100, # 100 Hz
                "description": "压力测试 (100Hz, 120秒)"
            }
        }
        
    def get_timestamp(self) -> int:
        """获取时间戳"""
        return int(time.time() * 1000) % (2**32)
    
    def send_flow_test_command(self, test_mode: int, duration_seconds: int) -> bool:
        """发送流量测试命令到Arduino"""
        try:
            duration_ms = duration_seconds * 1000
            packed_payload = struct.pack('<BBBBBB', 
                                       self.MSG_TYPE_FLOW_TEST,
                                       test_mode,
                                       duration_ms & 0xFF,
                                       (duration_ms >> 8) & 0xFF,
                                       (duration_ms >> 16) & 0xFF,
                                       (duration_ms >> 24) & 0xFF)
            
            checksum = 0
            for byte_val in packed_payload:
                checksum ^= byte_val
            
            complete_msg = bytes([self.CMD_HEADER]) + packed_payload + bytes([checksum])
            
            self.ser.write(complete_msg)
            self.ser.flush()
            return True
        except Exception as e:
            print(f"发送测试命令失败: {e}")
            return False
    
    def send_test_packet(self, packet_id: int) -> bool:
        """发送测试数据包"""
        try:
            current_time = self.get_timestamp()
            
            # 使用正弦波生成测试数据
            t = packet_id * 0.1
            steering_angle = 15.0 * math.sin(t)
            speed = 1.0 * math.cos(t * 0.5)
            
            packed_payload = struct.pack('<BIffB', 
                                       0x01,  # MSG_TYPE_COMMAND
                                       current_time,
                                       steering_angle,
                                       speed,
                                       0x00)  # trumpet
            
            checksum = 0
            for byte_val in packed_payload:
                checksum ^= byte_val
            
            complete_msg = bytes([self.CMD_HEADER]) + packed_payload + bytes([checksum])
            
            send_time = time.monotonic()
            with self.lock:
                self.pending_packets[packet_id] = send_time
            
            self.ser.write(complete_msg)
            self.ser.flush()
            return True
            
        except Exception as e:
            print(f"发送测试包 {packet_id} 失败: {e}")
            return False
    
    def stop_test(self) -> bool:
        """停止当前测试"""
        return self.send_flow_test_command(0xFF, 0)
    
    def run_test(self, test_name: str, custom_config: Optional[Dict] = None) -> TestResult:
        """运行指定的流量测试"""
        
        if test_name not in self.test_configs and not custom_config:
            raise ValueError(f"未知测试: {test_name}")
        
        config = custom_config or self.test_configs[test_name]
        logger = FlowTestLogger(test_name)
        
        print(f"\n开始流量测试: {config['description']}")
        print(f"测试参数: 模式={config['mode']}, 持续时间={config['duration']}秒, 发送频率={config['send_rate']}Hz")
        
        # 重置计数器
        with self.lock:
            self.pending_packets.clear()
            self.received_acks.clear()
            self.packet_counter = 0
        
        # 启动Arduino端测试
        if not self.send_flow_test_command(config['mode'], config['duration']):
            print("启动Arduino端测试失败")
            return None
        
        time.sleep(1)  # 等待Arduino准备
        
        # 开始发送测试数据
        start_time = time.monotonic()
        end_time = start_time + config['duration']
        send_interval = 1.0 / config['send_rate']
        next_send_time = start_time
        
        packets_sent = 0
        errors = 0
        
        while time.monotonic() < end_time:
            current_time = time.monotonic()
            
            # 检查是否需要发送数据包
            if current_time >= next_send_time:
                self.packet_counter += 1
                if self.send_test_packet(self.packet_counter):
                    packets_sent += 1
                    logger.log_packet(self.packet_counter, current_time, None, False, "sending")
                else:
                    errors += 1
                
                next_send_time += send_interval
            
            time.sleep(0.001)  # 短暂休眠
        
        # 停止Arduino端测试
        self.stop_test()
        
        # 等待剩余ACK
        print("等待剩余ACK响应...")
        time.sleep(2)
        
        # 计算测试结果
        test_duration = time.monotonic() - start_time
        
        with self.lock:
            packets_received = len(self.received_acks)
            success_rate = (packets_received / packets_sent * 100) if packets_sent > 0 else 0
            
            # 计算延迟统计
            latencies = []
            timeouts = 0
            
            for packet_id, send_time in self.pending_packets.items():
                if packet_id in self.received_acks:
                    ack_time = self.received_acks[packet_id]
                    latency = (ack_time - send_time) * 1000  # 转换为毫秒
                    latencies.append(latency)
                    logger.log_packet(packet_id, send_time, ack_time, True, "completed")
                else:
                    timeouts += 1
                    logger.log_packet(packet_id, send_time, None, False, "timeout")
        
        # 生成测试结果
        result = TestResult(
            test_name=test_name,
            duration_seconds=test_duration,
            packets_sent=packets_sent,
            packets_received=packets_received,
            success_rate=success_rate,
            avg_latency_ms=np.mean(latencies) if latencies else 0,
            max_latency_ms=np.max(latencies) if latencies else 0,
            min_latency_ms=np.min(latencies) if latencies else 0,
            packets_per_second=packets_sent / test_duration,
            error_count=errors,
            timeout_count=timeouts
        )
        
        # 保存结果
        results_dir = logger.finalize(result)
        
        # 打印测试摘要
        self.print_test_summary(result)
        
        return result
    
    def process_ack(self, packet_data: bytes):
        """处理接收到的ACK"""
        if len(packet_data) < 11 or packet_data[0] != self.ACK_HEADER:
            return
        
        # 验证校验和
        checksum = 0
        for i in range(10):
            checksum ^= packet_data[i]
        if checksum != packet_data[10]:
            return
        
        ack_type = packet_data[1]
        if ack_type in [self.ACK_RECEIVED, self.ACK_SENT]:
            # 根据时间戳推算packet_id (简化实现)
            receive_time = time.monotonic()
            
            with self.lock:
                # 找到最近的未确认包
                for packet_id, send_time in list(self.pending_packets.items()):
                    if packet_id not in self.received_acks:
                        self.received_acks[packet_id] = receive_time
                        break
    
    def print_test_summary(self, result: TestResult):
        """打印测试摘要"""
        print(f"\n{'='*60}")
        print(f"测试摘要: {result.test_name}")
        print(f"{'='*60}")
        print(f"测试持续时间:     {result.duration_seconds:.2f} 秒")
        print(f"发送数据包数量:   {result.packets_sent}")
        print(f"接收确认数量:     {result.packets_received}")
        print(f"成功率:          {result.success_rate:.2f}%")
        print(f"平均延迟:        {result.avg_latency_ms:.2f} ms")
        print(f"最大延迟:        {result.max_latency_ms:.2f} ms")
        print(f"最小延迟:        {result.min_latency_ms:.2f} ms")
        print(f"实际发送频率:     {result.packets_per_second:.2f} Hz")
        print(f"发送错误数:       {result.error_count}")
        print(f"超时数量:        {result.timeout_count}")
        print(f"{'='*60}\n")

class FlowTestNode(Node):
    """ROS2流量测试节点"""
    
    def __init__(self):
        super().__init__('flow_test_node')
        
        # 参数声明
        self.declare_parameter('port', '/dev/ttyUSB0')
        self.declare_parameter('baudrate', 115200)
        self.declare_parameter('timeout', 0.05)
        
        port = self.get_parameter('port').get_parameter_value().string_value
        baudrate = self.get_parameter('baudrate').get_parameter_value().integer_value
        timeout = self.get_parameter('timeout').get_parameter_value().double_value
        
        # 初始化串口
        try:
            self.ser = serial.Serial(port, baudrate, timeout=timeout)
            print(f"成功连接到串口: {port}")
        except Exception as e:
            print(f"无法连接到串口 {port}: {e}")
            sys.exit(1)
        
        # 初始化流量测试器
        self.flow_tester = FlowTester(self.ser)
        
        # 启动串口读取线程
        self.stop_event = threading.Event()
        self.read_thread = threading.Thread(target=self.read_serial_data, daemon=True)
        self.read_thread.start()
        
        # 测试结果存储
        self.test_results: List[TestResult] = []
        
        print("流量测试节点已初始化")
    
    def read_serial_data(self):
        """读取串口数据"""
        buffer = bytearray()
        
        while not self.stop_event.is_set():
            try:
                if self.ser.in_waiting > 0:
                    data = self.ser.read(self.ser.in_waiting)
                    buffer.extend(data)
                
                # 处理完整数据包
                while len(buffer) >= 11:  # 最小包大小
                    if buffer[0] == 0x44:  # ACK包
                        packet = bytes(buffer[:11])
                        self.flow_tester.process_ack(packet)
                        del buffer[:11]
                    elif buffer[0] == 0x50:  # 统计报告包
                        if len(buffer) >= 20:
                            # 处理Arduino统计数据
                            self.process_arduino_stats(bytes(buffer[:20]))
                            del buffer[:20]
                        else:
                            break
                    else:
                        # 未知包，跳过第一个字节
                        del buffer[:1]
                
            except Exception as e:
                print(f"读取串口数据错误: {e}")
                time.sleep(0.1)
    
    def process_arduino_stats(self, data: bytes):
        """处理Arduino统计数据"""
        if len(data) != 20 or data[0] != 0x50:
            return
        
        part_num = data[1]
        if part_num == 0x01:
            # 第一部分统计
            stats = {
                'packets_received': struct.unpack('<I', data[2:6])[0],
                'packets_processed': struct.unpack('<I', data[6:10])[0],
                'checksum_errors': struct.unpack('<I', data[10:14])[0],
                'packets_per_second': struct.unpack('<I', data[14:18])[0]
            }
            print(f"Arduino统计 - 接收: {stats['packets_received']}, "
                  f"处理: {stats['packets_processed']}, "
                  f"错误: {stats['checksum_errors']}, "
                  f"速率: {stats['packets_per_second']} pps")
    
    def run_all_tests(self):
        """运行所有预定义测试"""
        print("开始运行完整流量测试套件...")
        
        test_order = ["normal", "high_freq", "burst", "stress"]
        
        for test_name in test_order:
            print(f"\n准备运行测试: {test_name}")
            input("按回车键开始测试...")
            
            result = self.flow_tester.run_test(test_name)
            if result:
                self.test_results.append(result)
            
            print("测试完成，等待5秒后继续...")
            time.sleep(5)
        
        # 生成综合报告
        self.generate_comprehensive_report()
    
    def run_single_test(self, test_name: str):
        """运行单个测试"""
        if test_name not in self.flow_tester.test_configs:
            print(f"未知测试: {test_name}")
            print(f"可用测试: {list(self.flow_tester.test_configs.keys())}")
            return
        
        result = self.flow_tester.run_test(test_name)
        if result:
            self.test_results.append(result)
    
    def run_custom_test(self, send_rate: int, duration: int, mode: int = 0):
        """运行自定义测试"""
        custom_config = {
            "mode": mode,
            "duration": duration,
            "send_rate": send_rate,
            "description": f"自定义测试 ({send_rate}Hz, {duration}秒)"
        }
        
        result = self.flow_tester.run_test(f"custom_{send_rate}hz_{duration}s", custom_config)
        if result:
            self.test_results.append(result)
    
    def generate_comprehensive_report(self):
        """生成综合测试报告"""
        if not self.test_results:
            print("没有测试结果可生成报告")
            return
        
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        report_dir = f"comprehensive_flow_test_{timestamp}"
        os.makedirs(report_dir, exist_ok=True)
        
        # 生成汇总JSON
        summary = {
            "test_suite": "流量测试套件",
            "total_tests": len(self.test_results),
            "generated_at": datetime.datetime.now().isoformat(),
            "results": []
        }
        
        for result in self.test_results:
            summary["results"].append({
                "test_name": result.test_name,
                "success_rate": result.success_rate,
                "avg_latency_ms": result.avg_latency_ms,
                "packets_per_second": result.packets_per_second,
                "duration_seconds": result.duration_seconds
            })
        
        with open(os.path.join(report_dir, "comprehensive_summary.json"), 'w') as f:
            json.dump(summary, f, indent=2)
        
        # 生成图表（如果有matplotlib）
        try:
            self.generate_charts(report_dir)
        except ImportError:
            print("matplotlib未安装，跳过图表生成")
        
        print(f"综合测试报告已生成: {report_dir}")
    
    def generate_charts(self, report_dir: str):
        """生成测试结果图表"""
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
        
        test_names = [r.test_name for r in self.test_results]
        success_rates = [r.success_rate for r in self.test_results]
        avg_latencies = [r.avg_latency_ms for r in self.test_results]
        send_rates = [r.packets_per_second for r in self.test_results]
        durations = [r.duration_seconds for r in self.test_results]
        
        # 成功率图表
        ax1.bar(test_names, success_rates, color='skyblue')
        ax1.set_title('测试成功率 (%)')
        ax1.set_ylabel('成功率 (%)')
        ax1.tick_params(axis='x', rotation=45)
        
        # 平均延迟图表
        ax2.bar(test_names, avg_latencies, color='lightcoral')
        ax2.set_title('平均延迟 (ms)')
        ax2.set_ylabel('延迟 (ms)')
        ax2.tick_params(axis='x', rotation=45)
        
        # 发送频率图表
        ax3.bar(test_names, send_rates, color='lightgreen')
        ax3.set_title('实际发送频率 (Hz)')
        ax3.set_ylabel('频率 (Hz)')
        ax3.tick_params(axis='x', rotation=45)
        
        # 测试持续时间图表
        ax4.bar(test_names, durations, color='gold')
        ax4.set_title('测试持续时间 (秒)')
        ax4.set_ylabel('时间 (秒)')
        ax4.tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        plt.savefig(os.path.join(report_dir, "test_results_summary.png"), dpi=300, bbox_inches='tight')
        print("图表已保存: test_results_summary.png")
    
    def destroy_node(self):
        """节点清理"""
        self.stop_event.set()
        if hasattr(self, 'ser') and self.ser.is_open:
            self.ser.close()
        super().destroy_node()

def main():
    parser = argparse.ArgumentParser(description='Arduino流量测试工具')
    parser.add_argument('--test', choices=['normal', 'high_freq', 'burst', 'stress', 'all'], 
                       default='all', help='要运行的测试类型')
    parser.add_argument('--custom-rate', type=int, help='自定义发送频率 (Hz)')
    parser.add_argument('--custom-duration', type=int, help='自定义测试持续时间 (秒)')
    parser.add_argument('--port', default='/dev/ttyUSB0', help='串口路径')
    parser.add_argument('--baudrate', type=int, default=115200, help='波特率')
    
    args = parser.parse_args()
    
    rclpy.init()
    
    try:
        node = FlowTestNode()
        
        print("========== Arduino流量测试工具 ==========")
        print("这个工具将对Arduino通信进行压力测试")
        print("测试类型包括:")
        print("- normal: 正常频率 (10Hz, 30秒)")
        print("- high_freq: 高频 (25Hz, 60秒)")
        print("- burst: 突发 (50Hz, 45秒)")  
        print("- stress: 压力 (100Hz, 120秒)")
        print("=========================================")
        
        if args.custom_rate and args.custom_duration:
            # 自定义测试
            node.run_custom_test(args.custom_rate, args.custom_duration)
        elif args.test == 'all':
            # 运行所有测试
            node.run_all_tests()
        else:
            # 运行单个测试
            node.run_single_test(args.test)
        
    except KeyboardInterrupt:
        print("测试被用户中断")
    except Exception as e:
        print(f"测试过程中发生错误: {e}")
    finally:
        if 'node' in locals():
            node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()