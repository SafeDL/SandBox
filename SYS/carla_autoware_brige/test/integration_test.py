# integration_test.py
"""
集成验证脚本
验证严格同步架构的端到端功能
"""
import os
import time
import subprocess
import signal
import rclpy
from rclpy.node import Node
from std_msgs.msg import String
from geometry_msgs.msg import Twist

class IntegrationValidator(Node):
    def __init__(self):
        super().__init__('integration_validator')
        
        self.test_results = {
            "clock_published": False,
            "sensors_published": False,
            "commands_received": False,
            "frame_sequence_correct": True,
            "timing_constraints_met": True
        }
        
        self.frame_sequence = []
        self.last_clock_time = 0.0
        
        # 订阅关键话题
        self.clock_sub = self.create_subscription(
            String, '/clock', self.clock_callback, 10)
        self.sensor_sub = self.create_subscription(
            String, '/carla_pointcloud', self.sensor_callback, 10)
        
        self.get_logger().info("Integration validator started")
    
    def clock_callback(self, msg):
        """验证时钟发布"""
        self.test_results["clock_published"] = True
        # 检查时钟单调性
        current_time = float(msg.data)
        if current_time <= self.last_clock_time:
            self.test_results["timing_constraints_met"] = False
        self.last_clock_time = current_time
    
    def sensor_callback(self, msg):
        """验证传感器发布"""
        self.test_results["sensors_published"] = True
    
    def run_validation(self, duration=30):
        """运行验证测试"""
        self.get_logger().info(f"Starting {duration}s validation test...")
        
        start_time = time.time()
        while time.time() - start_time < duration:
            rclpy.spin_once(self, timeout_sec=1.0)
        
        # 生成测试报告
        self._generate_report()
    
    def _generate_report(self):
        """生成测试报告"""
        print("\n=== 集成验证报告 ===")
        for test_name, result in self.test_results.items():
            status = "✓ PASS" if result else "✗ FAIL"
            print(f"{test_name}: {status}")
        
        overall_pass = all(self.test_results.values())
        print(f"\n总体结果: {'✓ PASS' if overall_pass else '✗ FAIL'}")
        
        return overall_pass

def run_integration_test():
    """运行完整的集成测试"""
    # 1. 启动CARLA
    print("1. 启动CARLA服务器...")
    carla_process = subprocess.Popen([
        "CarlaUE4.sh", "-world-port=2000", "-rpc-port=2000"
    ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(10)  # 等待CARLA启动
    
    try:
        # 2. 启动世界加载器
        print("2. 启动世界加载器...")
        world_process = subprocess.Popen([
            "python3", "world_launcher.py"
        ])
        time.sleep(3)
        
        # 3. 启动车辆
        print("3. 启动车辆...")
        vehicle_process = subprocess.Popen([
            "python3", "test_vehicle_launcher.py"
        ])
        time.sleep(5)
        
        # 4. 运行验证器
        print("4. 运行集成验证...")
        rclpy.init()
        validator = IntegrationValidator()
        success = validator.run_validation(30)
        rclpy.shutdown()
        
        return success
        
    finally:
        # 清理进程
        print("清理测试环境...")
        for process in [world_process, vehicle_process, carla_process]:
            if process and process.poll() is None:
                process.terminate()
                process.wait()

if __name__ == "__main__":
    success = run_integration_test()
    exit(0 if success else 1)