# test_sync_bridge_controller.py
import unittest
import time
from unittest.mock import Mock, patch
import rclpy
from sync_bridge_controller import SyncBridgeController

class TestSyncBridgeController(unittest.TestCase):
    def setUp(self):
        """测试环境设置"""
        with patch.dict('os.environ', {
            'STRICT_SYNC': '1',
            'AGENT_FRAME_RATE': '30',
            'SYNC_DEADLINE_FACTOR': '1.5'
        }):
            rclpy.init()
            self.bridge = SyncBridgeController("test_bridge")
        
        # 模拟回调
        self.sensor_callback = Mock()
        self.command_callback = Mock()
        
        self.bridge.register_sensor_callback("test_sensor", self.sensor_callback)
        self.bridge.register_command_callback(self.command_callback)
    
    def tearDown(self):
        """清理"""
        rclpy.shutdown()
    
    def test_single_frame_in_flight_gate(self):
        """测试单帧在途门控"""
        # 启动第一帧
        self.assertTrue(self.bridge.start_frame(1, 0.1))
        self.assertTrue(self.bridge.frame_in_flight)
        
        # 尝试启动第二帧（应该被阻止）
        self.assertFalse(self.bridge.start_frame(2, 0.2))
        
        # 完成第一帧
        self.bridge.complete_frame(1)
        self.assertFalse(self.bridge.frame_in_flight)
        
        # 现在可以启动第二帧
        self.assertTrue(self.bridge.start_frame(2, 0.2))
    
    def test_command_pairing_rule(self):
        """测试命令配对规则"""
        # 启动帧
        self.bridge.start_frame(1, 1.0)
        
        # 发送符合条件的命令（stamp >= sim_time）
        mock_command = Mock()
        self.assertTrue(self.bridge.receive_command(mock_command, 1.0))
        self.command_callback.assert_called_once()
        
        # 发送不符合条件的命令（stamp < sim_time）
        self.command_callback.reset_mock()
        self.assertFalse(self.bridge.receive_command(mock_command, 0.9))
        self.command_callback.assert_not_called()
    
    def test_frame_sequence_validation(self):
        """测试帧序列验证"""
        # 正常序列
        self.assertTrue(self.bridge.start_frame(1, 1.0))
        self.bridge.complete_frame(1)
        
        self.assertTrue(self.bridge.start_frame(2, 2.0))
        self.bridge.complete_frame(2)
        
        # 乱序帧（应该被拒绝）
        self.assertFalse(self.bridge.start_frame(1, 3.0))
    
    def test_sensor_publication_timing(self):
        """测试传感器发布时机"""
        # 启动帧
        self.bridge.start_frame(1, 1.0)
        
        # 发布传感器数据
        mock_data = "test_data"
        self.assertTrue(self.bridge.publish_sensor("test_sensor", mock_data, 1))
        
        # 验证回调被调用
        self.sensor_callback.assert_called_once()
        args = self.sensor_callback.call_args[0]
        self.assertEqual(args[0], mock_data)
        self.assertEqual(args[1], 1)  # seq
        self.assertIsInstance(args[2], float)  # wall_time
    
    def test_performance_under_load(self):
        """测试高负载下的性能"""
        start_time = time.time()
        
        for i in range(100):
            if self.bridge.start_frame(i, i * 0.033):  # 30Hz
                self.bridge.publish_sensor("test_sensor", f"data_{i}", i)
                mock_command = Mock()
                self.bridge.receive_command(mock_command, i * 0.033)
                self.bridge.complete_frame(i)
        
        end_time = time.time()
        duration = end_time - start_time
        
        # 应该能在合理时间内完成
        self.assertLess(duration, 1.0)  # 100帧在1秒内完成
        
        stats = self.bridge.get_statistics()
        self.assertEqual(stats["frames_published"], 100)
        self.assertEqual(stats["frames_skipped"], 0)

if __name__ == '__main__':
    unittest.main()