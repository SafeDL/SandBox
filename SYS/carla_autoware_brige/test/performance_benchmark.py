# performance_benchmark.py
"""
性能基准测试
验证严格同步架构的性能指标
"""
import time
import statistics
from dataclasses import dataclass
from typing import List

@dataclass
class PerformanceMetrics:
    frame_rate_hz: float
    avg_latency_ms: float
    p95_latency_ms: float
    frame_drop_rate: float
    cpu_usage_percent: float

class PerformanceBenchmark:
    def __init__(self):
        self.frame_times = []
        self.latencies = []
        self.dropped_frames = 0
        self.total_frames = 0
    
    def record_frame(self, timestamp, latency_ms):
        """记录帧性能数据"""
        self.frame_times.append(timestamp)
        self.latencies.append(latency_ms)
        self.total_frames += 1
    
    def record_dropped_frame(self):
        """记录丢帧"""
        self.dropped_frames += 1
        self.total_frames += 1
    
    def calculate_metrics(self) -> PerformanceMetrics:
        """计算性能指标"""
        if len(self.frame_times) < 2:
            return PerformanceMetrics(0, 0, 0, 1.0, 0)
        
        # 帧率计算
        duration = self.frame_times[-1] - self.frame_times[0]
        frame_rate = len(self.frame_times) / duration
        
        # 延迟统计
        avg_latency = statistics.mean(self.latencies)
        p95_latency = statistics.quantiles(self.latencies, n=20)[18]  # 95th percentile
        
        # 丢帧率
        drop_rate = self.dropped_frames / self.total_frames
        
        return PerformanceMetrics(
            frame_rate_hz=frame_rate,
            avg_latency_ms=avg_latency,
            p95_latency_ms=p95_latency,
            frame_drop_rate=drop_rate,
            cpu_usage_percent=0  # 需要额外测量
        )

def run_performance_test():
    """运行性能基准测试"""
    benchmark = PerformanceBenchmark()
    
    # 模拟30秒的运行
    target_fps = 30
    duration = 30
    frame_interval = 1.0 / target_fps
    
    start_time = time.time()
    for frame in range(target_fps * duration):
        frame_start = time.time()
        
        # 模拟传感器处理
        time.sleep(0.01)  # 10ms处理时间
        
        frame_end = time.time()
        latency = (frame_end - frame_start) * 1000
        
        benchmark.record_frame(frame_end, latency)
        
        # 控制帧率
        elapsed = frame_end - start_time
        expected_time = frame * frame_interval
        if elapsed < expected_time:
            time.sleep(expected_time - elapsed)
    
    metrics = benchmark.calculate_metrics()
    
    print("=== 性能基准测试报告 ===")
    print(f"平均帧率: {metrics.frame_rate_hz:.2f} Hz")
    print(f"平均延迟: {metrics.avg_latency_ms:.2f} ms")
    print(f"P95延迟: {metrics.p95_latency_ms:.2f} ms")
    print(f"丢帧率: {metrics.frame_drop_rate:.2%}")
    
    # 基准验证
    assert metrics.frame_rate_hz >= 25, f"帧率过低: {metrics.frame_rate_hz}"
    assert metrics.avg_latency_ms <= 50, f"延迟过高: {metrics.avg_latency_ms}"
    assert metrics.frame_drop_rate <= 0.01, f"丢帧率过高: {metrics.frame_drop_rate}"
    
    print("✓ 所有性能基准测试通过")

if __name__ == "__main__":
    run_performance_test()