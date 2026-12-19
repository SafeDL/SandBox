#!/usr/bin/env python3

import argparse
import math
import statistics
import time
from collections import deque
from typing import Deque, List, Optional, Tuple

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseWithCovarianceStamped


def stamp_to_ns(stamp) -> int:
    return int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)


def percentile(sorted_values: List[float], p: float) -> float:
    if not sorted_values:
        return float('nan')
    if p <= 0:
        return sorted_values[0]
    if p >= 100:
        return sorted_values[-1]
    k = (len(sorted_values) - 1) * (p / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return sorted_values[int(k)]
    d0 = sorted_values[f] * (c - k)
    d1 = sorted_values[c] * (k - f)
    return d0 + d1


class PoseLatencyProbe(Node):
    def __init__(
        self,
        topic: str,
        window_size: int,
        print_every: int,
        csv_path: Optional[str],
        use_system_time_ns: bool,
    ):
        super().__init__('pose_latency_probe')
        self.topic = topic
        self.window_size = window_size
        self.print_every = max(1, print_every)
        self.csv_path = csv_path
        self.use_system_time_ns = use_system_time_ns

        self._lat_ms: Deque[float] = deque(maxlen=self.window_size)
        self._count = 0
        self._bad_stamp = 0

        self._csv_fp = None
        if self.csv_path:
            self._csv_fp = open(self.csv_path, 'a', buffering=1)
            if self._csv_fp.tell() == 0:
                self._csv_fp.write('recv_time_ns,stamp_ns,latency_ms\n')

        self.sub = self.create_subscription(
            PoseWithCovarianceStamped,
            self.topic,
            self._cb,
            10,
        )
        self.get_logger().info(
            f"Probe subscribing: topic={self.topic} window={self.window_size} print_every={self.print_every} csv={self.csv_path or 'none'}"
        )

    def destroy_node(self):
        if self._csv_fp:
            try:
                self._csv_fp.close()
            except Exception:
                pass
        super().destroy_node()

    def _now_ns(self) -> int:
        if self.use_system_time_ns:
            return time.time_ns()
        # ROS clock (may be sim time if use_sim_time=true)
        return int(self.get_clock().now().nanoseconds)

    def _cb(self, msg: PoseWithCovarianceStamped):
        recv_ns = self._now_ns()
        stamp_ns = stamp_to_ns(msg.header.stamp)

        if stamp_ns <= 0:
            self._bad_stamp += 1
            return

        lat_ms = (recv_ns - stamp_ns) / 1e6
        self._lat_ms.append(lat_ms)
        self._count += 1

        if self._csv_fp:
            self._csv_fp.write(f"{recv_ns},{stamp_ns},{lat_ms:.6f}\n")

        if (self._count % self.print_every) == 0:
            self._print_stats()

    def _print_stats(self):
        if not self._lat_ms:
            return
        values = list(self._lat_ms)
        values_sorted = sorted(values)

        p50 = percentile(values_sorted, 50)
        p90 = percentile(values_sorted, 90)
        p99 = percentile(values_sorted, 99)
        mean = statistics.fmean(values)
        mn = values_sorted[0]
        mx = values_sorted[-1]

        self.get_logger().info(
            "latency_ms "
            f"n={len(values)} mean={mean:.3f} p50={p50:.3f} p90={p90:.3f} p99={p99:.3f} min={mn:.3f} max={mx:.3f} "
            f"bad_stamp={self._bad_stamp}"
        )


def main():
    ap = argparse.ArgumentParser(description='One-hop latency probe for PoseWithCovarianceStamped using header.stamp')
    ap.add_argument('--topic', default='/real_world/follow_adtruck/transformed_with_covariance')
    ap.add_argument('--window', type=int, default=500, help='rolling window size')
    ap.add_argument('--print-every', type=int, default=50, help='print stats every N messages')
    ap.add_argument('--csv', default='', help='append csv rows to this path (optional)')
    ap.add_argument(
        '--clock',
        choices=['system', 'ros'],
        default='system',
        help='timestamp recv time using system time_ns or ROS clock',
    )
    args = ap.parse_args()

    rclpy.init()
    node = PoseLatencyProbe(
        topic=args.topic,
        window_size=max(10, args.window),
        print_every=max(1, args.print_every),
        csv_path=(args.csv if args.csv else None),
        use_system_time_ns=(args.clock == 'system'),
    )

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
