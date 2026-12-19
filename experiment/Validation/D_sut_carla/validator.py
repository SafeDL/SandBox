#!/usr/bin/env python3
#python3 validator.py --clock-topic /clock --sensor-topic /sensing/camera/traffic_light/image_raw_counted --msg-type image --output ./validation_log.csv
#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from rclpy.clock import ClockType
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import Image, PointCloud2
from std_msgs.msg import Header
import csv, os, re, argparse
from datetime import datetime

SEQ_RE = re.compile(r'(?:^|[|;])seq=(\d+)')
WALL_RE = re.compile(r'(?:^|[|;])wall_ns=(\d+)')

def parse_seq(header: Header, fallback: str = None) -> int:
    if header and header.frame_id:
        m = SEQ_RE.search(header.frame_id)
        if m:
            try: return int(m.group(1))
            except: pass
    if fallback:
        m = SEQ_RE.search(fallback)
        if m:
            try: return int(m.group(1))
            except: pass
    return -1

def parse_send_wall_ns(header: Header, fallback: str = None) -> int:
    if header and header.frame_id:
        m = WALL_RE.search(header.frame_id)
        if m:
            try: return int(m.group(1))
            except: pass
    if fallback:
        m = WALL_RE.search(fallback)
        if m:
            try: return int(m.group(1))
            except: pass
    return -1

class Validator(Node):
    def __init__(self, clock_topic, sensor_topic, output_csv, msg_type, flush_every=5000, debug=False):
        super().__init__('validator_with_seq')
        self.clock_topic = clock_topic
        self.sensor_topic = sensor_topic
        self.output_csv = output_csv or os.path.join(
            os.path.expanduser('~'), '.ros',
            f'validation_log_{datetime.now().strftime("%Y%m%d_%H%M%S")}.csv'
        )
        os.makedirs(os.path.dirname(self.output_csv), exist_ok=True)
        self.flush_every = flush_every
        self.msg_type = msg_type.lower()
        self.debug = debug

        self.buffer = []
        self.header_written = False
        self.total_written = 0

        self.sub_clock = self.create_subscription(Clock, self.clock_topic, self.clock_cb, 100)

        if self.msg_type == 'image':
            self.sub_sensor = self.create_subscription(Image, self.sensor_topic, self.sensor_cb_image, 50)
        elif self.msg_type in ('pointcloud2', 'pointcloud', 'pc2'):
            self.sub_sensor = self.create_subscription(PointCloud2, self.sensor_topic, self.sensor_cb_pc2, 50)
        else:
            raise ValueError("Unsupported msg_type. Use one of: image, pointcloud2")

        self.system_clock = rclpy.clock.Clock(clock_type=ClockType.SYSTEM_TIME)

        self.get_logger().info(f'Listening clock: {self.clock_topic}')
        self.get_logger().info(f'Listening sensor: {self.sensor_topic}')
        self.get_logger().info(f'CSV -> {self.output_csv}')

    def clock_cb(self, msg: Clock):
        wall_ns = self.system_clock.now().nanoseconds
        sim_ns = int(msg.clock.sec) * 1_000_000_000 + int(msg.clock.nanosec)
        self._append({
            'event':'CLOCK_TICK',
            'wall_time_ns':wall_ns,
            'sim_time_ns':sim_ns,
            'seq':'',
            'middleware_latency_ns':'',
            'topic':self.clock_topic
        })

    def sensor_cb_image(self, msg: Image):
        recv_wall_ns = self.system_clock.now().nanoseconds
        sim_ns = int(msg.header.stamp.sec) * 1_000_000_000 + int(msg.header.stamp.nanosec)
        seq = parse_seq(msg.header, fallback=msg.encoding)
        send_wall_ns = parse_send_wall_ns(msg.header, fallback=msg.encoding)
        real_latency_ns = recv_wall_ns - send_wall_ns if send_wall_ns >= 0 else ''
        self._append({
            'event':'SENSOR_RECV',
            'wall_time_ns':recv_wall_ns,
            'sim_time_ns':sim_ns,
            'seq':seq,
            'middleware_latency_ns':real_latency_ns,
            'topic':self.sensor_topic
        })

    def sensor_cb_pc2(self, msg: PointCloud2):
        recv_wall_ns = self.system_clock.now().nanoseconds
        sim_ns = int(msg.header.stamp.sec) * 1_000_000_000 + int(msg.header.stamp.nanosec)
        seq = parse_seq(msg.header, None)
        send_wall_ns = parse_send_wall_ns(msg.header, None)
        real_latency_ns = recv_wall_ns - send_wall_ns if send_wall_ns >= 0 else ''
        self._append({
            'event':'SENSOR_RECV',
            'wall_time_ns':recv_wall_ns,
            'sim_time_ns':sim_ns,
            'seq':seq,
            'middleware_latency_ns':real_latency_ns,
            'topic':self.sensor_topic
        })

    def _append(self, row):
        self.buffer.append(row)
        if len(self.buffer) >= self.flush_every:
            self._flush()

    def _flush(self):
        if not self.buffer:
            return
        write_header = not self.header_written
        with open(self.output_csv, 'a', newline='') as f:
            w = csv.DictWriter(f, fieldnames=[
                'event','wall_time_ns','sim_time_ns','seq','middleware_latency_ns','topic'
            ])
            if write_header:
                w.writeheader()
                self.header_written = True
            w.writerows(self.buffer)
        self.total_written += len(self.buffer)
        self.buffer = []

    def finalize(self):
        self._flush()
        try:
            print(f"[INFO] Saved CSV: {self.output_csv} (rows={self.total_written})")
        except Exception:
            pass

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--clock-topic', default='/clock')
    parser.add_argument('--sensor-topic', required=True)
    parser.add_argument('--msg-type', default='image')
    parser.add_argument('--output', default='')
    parser.add_argument('--flush-every', type=int, default=5000)
    parser.add_argument('--debug', action='store_true')
    args = parser.parse_args()

    rclpy.init()
    node = None
    try:
        node = Validator(args.clock_topic, args.sensor_topic, args.output, args.msg_type, args.flush_every, args.debug)
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.finalize()
            try:
                node.destroy_node()
            except Exception:
                pass
        try:
            if rclpy.ok():
                rclpy.shutdown()
        except Exception:
            pass

if __name__ == '__main__':
    main()