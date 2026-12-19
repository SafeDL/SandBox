#!/usr/bin/env python3
#python3 relay_counter.py --in /sensing/camera/traffic_light/image_raw --out /sensing/camera/traffic_light/image_raw_counted --type image --reliable
#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from rclpy.clock import ClockType
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import Image, PointCloud2
from std_msgs.msg import Header
import argparse
import re

def inject_seq_wall_to_header(header: Header, seq: int, send_wall_ns: int) -> Header:
    new = Header()
    new.stamp = header.stamp  # 保持仿真时间不变
    base = header.frame_id or ""
    # 去掉历史标记
    base = re.sub(r'\|(seq|wall_ns)=[^|]+', '', base)
    extra = f"|seq={seq}|wall_ns={send_wall_ns}"
    new.frame_id = f"{base}{extra}" if base else extra.lstrip('|')
    return new

class RelayCounter(Node):
    def __init__(self, in_topic: str, out_topic: str, msg_type: str, reliable: bool):
        super().__init__('relay_counter')
        self.in_topic = in_topic
        self.out_topic = out_topic
        self.msg_type = msg_type.lower()
        self.seq = 0
        self.system_clock = rclpy.clock.Clock(clock_type=ClockType.SYSTEM_TIME)

        qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE if reliable else ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=10
        )

        if self.msg_type == 'image':
            self.sub = self.create_subscription(Image, in_topic, self.cb_image, qos)
            self.pub = self.create_publisher(Image, out_topic, qos)
        elif self.msg_type in ('pointcloud2', 'pointcloud', 'pc2'):
            self.sub = self.create_subscription(PointCloud2, in_topic, self.cb_pc2, qos)
            self.pub = self.create_publisher(PointCloud2, out_topic, qos)
        else:
            raise ValueError("Unsupported msg_type. Use: image | pointcloud2")

        self.get_logger().info(f"RelayCounter started. {in_topic} -> {out_topic}, type={self.msg_type}, reliable={reliable}")

    def next_seq(self) -> int:
        s = self.seq
        self.seq += 1
        return s

    def cb_image(self, msg: Image):
        s = self.next_seq()
        send_wall_ns = self.system_clock.now().nanoseconds
        out = Image()
        out.height = msg.height
        out.width = msg.width
        out.encoding = msg.encoding or "raw"
        out.is_bigendian = msg.is_bigendian
        out.step = msg.step
        out.data = msg.data

        out.header = inject_seq_wall_to_header(msg.header, s, send_wall_ns)
        # 备用：在 encoding 末尾附加标记
        if ';seq=' not in out.encoding:
            out.encoding = f"{out.encoding};seq={s};wall_ns={send_wall_ns}"

        self.pub.publish(out)

    def cb_pc2(self, msg: PointCloud2):
        s = self.next_seq()
        send_wall_ns = self.system_clock.now().nanoseconds
        out = PointCloud2()
        out.header = inject_seq_wall_to_header(msg.header, s, send_wall_ns)
        out.height = msg.height
        out.width = msg.width
        out.fields = msg.fields
        out.is_bigendian = msg.is_bigendian
        out.point_step = msg.point_step
        out.row_step = msg.row_step
        out.data = msg.data
        out.is_dense = msg.is_dense
        self.pub.publish(out)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--in', dest='in_topic', required=True)
    parser.add_argument('--out', dest='out_topic', required=True)
    parser.add_argument('--type', dest='msg_type', default='image')
    parser.add_argument('--reliable', action='store_true')
    args = parser.parse_args()

    rclpy.init()
    node = None
    try:
        node = RelayCounter(args.in_topic, args.out_topic, args.msg_type, args.reliable)
        rclpy.spin(node)
    except KeyboardInterrupt:
        if node:
            node.get_logger().info('KeyboardInterrupt received. Shutting down...')
    finally:
        if node is not None:
            node.destroy_node()
        try:
            if rclpy.ok():
                rclpy.shutdown()
        except Exception:
            pass

if __name__ == '__main__':
    main()