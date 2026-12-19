#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
import csv
import os
import datetime
from transforms3d.euler import quat2euler
from geometry_msgs.msg import PoseWithCovarianceStamped, PoseStamped
from nav_msgs.msg import Odometry

class OnlineNdtRecorder(Node):
    """
    Records online localization output (T4) during live run.
    Default: nav_msgs/Odometry on /localization/kinematic_state
    """

    def __init__(self):
        super().__init__('online_ndt_recorder')

        self.session_timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        self.setup_directories()

        self.t4_topic = os.getenv('T4_TOPIC', '/localization/kinematic_state')
        self.t4_type = os.getenv('T4_TYPE', 'Odometry').strip()

        self.create_subscription_for_t4()
        self.setup_csv_logging()

        self.total = 0
        self.last_ts = 0

        self.get_logger().info(f"Online NDT recorder started, topic={self.t4_topic}, type={self.t4_type}")

    def setup_directories(self):
        self.base_dir = os.path.dirname(os.path.abspath(__file__))
        self.data_dir = os.path.join(self.base_dir, "data")
        os.makedirs(self.data_dir, exist_ok=True)

    def setup_csv_logging(self):
        self.csv_filename = os.path.join(self.data_dir, f'online_ndt_poses_{self.session_timestamp}.csv')
        self.csv_file = open(self.csv_filename, 'w', newline='')
        self.w = csv.writer(self.csv_file)
        self.w.writerow(['timestamp_ns', 'session_id', 'x','y','z','roll_rad','pitch_rad','yaw_rad','qw','qx','qy','qz'])
        self.csv_file.flush()
        self.get_logger().info(f"CSV: {self.csv_filename}")

    def create_subscription_for_t4(self):
        typ = self.t4_type.lower()
        if typ in ['odometry','odom']:
            self.sub = self.create_subscription(Odometry, self.t4_topic, self.cb_odom, 10)
        elif typ in ['posewithcovariancestamped','pwcs']:
            self.sub = self.create_subscription(PoseWithCovarianceStamped, self.t4_topic, self.cb_pwcs, 10)
        else:
            self.sub = self.create_subscription(PoseStamped, self.t4_topic, self.cb_ps, 10)

    def _write(self, stamp, pose):
        ts = int(stamp.sec)*1_000_000_000 + int(stamp.nanosec)
        pos = pose.position; q = pose.orientation
        roll,pitch,yaw = quat2euler([q.w,q.x,q.y,q.z])
        self.w.writerow([ts, self.session_timestamp, pos.x,pos.y,pos.z, roll,pitch,yaw, q.w,q.x,q.y,q.z])
        self.csv_file.flush()
        self.total += 1

    def cb_odom(self, msg: Odometry): self._write(msg.header.stamp, msg.pose.pose)
    def cb_pwcs(self, msg: PoseWithCovarianceStamped): self._write(msg.header.stamp, msg.pose.pose)
    def cb_ps(self, msg: PoseStamped): self._write(msg.header.stamp, msg.pose)

    def destroy_node(self):
        if hasattr(self, 'csv_file'): self.csv_file.close()
        self.get_logger().info(f"Saved {self.total} poses to {self.csv_filename}")
        super().destroy_node()

def main(args=None):
    rclpy.init(args=args)
    node = OnlineNdtRecorder()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()