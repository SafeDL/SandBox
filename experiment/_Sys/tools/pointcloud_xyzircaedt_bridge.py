#!/usr/bin/env python3
"""CARLA PointXYZI -> Autoware PointXYZIRCAEDT bridge.

A drop-in replacement for the external `carla_pointcloud_interface_node`
(op_ros_plugins) for MMRHP setups where autoware's pointcloud preprocessor
requires the rich PointXYZIRCAEDT binary layout. The stock bridge only
transforms the frame and re-publishes the raw PointXYZI cloud, which newer
autoware silently drops ("not compatible with PointXYZIRCAEDT ... Aborting"),
starving NDT/perception of any scan.

What this node does:
  /carla_pointcloud (PointXYZI)  ->  tf2 transform to base_link
                                  ->  re-layout to PointXYZIRCAEDT (32 B/pt)
                                  ->  /sensing/lidar/top/outlier_filtered/pointcloud
                                      /sensing/lidar/concatenated/pointcloud

The extra fields CARLA does not provide are filled with safe defaults
(ring/channel/return_type/time_stamp = 0; azimuth/elevation/distance derived
from xyz), which is sufficient for the crop filters and NDT.

Run it INSTEAD of the C++ carla_pointcloud_interface_node (disable that line in
carla_simulator_fsm_lab.launch.xml), otherwise both will publish to the same
topics. Everything is self-contained here; no autoware / op_ros_plugins source
changes or C++ rebuild are required.
"""

import numpy as np
import rclpy
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import (
    QoSDurabilityPolicy,
    QoSHistoryPolicy,
    QoSProfile,
    QoSReliabilityPolicy,
)
from sensor_msgs.msg import PointCloud2, PointField
from tf2_ros import Buffer, TransformListener

try:
    from tf2_sensor_msgs import do_transform_cloud
    _HAVE_TF2_SENSOR = True
except ImportError:  # pragma: no cover - fallback if tf2_sensor_msgs missing
    _HAVE_TF2_SENSOR = False


# PointXYZIRCAEDT as a C-aligned numpy structured dtype.
# Offsets must match offsetof(autoware::point_types::PointXYZIRCAEDT, ...):
#   x:0 y:4 z:8 intensity:12 return_type:13 channel:14 azimuth:16
#   elevation:20 distance:24 time_stamp:28  (itemsize 32)
XYZIRCAEDT = np.dtype(
    [
        ("x", "<f4"),
        ("y", "<f4"),
        ("z", "<f4"),
        ("intensity", "u1"),
        ("return_type", "u1"),
        ("channel", "<u2"),
        ("azimuth", "<f4"),
        ("elevation", "<f4"),
        ("distance", "<f4"),
        ("time_stamp", "<u4"),
    ],
    align=True,
)
assert XYZIRCAEDT.itemsize == 32, XYZIRCAEDT.itemsize

_FIELD_SPEC = [  # (name, datatype)
    ("x", PointField.FLOAT32),
    ("y", PointField.FLOAT32),
    ("z", PointField.FLOAT32),
    ("intensity", PointField.UINT8),
    ("return_type", PointField.UINT8),
    ("channel", PointField.UINT16),
    ("azimuth", PointField.FLOAT32),
    ("elevation", PointField.FLOAT32),
    ("distance", PointField.FLOAT32),
    ("time_stamp", PointField.UINT32),
]


def _rich_fields():
    fields = []
    for name, dt in _FIELD_SPEC:
        fields.append(
            PointField(
                name=name,
                offset=int(XYZIRCAEDT.fields[name][1]),
                datatype=dt,
                count=1,
            )
        )
    return fields


RICH_FIELDS = _rich_fields()

_PFDTYPE = {
    PointField.INT8: "i1",
    PointField.UINT8: "u1",
    PointField.INT16: "<i2",
    PointField.UINT16: "<u2",
    PointField.INT32: "<i4",
    PointField.UINT32: "<u4",
    PointField.FLOAT32: "<f4",
    PointField.FLOAT64: "<f8",
}

_SENSOR_QOS = QoSProfile(
    reliability=QoSReliabilityPolicy.BEST_EFFORT,
    durability=QoSDurabilityPolicy.VOLATILE,
    history=QoSHistoryPolicy.KEEP_LAST,
    depth=5,
)


class CarlaXyzircaedtBridge(Node):
    def __init__(self):
        super().__init__("carla_pointcloud_xyzircaedt_bridge")

        self.declare_parameter("output_frame", "base_link")
        self.declare_parameter("input_topic", "/carla_pointcloud")
        self.declare_parameter(
            "localization_topic", "/sensing/lidar/top/outlier_filtered/pointcloud"
        )
        self.declare_parameter(
            "perception_topic", "/sensing/lidar/concatenated/pointcloud"
        )

        self.output_frame = self.get_parameter("output_frame").value
        input_topic = self.get_parameter("input_topic").value
        loc_topic = self.get_parameter("localization_topic").value
        perc_topic = self.get_parameter("perception_topic").value

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.loc_pub = self.create_publisher(PointCloud2, loc_topic, _SENSOR_QOS)
        self.perc_pub = self.create_publisher(PointCloud2, perc_topic, _SENSOR_QOS)

        self.create_subscription(PointCloud2, input_topic, self.on_cloud, _SENSOR_QOS)
        self._warn_every = 50
        self._tf_warn_cnt = 0
        self._conv_warn_cnt = 0

        self.get_logger().info(
            f"Bridge up: {input_topic} -> [{loc_topic}, {perc_topic}] "
            f"(frame={self.output_frame}, PointXYZIRCAEDT)"
        )

    def _warn_throttled(self, counter_attr, msg):
        cnt = getattr(self, counter_attr) + 1
        setattr(self, counter_attr, cnt)
        if cnt % self._warn_every == 1:
            self.get_logger().warning(msg)

    def on_cloud(self, msg: PointCloud2):
        n = msg.width * msg.height
        if n == 0:
            return

        # 1) transform to output_frame (base_link) -- mirrors the C++ node behaviour
        try:
            tf = self.tf_buffer.lookup_transform(
                self.output_frame,
                msg.header.frame_id,
                msg.header.stamp,
                Duration(seconds=0.1),
            )
        except Exception as e:  # tf not ready yet
            self._warn_throttled(
                "_tf_warn_cnt",
                f"lookupTransform {msg.header.frame_id}->{self.output_frame} failed: {e}",
            )
            return

        if _HAVE_TF2_SENSOR:
            try:
                tmsg = do_transform_cloud(msg, tf)
            except Exception as e:
                self._warn_throttled("_conv_warn_cnt", f"transform cloud failed: {e}")
                return
        else:
            tmsg = msg  # best-effort: skip frame transform if helper unavailable

        # 2) read x,y,z,intensity from the transformed cloud
        in_dtype = self._input_dtype(tmsg)
        if in_dtype is None:
            self._warn_throttled(
                "_conv_warn_cnt",
                "input cloud is not PointXYZI (x,y,z,intensity float32); skipping",
            )
            return
        try:
            arr = np.frombuffer(bytes(tmsg.data), dtype=in_dtype, count=n)
        except Exception as e:
            self._warn_throttled("_conv_warn_cnt", f"failed to read input cloud: {e}")
            return

        x = np.ascontiguousarray(arr["x"]).astype(np.float32)
        y = np.ascontiguousarray(arr["y"]).astype(np.float32)
        z = np.ascontiguousarray(arr["z"]).astype(np.float32)
        intensity_f = np.ascontiguousarray(arr["intensity"]).astype(np.float32)

        # 3) build the PointXYZIRCAEDT buffer
        out = np.empty(n, dtype=XYZIRCAEDT)
        out["x"] = x
        out["y"] = y
        out["z"] = z
        inten = np.where(intensity_f <= 1.0, intensity_f * 255.0, intensity_f)
        out["intensity"] = np.clip(inten, 0.0, 255.0).astype(np.uint8)
        out["return_type"] = np.uint8(0)
        out["channel"] = np.uint16(0)
        out["azimuth"] = np.arctan2(y, x).astype(np.float32)
        xy = np.sqrt(x * x + y * y)
        out["elevation"] = np.arctan2(z, xy).astype(np.float32)
        out["distance"] = np.sqrt(x * x + y * y + z * z).astype(np.float32)
        out["time_stamp"] = np.uint32(0)

        # 4) assemble and publish PointCloud2
        rich = PointCloud2()
        rich.header = tmsg.header
        rich.header.frame_id = self.output_frame
        rich.height = 1
        rich.width = n
        rich.fields = RICH_FIELDS
        rich.is_bigendian = False
        rich.point_step = 32
        rich.row_step = 32 * n
        rich.is_dense = True
        rich.data = out.tobytes()

        self.loc_pub.publish(rich)
        self.perc_pub.publish(rich)

    @staticmethod
    def _input_dtype(msg: PointCloud2):
        names, formats, offsets = [], [], []
        have = set()
        for f in msg.fields:
            if f.count != 1:
                return None
            fmt = _PFDTYPE.get(f.datatype)
            if fmt is None:
                return None
            names.append(f.name)
            formats.append(fmt)
            offsets.append(int(f.offset))
            have.add(f.name)
        if not {"x", "y", "z", "intensity"}.issubset(have):
            return None
        return np.dtype(
            {"names": names, "formats": formats, "offsets": offsets, "itemsize": msg.point_step}
        )


def main():
    rclpy.init()
    node = CarlaXyzircaedtBridge()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
