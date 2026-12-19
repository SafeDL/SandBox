# carla_pointcloud

ROS 2 bridge from CARLA `sensor_msgs/msg/PointCloud2` data to the two lidar
topics consumed by this Autoware configuration:

- `/sensing/lidar/top/outlier_filtered/pointcloud`
- `/sensing/lidar/concatenated/pointcloud`

The node subscribes to `/carla_pointcloud` and transforms each cloud to
`base_link`. The target frame can be changed with the `output_frame` parameter.

This package is adapted from
[ZATiTech/open_planner](https://github.com/ZATiTech/open_planner), commit
`25c65428b62d67e68f344d7b129d354d67a4f16f`, under Apache-2.0. The unused
extended Velodyne conversion path and its legacy OpenPlanner/Autoware.Auto
dependencies were removed for ROS 2 Humble compatibility.
