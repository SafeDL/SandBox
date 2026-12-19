#!/usr/bin/env python3
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    # 文件路径
    pkg_share = get_package_share_directory('lidarslam')
    default_param = os.path.join(pkg_share, 'param', 'lidarslam.yaml')
    default_rviz  = os.path.join(pkg_share, 'rviz',  'mapping.rviz')

    # 可配参数
    main_param_dir = LaunchConfiguration('main_param_dir', default=default_param)
    rviz_param_dir = LaunchConfiguration('rviz_param_dir', default=default_rviz)
    use_sim_time   = LaunchConfiguration('use_sim_time', default='true')
    lidar_topic    = LaunchConfiguration('lidar_topic', default='/sensing/lidar/concatenated/pointcloud')
    publish_tf     = LaunchConfiguration('publish_tf', default='true')
    use_rviz       = LaunchConfiguration('use_rviz', default='true')

    # scan_matcher 节点（名字与 YAML 顶层键一致：scan_matcher）
    mapping = Node(
        package='scanmatcher',
        executable='scanmatcher_node',
        name='scan_matcher',
        output='screen',
        parameters=[
            main_param_dir,
            {'use_sim_time': use_sim_time}
        ],
        # 该节点默认订阅 /input_cloud，这里把 bag/系统里的 LiDAR 话题映射过来
        remappings=[
            ('/input_cloud', lidar_topic)
        ],
    )

    # 可选：静态 TF（parent frame -> child frame）
    # 这里用的是"四元数版本"参数顺序：x y z qx qy qz qw frame_id child_frame_id
    tf_static = Node(
        package='tf2_ros',
        executable='static_transform_publisher',
        # 例：base_link -> velodyne（按你当前配置保持不变）
        # 0 0 2.6  0 0 -0.70710678 0.70710678
        # qz=+0.7071,qw=0.7071
        # -0.038883528962733824,-0.0,0.0,0.9992437496303913
        arguments=['0', '0', '2.6', '-0.038883528962733824', '0', '0.0', '0.9992437496303913', 'base_link', 'velodyne'],
        condition=IfCondition(publish_tf)
    )

    # 后端图优化（名字与 YAML 顶层键一致：graph_based_slam）
    graphbasedslam = Node(
        package='graph_based_slam',
        executable='graph_based_slam_node',
        name='graph_based_slam',
        output='screen',
        parameters=[
            main_param_dir,
            {'use_sim_time': use_sim_time}
        ],
    )

    # 可选：RViz
    rviz = Node(
        package='rviz2',
        executable='rviz2',
        arguments=['-d', rviz_param_dir],
        condition=IfCondition(use_rviz)
    )

    return LaunchDescription([
        DeclareLaunchArgument('main_param_dir', default_value=default_param,
                              description='Full path to main parameter file'),
        DeclareLaunchArgument('rviz_param_dir', default_value=default_rviz,
                              description='RViz config'),
        DeclareLaunchArgument('use_sim_time', default_value='true',
                              description='Use /clock for simulation time'),
        DeclareLaunchArgument('lidar_topic', default_value='/sensing/lidar/concatenated/pointcloud',
                              description='LiDAR topic to feed scan_matcher'),
        DeclareLaunchArgument('publish_tf', default_value='true',
                              description='Publish base_link->velodyne static TF'),
        DeclareLaunchArgument('use_rviz', default_value='true',
                              description='Launch RViz'),

        mapping,
        tf_static,
        graphbasedslam,
        rviz,
    ])