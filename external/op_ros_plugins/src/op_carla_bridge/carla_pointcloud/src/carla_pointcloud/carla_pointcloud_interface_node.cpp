#include "carla_pointcloud/carla_pointcloud_interface_node.hpp"

#include <functional>
#include <utility>

#include <pcl_ros/transforms.hpp>

PointCloudInterface::PointCloudInterface(const rclcpp::NodeOptions & node_options)
: Node("carla_pointcloud_interface_node", node_options),
  output_frame_(declare_parameter<std::string>("output_frame", "base_link"))
{
  tf_buffer_ = std::make_shared<tf2_ros::Buffer>(get_clock());
  tf_listener_ = std::make_shared<tf2_ros::TransformListener>(*tf_buffer_);

  carla_cloud_sub_ = create_subscription<sensor_msgs::msg::PointCloud2>(
    "carla_pointcloud", rclcpp::SensorDataQoS(),
    std::bind(&PointCloudInterface::process_scan, this, std::placeholders::_1));

  localization_cloud_pub_ = create_publisher<sensor_msgs::msg::PointCloud2>(
    "/sensing/lidar/top/outlier_filtered/pointcloud", rclcpp::SensorDataQoS());
  perception_cloud_pub_ = create_publisher<sensor_msgs::msg::PointCloud2>(
    "/sensing/lidar/concatenated/pointcloud", rclcpp::SensorDataQoS());
}

void PointCloudInterface::process_scan(
  const sensor_msgs::msg::PointCloud2::ConstSharedPtr scan_msg)
{
  sensor_msgs::msg::PointCloud2 transformed_cloud;
  if (!pcl_ros::transformPointCloud(
      output_frame_, *scan_msg, transformed_cloud, *tf_buffer_))
  {
    RCLCPP_WARN_THROTTLE(
      get_logger(), *get_clock(), 5000,
      "Cannot transform CARLA point cloud from '%s' to '%s'",
      scan_msg->header.frame_id.c_str(), output_frame_.c_str());
    return;
  }

  transformed_cloud.header.stamp = scan_msg->header.stamp;
  localization_cloud_pub_->publish(transformed_cloud);
  perception_cloud_pub_->publish(std::move(transformed_cloud));
}

#include "rclcpp_components/register_node_macro.hpp"
RCLCPP_COMPONENTS_REGISTER_NODE(PointCloudInterface)
