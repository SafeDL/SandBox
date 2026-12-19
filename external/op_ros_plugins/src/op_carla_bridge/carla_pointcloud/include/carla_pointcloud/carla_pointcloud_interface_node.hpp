#ifndef CARLA_POINTCLOUD__CARLA_POINTCLOUD_INTERFACE_NODE_HPP_
#define CARLA_POINTCLOUD__CARLA_POINTCLOUD_INTERFACE_NODE_HPP_

#include <memory>
#include <string>

#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <tf2_ros/buffer.h>
#include <tf2_ros/transform_listener.h>

class PointCloudInterface : public rclcpp::Node
{
public:
  explicit PointCloudInterface(const rclcpp::NodeOptions & node_options);

private:
  void process_scan(const sensor_msgs::msg::PointCloud2::ConstSharedPtr scan_msg);

  rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr carla_cloud_sub_;
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr localization_cloud_pub_;
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr perception_cloud_pub_;

  std::shared_ptr<tf2_ros::Buffer> tf_buffer_;
  std::shared_ptr<tf2_ros::TransformListener> tf_listener_;
  std::string output_frame_;
};

#endif  // CARLA_POINTCLOUD__CARLA_POINTCLOUD_INTERFACE_NODE_HPP_
