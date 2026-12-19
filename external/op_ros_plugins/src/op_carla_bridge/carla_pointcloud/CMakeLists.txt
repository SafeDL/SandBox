cmake_minimum_required(VERSION 3.14)
project(carla_pointcloud)

if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 17)
endif()

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake_auto REQUIRED)
ament_auto_find_build_dependencies()

ament_auto_add_library(carla_pointcloud_interface SHARED
  src/carla_pointcloud/carla_pointcloud_interface_node.cpp
)

rclcpp_components_register_node(carla_pointcloud_interface
  PLUGIN "PointCloudInterface"
  EXECUTABLE carla_pointcloud_node
)

ament_auto_package(
  INSTALL_TO_SHARE
    launch
)
