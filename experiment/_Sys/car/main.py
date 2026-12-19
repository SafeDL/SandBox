#!/usr/bin/env python

# Copyright (c) 2018-2020 Intel Corporation
#
# This work is licensed under the terms of the MIT license.
# For a copy, see <https://opensource.org/licenses/MIT>.

"""
This module provides a robust wrapper for testing Autonomous Agents for CARLA,
addressing agent loading, sensor management, ROS integration, and proper lifecycle.
"""

from __future__ import print_function

import argparse
import logging
import importlib
import os
import sys
import atexit
import signal
import traceback
import pygame
import weakref
import numpy as np
import math
import time

# 初始化ROS2，这是实例化任何ROS2节点（包括Agent）前的第一步
try:
    import rclpy
    rclpy.init()
    print("rclpy initialized successfully.")
except ImportError:
    print("Warning: rclpy not found. ROS2-based agents will fail.")
except Exception as e:
    print(f"Error initializing rclpy: {e}")


try:
    import carla
    from carla import ColorConverter as cc
except ImportError:
    raise RuntimeError('Cannot import carla, make sure carla-0.9.15-py3.7-linux-x86_64.egg is in your PYTHONPATH')

from srunner.scenariomanager.carla_data_provider import CarlaDataProvider
from srunner.scenariomanager.timer import GameTime

# ======================================================================================================================
# -- Agent Wrapper ---------------------------------------------------------------------------------------------------
# ======================================================================================================================

class AgentWrapper:
    """
    Wraps the user-defined agent, sets up its sensors, and feeds it data.
    """
    def __init__(self, agent_path, agent_params, ego_vehicle):
        self._agent_path = agent_path
        self._agent_params = agent_params
        self._ego_vehicle = ego_vehicle
        self.agent = None
        self._sensors = {} # {'sensor_id': [sensor_actor, data_queue, sensor_transform]}

        # 动态加载Agent
        try:
            module_path, class_name = self._agent_path.rsplit('.', 1)
            module_obj = importlib.import_module(module_path)
            agent_class = getattr(module_obj, class_name)
            
            # 实例化Agent，传入车辆和参数
            self.agent = agent_class(self._ego_vehicle, **self._agent_params)
            print(f"Successfully instantiated agent: {class_name}")

        except Exception as e:
            logging.error(f"Could not instantiate agent from {self._agent_path}: {e}")
            traceback.print_exc()
            raise

        self._setup_sensors()

    def _setup_sensors(self):
        """
        Creates the sensors defined by the agent's sensors() method.
        """
        world = self._ego_vehicle.get_world()
        bp_library = world.get_blueprint_library()
        
        # 确保Agent有sensors方法
        if not hasattr(self.agent, 'sensors') or not callable(self.agent.sensors):
            raise AttributeError("Agent must have a callable 'sensors()' method that returns a list of sensor specs.")

        for sensor_spec in self.agent.sensors():
            try:
                bp = bp_library.find(str(sensor_spec['type']))
                for attr, value in sensor_spec.items():
                    if attr not in ['type', 'id', 'transform']:
                        bp.set_attribute(str(attr), str(value))

                sensor_id = str(sensor_spec['id'])
                transform = sensor_spec.get('transform', carla.Transform())
                
                sensor_actor = world.spawn_actor(bp, transform, attach_to=self._ego_vehicle)
                
                # 创建一个数据队列来接收传感器数据
                data_queue = carla.libcarla.ServerSideSensor.get_queue(sensor_actor)
                
                self._sensors[sensor_id] = [sensor_actor, data_queue, transform]
                print(f"Created sensor: {sensor_id} ({sensor_spec['type']})")

            except Exception as e:
                logging.error(f"Error creating sensor {sensor_spec.get('id', 'N/A')}: {e}")
                self.destroy() # 如果一个传感器创建失败，清理所有已创建的
                raise

    def tick(self, timestamp):
        """
        Retrieves sensor data from queues and prepares it for the agent.
        """
        input_data = {}
        for sensor_id, (sensor_actor, data_queue, _) in self._sensors.items():
            # 从队列中获取数据，设置一个小的超时以避免阻塞
            data = data_queue.get(timeout=0.1)
            
            # --- 数据修正和增强 ---
            if isinstance(data, carla.GnssMeasurement):
                # GNSS数据通常直接可用
                input_data[sensor_id] = data
            elif isinstance(data, carla.IMUMeasurement):
                # IMU数据通常直接可用
                input_data[sensor_id] = data
            elif isinstance(data, carla.LidarMeasurement):
                # 修正LiDAR数据，添加下游需要的字段
                points = np.frombuffer(data.raw_data, dtype=np.dtype('f4'))
                points = np.reshape(points, (int(points.shape[0] / 4), 4))
                
                # 重要的注意：CARLA的LidarMeasurement没有直接提供ring和time字段。
                # ring ID需要根据每个点的垂直角度计算，这取决于具体的LiDAR模型。
                # Autoware的许多节点依赖于这些字段。这是一个简化的处理，实际应用可能需要更复杂的映射。
                # 这里我们只传递 x, y, z, intensity
                input_data[sensor_id] = (data, points)
            elif isinstance(data, carla.Image):
                # 图像数据，可以根据需要转换
                input_data[sensor_id] = data
            else:
                input_data[sensor_id] = data

        # 添加车辆自身的状态信息，这对于Agent至关重要
        input_data['velocity'] = self._ego_vehicle.get_velocity()
        input_data['transform'] = self._ego_vehicle.get_transform()
        
        # 修正 yaw_rate (角速度)
        # CARLA get_angular_velocity() 返回的是 deg/s
        # ROS 通常需要 rad/s
        angular_velocity = self._ego_vehicle.get_angular_velocity()
        yaw_rate_rad_s = math.radians(angular_velocity.z)
        input_data['angular_velocity'] = angular_velocity # 保留原始值
        input_data['yaw_rate'] = yaw_rate_rad_s # 提供转换后的值

        return input_data

    def destroy(self):
        """
        Destroy all sensors.
        """
        for sensor_id, (sensor_actor, _, _) in self._sensors.items():
            if sensor_actor is not None:
                sensor_actor.stop()
                sensor_actor.destroy()
                print(f"Destroyed sensor: {sensor_id}")
        self._sensors.clear()
        
        # 调用Agent自身的清理方法（如果存在）
        if self.agent and hasattr(self.agent, 'destroy') and callable(self.agent.destroy):
            self.agent.destroy()
            print("Called agent's destroy() method.")

# ======================================================================================================================
# -- Main Application Logic ------------------------------------------------------------------------------------------
# ======================================================================================================================

class CarlaRunner:
    """
    Main application class.
    """
    def __init__(self, args):
        self.args = args
        self.world = None
        self.client = None
        self.ego_vehicle = None
        self.agent_wrapper = None
        self.display = None
        self.font = None

    def _initialize_world(self):
        """Connect to CARLA and set up the world."""
        try:
            self.client = carla.Client(self.args.host, self.args.port)
            self.client.set_timeout(20.0)
            
            # 根据模式加载地图
            if self.args.mode == 'free':
                map_name = self.args.free_map_name
            else:
                # 在此可以添加其他模式的地图逻辑，例如从场景配置中读取
                map_name = "Town04" # 默认
            
            current_map_name = self.client.get_world().get_map().name.split('/')[-1]
            if current_map_name != map_name:
                self.world = self.client.load_world(map_name)
            else:
                self.world = self.client.get_world()

            # 设置同步模式，这对于Agent测试至关重要
            settings = self.world.get_settings()
            settings.synchronous_mode = True
            settings.fixed_delta_seconds = 0.05  # 20 FPS
            self.world.apply_settings(settings)

            CarlaDataProvider.set_client(self.client)
            CarlaDataProvider.set_world(self.world)
            print(f"Successfully connected to CARLA. Running in SYNCHRONOUS mode on map '{map_name}'.")

        except Exception as e:
            logging.error(f"Error connecting to CARLA or setting up world: {e}")
            raise

    def _spawn_ego_vehicle(self):
        """Spawn the ego vehicle based on CLI arguments."""
        blueprint_library = self.world.get_blueprint_library()
        bp = blueprint_library.find(self.args.ego_vehicle_bp)
        bp.set_attribute('role_name', self.args.ego_vehicle_role_name)

        if self.args.mode == 'free' and self.args.free_agent_pose:
            try:
                parts = [float(p) for p in self.args.free_agent_pose.split(',')]
                if len(parts) != 6: raise ValueError
                loc = carla.Location(x=parts[0], y=parts[1], z=parts[2])
                rot = carla.Rotation(pitch=parts[3], yaw=parts[4], roll=parts[5])
                spawn_point = carla.Transform(loc, rot)
                print(f"Spawning ego vehicle at specified pose: {spawn_point}")
            except (ValueError, IndexError):
                logging.error(f"Invalid format for --free-agent-pose. Use 'x,y,z,pitch,yaw,roll'. Spawning at random point.")
                spawn_point = self.world.get_map().get_spawn_points()[0]
        else:
            spawn_point = self.world.get_map().get_spawn_points()[0]
            print(f"Spawning ego vehicle at random spawn point: {spawn_point}")

        self.ego_vehicle = self.world.try_spawn_actor(bp, spawn_point)
        if self.ego_vehicle is None:
            raise RuntimeError("Failed to spawn ego vehicle. Is there a collision at the spawn point?")
        
        CarlaDataProvider.register_actor(self.ego_vehicle)
        print(f"Spawned ego vehicle: {self.ego_vehicle.type_id} with ID {self.ego_vehicle.id}")

    def run_loop(self):
        """Main game loop."""
        if self.args.enable_pygame:
            pygame.init()
            self.display = pygame.display.set_mode((800, 600), pygame.HWSURFACE | pygame.DOUBLEBUF)
            self.font = pygame.font.Font(pygame.font.get_default_font(), 20)
        
        clock = pygame.time.Clock()

        try:
            while True:
                if self.args.enable_pygame:
                    for event in pygame.event.get():
                        if event.type == pygame.QUIT:
                            return

                # Tick the world and wait for the snapshot
                self.world.tick()
                snapshot = self.world.wait_for_tick()
                GameTime.on_carla_tick(snapshot.timestamp)

                # Get sensor data and run the agent
                input_data = self.agent_wrapper.tick(snapshot.timestamp)
                control = self.agent_wrapper.agent.run_step(input_data)
                
                # Apply control to the vehicle
                if isinstance(control, carla.VehicleControl):
                    self.ego_vehicle.apply_control(control)
                
                # Update Pygame display
                if self.args.enable_pygame:
                    self.display.fill((0, 0, 0)) # Black background
                    text_surface = self.font.render(f'Sim Time: {snapshot.timestamp.elapsed_seconds:.2f}', True, (255, 255, 255))
                    self.display.blit(text_surface, (8, 8))
                    pygame.display.flip()

        except Exception as e:
            logging.error(f"An error occurred in the main loop: {e}")
            traceback.print_exc()

    def cleanup(self):
        """Perform cleanup operations."""
        print("\nStarting application cleanup...")
        
        # Restore async mode
        if self.world:
            settings = self.world.get_settings()
            settings.synchronous_mode = False
            settings.fixed_delta_seconds = None
            self.world.apply_settings(settings)
            print("World settings restored to asynchronous mode.")

        if self.agent_wrapper:
            self.agent_wrapper.destroy()
        
        # We spawned the ego vehicle, so we destroy it
        if self.ego_vehicle and self.ego_vehicle.is_alive:
            self.ego_vehicle.destroy()
            print("Ego vehicle destroyed.")

        if self.args.enable_pygame:
            pygame.quit()
        
        # 关闭 rclpy
        if 'rclpy' in sys.modules and rclpy.ok():
            rclpy.shutdown()
            print("rclpy shut down.")
            
        print("Cleanup finished. Exiting.")

    def execute(self):
        """Main execution flow."""
        atexit.register(self.cleanup)
        signal.signal(signal.SIGINT, lambda signum, frame: sys.exit(0))
        signal.signal(signal.SIGTERM, lambda signum, frame: sys.exit(0))
        
        try:
            self._initialize_world()
            self._spawn_ego_vehicle()
            
            agent_params = {
                'host': self.args.host,
                'port': self.args.port,
                'role_name': self.args.ego_vehicle_role_name
            }
            self.agent_wrapper = AgentWrapper(self.args.agent, agent_params, self.ego_vehicle)
            
            self.run_loop()

        except Exception as e:
            logging.error("Execution failed.")
            traceback.print_exc()

def main():
    """Main function."""
    parser = argparse.ArgumentParser(description="CARLA Agent Runner")
    parser.add_argument('--host', default='localhost', help='IP of the CARLA simulator host')
    parser.add_argument('--port', default=2000, type=int, help='TCP port to listen to')
    parser.add_argument('--agent', required=True, help='Path to the agent class, e.g., "team_code.my_agent.MyAgent"')
    parser.add_argument('--mode', default='free', choices=['free', 'scenario'], help='Execution mode')
    parser.add_argument('--free-map-name', default='fsm_lab_sandbox_right_hand_driving_scene', help='Map for free mode')
    parser.add_argument('--free-agent-pose', help="Initial pose for the agent in free mode, 'x,y,z,pitch,yaw,roll'")
    parser.add_argument('--ego-vehicle-bp', default='vehicle.dodge.charger_police', help='Blueprint of the ego vehicle')
    parser.add_argument('--ego-vehicle-role-name', default='ego_vehicle', help='Role name for the ego vehicle')
    parser.add_argument('--enable-pygame', action='store_true', help='Enable Pygame visualization window')

    args = parser.parse_args()
    logging.basicConfig(format='%(levelname)s: %(message)s', level=logging.INFO)

    runner = None
    try:
        runner = CarlaRunner(args)
        runner.execute()
    except Exception:
        logging.error("Unhandled exception in main!")
    finally:
        print("Main function exiting.")

if __name__ == '__main__':
    main()