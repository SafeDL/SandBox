#!/usr/bin/env python
# -*- coding: utf-8 -*-
# Enhanced Autoware-CARLA Integration Script with Interactive Menu System
# Version: 2.3 (Fixed NPC logic + Optional validation + Safe vehicle cleanup)
# License: MIT

import glob
import os
import sys
import time
import random
import argparse
import logging
import datetime
import math
import threading
import signal
import json
import subprocess
import shutil
from pathlib import Path
from typing import Dict

# 可选依赖
try:
    import setproctitle
    setproctitle.setproctitle('enhanced_integrated_scenario_test')
except Exception:
    pass

try:
    import numpy as np  # 仅用于潜在扩展
except Exception:
    np = None

# 键盘监听
try:
    from pynput import keyboard as kb
except Exception as e:
    print(f"警告: 键盘监听模块未就绪: {e}")
    kb = None

# CARLA Python API路径设置
try:
    sys.path.append(glob.glob('../carla/dist/carla-*%d.%d-%s.egg' % (
        sys.version_info.major,
        sys.version_info.minor,
        'win-amd64' if os.name == 'nt' else 'linux-x86_64'))[0])
except IndexError:
    pass

import carla

# ROS2和Autoware库导入（安全封装）
ROS2_AVAILABLE = True
try:
    import rclpy
    from rclpy.node import Node
    from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped
    from autoware_auto_vehicle_msgs.msg import Engage
    from builtin_interfaces.msg import Time
    from rclpy.qos import QoSProfile, QoSReliabilityPolicy, QoSHistoryPolicy
    from rosgraph_msgs.msg import Clock
    from transforms3d.euler import quat2euler
    print("✓ ROS2和Autoware库加载成功")
except Exception as e:
    ROS2_AVAILABLE = False
    print(f"⚠ ROS2或Autoware库导入失败: {e}")
    print("⚠ Autoware engage功能将被禁用")

# -----------------------------------------------------------------------------
# 日志系统
# -----------------------------------------------------------------------------
class Logger:
    @staticmethod
    def setup(log_file=None, log_level=logging.INFO):
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        if log_file is None:
            log_dir = "logs"
            os.makedirs(log_dir, exist_ok=True)
            log_file = os.path.join(log_dir, f"enhanced_scenario_{ts}.log")
        os.makedirs(os.path.dirname(log_file), exist_ok=True)

        logger = logging.getLogger()
        logger.setLevel(log_level)
        if logger.handlers:
            logger.handlers.clear()

        fh = logging.FileHandler(log_file, encoding='utf-8')
        fh.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - [%(filename)s:%(lineno)d] - %(message)s'))
        ch = logging.StreamHandler(sys.stdout)
        ch.setFormatter(logging.Formatter('%(levelname)s: %(message)s'))
        logger.addHandler(fh); logger.addHandler(ch)

        logger.info("日志系统初始化完成")
        logger.info(f"日志文件路径: {os.path.abspath(log_file)}")
        logger.info(f"日志级别: {logging.getLevelName(log_level)}")
        return logger

    @staticmethod
    def log_system_info():
        import platform
        try:
            import psutil
            mem = f"{psutil.virtual_memory().total / (1024**3):.2f} GB"
            cpu = psutil.cpu_count()
        except Exception:
            mem = "unknown"; cpu = "unknown"
        logging.info("=== 系统信息 ===")
        logging.info(f"操作系统: {platform.system()} {platform.release()}")
        logging.info(f"Python版本: {platform.python_version()}")
        logging.info(f"CPU核心数: {cpu}")
        logging.info(f"内存总量: {mem}")
        logging.info(f"当前工作目录: {os.getcwd()}")
        logging.info("================")

# -----------------------------------------------------------------------------
# 进程/终端管家
# -----------------------------------------------------------------------------
class ProcessSupervisor:
    def __init__(self, session_prefix="validation", terminal_backend=None):
        self.terminal_backend = terminal_backend or os.environ.get("TERMINAL_BACKEND", "auto")
        self.backend = self._choose_backend(self.terminal_backend)
        self.session = f"{session_prefix}_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.handles: Dict[str, dict] = {}
        self._init_tmux_if_needed()

    def _choose_backend(self, pref):
        def which(cmd): return shutil.which(cmd) is not None
        if pref == "tmux" and which("tmux"): return "tmux"
        if pref != "auto": return pref
        if which("tmux"): return "tmux"
        for t in ["gnome-terminal","konsole","xfce4-terminal","mate-terminal","kitty","alacritty","xterm"]:
            if which(t): return t
        return ""

    def _init_tmux_if_needed(self):
        if self.backend == "tmux":
            try:
                subprocess.run(["tmux","has-session","-t",self.session], check=True,
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            except subprocess.CalledProcessError:
                subprocess.run(["tmux","new-session","-d","-s",self.session,"-n","home","bash"], check=True)

    def is_available(self):
        return self.backend != ""

    def start(self, key, title, workdir, cmd, logfile):
        os.makedirs(os.path.dirname(logfile), exist_ok=True)
        wrapped = f"set -euo pipefail; cd '{workdir}'; echo '[Start] {title} '$(date +%F' '%T) | tee -a '{logfile}'; {cmd} |& tee -a '{logfile}'"
        h = {"key": key, "title": title, "workdir": workdir, "cmd": cmd, "log": logfile, "backend": self.backend}
        if self.backend == "tmux":
            tmux_cmd = f"bash -lc \"{wrapped}; echo; echo '[End] {title} '$(date +%F\\ %T) | tee -a '{logfile}'; exec bash\""
            subprocess.run(["tmux","new-window","-t",self.session,"-n",title, tmux_cmd], check=True)
            h["tmux_window"] = title
        elif self.backend == "gnome-terminal":
            p = subprocess.Popen(["gnome-terminal","--title",title,"--","bash","-lc",
                                  f"{wrapped}; echo; echo '[End] {title} '$(date +%F\\ %T) | tee -a '{logfile}'; exec bash"])
            h["pid"] = p.pid
        elif self.backend == "konsole":
            p = subprocess.Popen(["konsole","--hold","-p",f"tabtitle={title}","-e","bash","-lc",
                                  f"{wrapped}; echo; echo '[End] {title} '$(date +%F\\ %T) | tee -a '{logfile}'; exec bash"])
            h["pid"] = p.pid
        elif self.backend == "xfce4-terminal":
            p = subprocess.Popen(["xfce4-terminal","--title",title,"-e",
                                  f"bash -lc \"{wrapped}; echo; echo '[End] {title} '$(date +%F\\ %T) | tee -a '{logfile}'; exec bash\""])
            h["pid"] = p.pid
        elif self.backend == "mate-terminal":
            p = subprocess.Popen(["mate-terminal","--title",title,"--","bash","-lc",
                                  f"{wrapped}; echo; echo '[End] {title} '$(date +%F\\ %T) | tee -a '{logfile}'; exec bash"])
            h["pid"] = p.pid
        elif self.backend == "kitty":
            p = subprocess.Popen(["kitty","--title",title,"bash","-lc",
                                  f"{wrapped}; echo; echo '[End] {title} '$(date +%F\\ %T) | tee -a '{logfile}'; exec bash"])
            h["pid"] = p.pid
        elif self.backend == "alacritty":
            p = subprocess.Popen(["alacritty","--title",title,"-e","bash","-lc",
                                  f"{wrapped}; echo; echo '[End] {title} '$(date +%F\\ %T) | tee -a '{logfile}'; exec bash"])
            h["pid"] = p.pid
        elif self.backend == "xterm":
            p = subprocess.Popen(["xterm","-T",title,"-hold","-e",
                                  f"bash -lc \"{wrapped}; echo; echo '[End] {title} '$(date +%F\\ %T) | tee -a '{logfile}';\""])
            h["pid"] = p.pid
        else:
            raise RuntimeError("没有可用的终端后端（tmux/gnome-terminal/konsole/...）")
        self.handles[key] = h
        logging.info(f"[Supervisor] 启动 {key} -> {logfile}")
        return True

    def stop(self, key):
        if key not in self.handles: return
        h = self.handles[key]
        try:
            if h["backend"] == "tmux":
                subprocess.run(["tmux","kill-window","-t",f"{self.session}:{h['tmux_window']}"], check=True)
            else:
                pid = h.get("pid")
                if pid:
                    try: os.kill(pid, signal.SIGTERM)
                    except ProcessLookupError: pass
        except Exception as e:
            logging.warning(f"[Supervisor] 停止 {key} 异常: {e}")
        finally:
            self.handles.pop(key, None)

    def terminate_all(self):
        for key in list(self.handles.keys()):
            if self.handles[key]["backend"] != "tmux":
                self.stop(key)
        if self.backend == "tmux":
            try: subprocess.run(["tmux","kill-session","-t",self.session], check=True)
            except Exception: pass
        self.handles.clear()

    def status_lines(self):
        lines = []
        for k,h in self.handles.items():
            if h["backend"] == "tmux":
                lines.append(f"- {k} -> tmux:{self.session}:{h.get('tmux_window')}  log={h['log']}")
            else:
                lines.append(f"- {k} -> pid={h.get('pid')}  log={h['log']}")
        return lines

# -----------------------------------------------------------------------------
# 键盘监听
# -----------------------------------------------------------------------------
class EnhancedKeyboardMonitor:
    def __init__(self):
        self.t_pressed = self.r_pressed = self.p_pressed = self.s_pressed = self.q_pressed = False
        self.running = True
        self.listener = None
        self.lock = threading.Lock()
        self.key_stats = {'t':0,'r':0,'p':0,'s':0,'q':0}

    def start(self):
        if kb is None: 
            logging.warning("pynput 不可用，键盘热键不可用")
            return
        self.listener = kb.Listener(on_press=self._on_press)
        self.listener.daemon = True
        self.listener.start()
        logging.info("增强版键盘监听器已启动")
        logging.info("可用控制键: T(碰撞恢复) R(重启) P(暂停) S(停止) Q(退出)")

    def _on_press(self, key):
        try:
            if hasattr(key,'char') and key.char:
                c = key.char.lower()
                with self.lock:
                    if c=='t' and not self.t_pressed: self.t_pressed=True; self.key_stats['t']+=1
                    elif c=='r' and not self.r_pressed: self.r_pressed=True; self.key_stats['r']+=1
                    elif c=='p' and not self.p_pressed: self.p_pressed=True; self.key_stats['p']+=1
                    elif c=='s' and not self.s_pressed: self.s_pressed=True; self.key_stats['s']+=1
                    elif c=='q' and not self.q_pressed: self.q_pressed=True; self.key_stats['q']+=1
        except Exception as e:
            logging.error(f"键盘监听错误: {e}")

    def reset_flags(self):
        with self.lock:
            self.t_pressed = self.r_pressed = self.p_pressed = self.s_pressed = self.q_pressed = False

    def get_pressed_keys(self):
        with self.lock:
            return {'t':self.t_pressed,'r':self.r_pressed,'p':self.p_pressed,'s':self.s_pressed,'q':self.q_pressed}

    def get_stats(self):
        return self.key_stats.copy()

    def stop(self):
        self.running = False
        if self.listener:
            self.listener.stop()
            self.listener.join(timeout=1.0)
        logging.info("键盘监听器已停止")

# -----------------------------------------------------------------------------
# Autoware 目标发布器（仅在 ROS2 可用时定义，避免类型注解报错）
# -----------------------------------------------------------------------------
if ROS2_AVAILABLE:
    class AutowareGoalPublisher(Node):
        def __init__(self, params=None):
            super().__init__("enhanced_autoware_goal_publisher")
            self.params = params or DEFAULT_PARAMETERS
            self.goal_sets = {
                "npc_test": [
                    [-48.4787, -32.6236, 0.0, 0.0, 0.0, -0.715607, 0.698503],
                    [29.7123, -36.908,   0.0, 0.0, 0.0,  0.248181, 0.968714],
                    [-6.22938, 50.2089,  0.0, 0.0, 0.0, -0.999831, 0.0183731]
                ],
                "loop_test": [
                    [-6.22938, 50.2089,  0.0, 0.0, 0.0, -0.999831, 0.0183731],
                    [-48.3957, -19.3472, 0.0, 0.0, 0.0, -0.723422, 0.690406],
                    [54.3231, -47.6682,  0.0, 0.0, 0.0,  0.300639, 0.953738],
                    [26.589,   50.3549,  0.0, 0.0, 0.0, -0.999824, 0.01874]
                ]
            }
            self.waypoint_names = {
                "npc_test": ["NPC起点", "NPC任务终点1", "NPC任务终点2"],
                "loop_test": ["回环起点", "回环路点1", "回环路点2", "回环路点3"]
            }
            self.distance_threshold = self.params["goal_distance_threshold"]
            self.start_point_threshold = self.params["start_point_threshold"]

            self.current_pose = None
            self.latest_clock = Time()
            self.clock_received = False
            self.position_history = []
            self.goal_history = []
            qos = QoSProfile(reliability=QoSReliabilityPolicy.RELIABLE, history=QoSHistoryPolicy.KEEP_LAST, depth=10)

            self.goal_publisher = self.create_publisher(PoseStamped, "/planning/mission_planning/goal", qos)
            self.engage_publisher = self.create_publisher(Engage, "/autoware/engage", qos)

            self.position_subscription = self.create_subscription(
                PoseWithCovarianceStamped,
                "/real_world/follow_adtruck/transformed_with_covariance",
                self.vehicle_position_callback,
                qos
            )
            self.clock_subscription = self.create_subscription(Clock, '/clock', self.clock_callback, qos)

            self.get_logger().info("增强版Autoware目标发布器初始化完成")
            self.stats = {"goals_published":0,"engage_commands":0,"position_updates":0,
                          "navigation_successes":0,"navigation_failures":0}

        def clock_callback(self, msg: Clock):
            self.latest_clock = msg.clock
            self.clock_received = True

        def vehicle_position_callback(self, msg):
            self.current_pose = msg
            self.stats["position_updates"] += 1
            if len(self.position_history) > 100: self.position_history.pop(0)
            self.position_history.append({
                'timestamp': time.time(),
                'x': msg.pose.pose.position.x,
                'y': msg.pose.pose.position.y,
                'z': msg.pose.pose.position.z
            })

        def wait_for_clock(self, timeout_sec: float = 5.0) -> bool:
            start_time = time.time()
            while not self.clock_received and time.time() - start_time < timeout_sec:
                rclpy.spin_once(self, timeout_sec=0.1)
            if self.clock_received:
                self.get_logger().info(f"✓ 接收到时钟信息: {self.latest_clock.sec}.{self.latest_clock.nanosec}")
                return True
            else:
                self.get_logger().warn(f"⚠ 等待时钟信息超时 ({timeout_sec}秒)")
                return False

        def publish_goal(self, goal_pos, description="未知目标"):
            msg = PoseStamped()
            msg.header.stamp = self.latest_clock if self.clock_received else self.get_clock().now().to_msg()
            msg.header.frame_id = "map"
            msg.pose.position.x = float(goal_pos[0]); msg.pose.position.y = float(goal_pos[1]); msg.pose.position.z = float(goal_pos[2])
            msg.pose.orientation.x = float(goal_pos[3]); msg.pose.orientation.y = float(goal_pos[4])
            msg.pose.orientation.z = float(goal_pos[5]); msg.pose.orientation.w = float(goal_pos[6])
            _, _, yaw = quat2euler([goal_pos[6], goal_pos[3], goal_pos[4], goal_pos[5]])
            self.goal_publisher.publish(msg); self.stats["goals_published"] += 1
            self.goal_history.append({'timestamp': time.time(), 'description': description,
                                      'position': goal_pos[:3], 'orientation': goal_pos[3:7], 'yaw': yaw})
            self.get_logger().info(f"   发布目标 [{description}]")

        def publish_engage(self, engage_state, description=""):
            msg = Engage()
            msg.stamp = self.latest_clock if self.clock_received else self.get_clock().now().to_msg()
            msg.engage = engage_state
            self.engage_publisher.publish(msg); self.stats["engage_commands"] += 1

        def calculate_distance(self, x1, y1, x2, y2):
            return math.sqrt((x2 - x1)**2 + (y2 - y1)**2)

        def check_if_at_position(self, goal_pos, custom_threshold=None):
            if self.current_pose is None: return False
            current_x = self.current_pose.pose.pose.position.x
            current_y = self.current_pose.pose.pose.position.y
            threshold = custom_threshold if custom_threshold is not None else self.distance_threshold
            distance = self.calculate_distance(current_x, current_y, goal_pos[0], goal_pos[1])
            return distance < threshold

        def get_current_position_distance_to(self, goal_pos):
            if self.current_pose is None: return float('inf')
            cx = self.current_pose.pose.pose.position.x; cy = self.current_pose.pose.pose.position.y
            return self.calculate_distance(cx, cy, goal_pos[0], goal_pos[1])

        def get_current_position(self):
            if self.current_pose is None: return None
            pos = self.current_pose.pose.pose.position
            return {'x': pos.x, 'y': pos.y, 'z': pos.z, 'timestamp': time.time()}

        def wait_for_position_update(self, timeout_sec=5.0):
            start = time.time()
            while self.current_pose is None and time.time() - start < timeout_sec:
                rclpy.spin_once(self, timeout_sec=0.1)
            return self.current_pose is not None

        def get_statistics(self):
            return self.stats.copy()

# -----------------------------------------------------------------------------
# Traffic Manager 信息
# -----------------------------------------------------------------------------
class TrafficManagerInfo:
    @staticmethod
    def print_info(tm, world):
        logging.info("\n" + "="*50)
        logging.info("Traffic Manager 和 世界设置信息")
        logging.info("="*50)
        settings = world.get_settings()
        logging.info("🌍 世界设置:")
        logging.info(f"  • 同步模式: {settings.synchronous_mode}")
        logging.info(f"  • 固定时间步长: {settings.fixed_delta_seconds}")
        logging.info(f"  • 子步进: {settings.substepping}")
        logging.info(f"  • 最大子步时间: {settings.max_substep_delta_time}")
        logging.info("   Traffic Manager设置:")
        logging.info(f"  • 端口: {tm.get_port()}")
        try:
            is_sync = tm.get_synchronous_mode()
            logging.info(f"  • 同步模式: {is_sync}")
        except:
            logging.info("  • 同步模式: 无法获取")
        try:
            global_distance = getattr(tm, 'get_global_distance_to_leading_vehicle', lambda: None)()
            if global_distance is not None:
                logging.info(f"  • 全局跟车距离: {global_distance} 米")
            else:
                logging.info("  • 全局跟车距离: 无法获取")
        except Exception as e:
            logging.info(f"  • 全局跟车距离: 获取失败 ({e})")
        vehicles = world.get_actors().filter('vehicle.*')
        logging.info(f"\n   当前世界中的车辆: {len(vehicles)} 辆")
        for i, vehicle in enumerate(vehicles):
            try:
                autopilot = vehicle.get_autopilot()
                role = vehicle.attributes.get('role_name', 'unknown')
                vehicle_type = vehicle.type_id.split('.')[-1] if '.' in vehicle.type_id else vehicle.type_id
                logging.info(f"  {i+1:2d}. ID={vehicle.id} 类型={vehicle_type} 角色={role} 自动驾驶={autopilot}")
            except Exception:
                logging.info(f"  {i+1:2d}. ID={vehicle.id} 类型={vehicle.type_id} (信息获取失败)")
        logging.info("="*50 + "\n")

# -----------------------------------------------------------------------------
# CARLA 管理器（修复车辆清理逻辑）
# -----------------------------------------------------------------------------
class CarlaManager:
    def __init__(self, args, params=None):
        self.args = args
        self.params = params or DEFAULT_PARAMETERS
        self.client = None; self.world = None; self.map = None
        self.traffic_manager = None; self.tm_port = args.tm_port
        self.blueprint_library = None; self.spawn_points = []
        
        # 更安全的车辆跟踪
        self.spawned_vehicles = []  # 存储车辆对象，但不直接遍历
        self.spawned_vehicle_ids = set()  # 存储生成的车辆ID
        self.existing_vehicles = {}  # 脚本启动时已存在的车辆
        self.vehicle_configs = VEHICLE_CONFIGS
        
        self.original_settings = None; self.synchronous_master = False
        self.stats = {"vehicles_spawned": 0, "vehicles_destroyed": 0, "spawn_failures": 0, "cleanup_operations": 0}

    def connect(self):
        try:
            self.client = carla.Client(self.args.host, self.args.port)
            self.client.set_timeout(10.0)
            self.world = self.client.get_world(); self.map = self.world.get_map()
            logging.info("🌐 CARLA连接信息:")
            logging.info(f"  • CARLA版本: {self.client.get_client_version()}")
            logging.info(f"  • 服务器地址: {self.args.host}:{self.args.port}")
            logging.info(f"  • 当前地图: {self.map.name}")
            logging.info(f"  • 同步模式: {self.world.get_settings().synchronous_mode}")
            logging.info(f"  • 固定时间步长: {self.world.get_settings().fixed_delta_seconds}")
            self.original_settings = self.world.get_settings()
            self.blueprint_library = self.world.get_blueprint_library()
            self.spawn_points = self.map.get_spawn_points()
            logging.info(f"  • 可用生成点: {len(self.spawn_points)} 个")
            logging.info(f"  • 蓝图库车辆数: {len(self.blueprint_library.filter('vehicle.*'))} 种")
            return True
        except Exception as e:
            logging.error(f"  CARLA连接失败: {e}")
            return False

    def setup_traffic_manager(self):
        tm_connected = False
        try:
            self.traffic_manager = self.client.get_trafficmanager(self.tm_port)
            logging.info(f"✓ 连接到现有Traffic Manager (端口: {self.tm_port})")
            tm_connected = True
        except Exception as e:
            logging.warning(f"⚠ 连接默认 Traffic Manager 失败: {e}")
            try:
                self.tm_port = getattr(self.args, 'alt_tm_port', 8200)
                self.traffic_manager = self.client.get_trafficmanager(self.tm_port)
                logging.info(f"✓ 创建新Traffic Manager (端口: {self.tm_port})")
                tm_connected = True
            except Exception as e2:
                logging.error(f"  无法创建Traffic Manager: {e2}")
                return False

        if tm_connected:
            TrafficManagerInfo.print_info(self.traffic_manager, self.world)
        try:
            self.traffic_manager.set_global_distance_to_leading_vehicle(self.params["following_distance"])
            self.traffic_manager.set_random_device_seed(self.args.seed)
            logging.info("✓ Traffic Manager参数配置完成")
        except Exception as e:
            logging.warning(f"⚠ Traffic Manager参数设置部分失败: {e}")
        return tm_connected

    def get_existing_vehicles(self):
        """记录脚本启动时已存在的车辆，避免误删"""
        existing_actors = self.world.get_actors().filter('vehicle.*')
        logging.info(f"   当前世界中现有车辆: {len(existing_actors)} 辆")
        for vehicle in existing_actors:
            self.existing_vehicles[vehicle.id] = {
                'type': vehicle.type_id,
                'role': vehicle.attributes.get('role_name', 'unknown'),
                'location': vehicle.get_location()
            }
            logging.info(f"   记录现有车辆: ID={vehicle.id}, 角色={vehicle.attributes.get('role_name', 'unknown')}")
        return len(existing_actors)

    def _configure_safe_driving(self, vehicle):
        try:
            self.traffic_manager.auto_lane_change(vehicle, False)
        except: pass
        try:
            self.traffic_manager.distance_to_leading_vehicle(vehicle, self.params["following_distance"])
        except: pass
        try:
            speed_diff = random.uniform(0, self.params["speed_difference"] * 100)
            self.traffic_manager.vehicle_percentage_speed_difference(vehicle, speed_diff)
        except: pass
        try:
            if hasattr(self.traffic_manager, 'set_desired_speed'):
                self.traffic_manager.set_desired_speed(vehicle, self.params["max_speed_limit"])
        except: pass

    def spawn_vehicle(self, vehicle_id, color, spawn_idx, target_idx):
        try:
            bp = self.blueprint_library.find(vehicle_id)
            if color and bp.has_attribute('color'): 
                bp.set_attribute('color', color)
            bp.set_attribute('role_name', 'npc_vehicle_managed')  # 添加标识，便于识别
            
            if spawn_idx >= len(self.spawn_points):
                logging.error(f"  生成点索引超出范围: {spawn_idx}")
                return None
                
            sp = self.spawn_points[spawn_idx]
            sp.location.z = 0.2
            vehicle = self.world.try_spawn_actor(bp, sp)
            
            attempts = 0
            max_attempts = self.params["spawn_retry_attempts"]
            while vehicle is None and attempts < max_attempts:
                attempts += 1
                variance = self.params["spawn_position_variance"]
                modified = carla.Transform(
                    carla.Location(
                        x=sp.location.x + random.uniform(-variance, variance),
                        y=sp.location.y + random.uniform(-variance, variance),
                        z=0.2
                    ),
                    sp.rotation
                )
                vehicle = self.world.try_spawn_actor(bp, modified)
            
            if vehicle is not None:
                # 记录生成的车辆
                self.spawned_vehicles.append(vehicle)
                self.spawned_vehicle_ids.add(vehicle.id)
                self.stats["vehicles_spawned"] += 1
                
                vehicle.set_autopilot(True, self.tm_port)
                if target_idx < len(self.spawn_points):
                    tgt = self.spawn_points[target_idx].location
                    self.traffic_manager.set_path(vehicle, [tgt])
                if self.args.safe_mode: 
                    self._configure_safe_driving(vehicle)
                    
                logging.info(f"  ✓ 生成车辆 ID={vehicle.id}, 类型={vehicle_id}")
                return vehicle
            else:
                self.stats["spawn_failures"] += 1
                logging.warning(f"  ✗ 车辆生成失败: {vehicle_id}")
                return None
                
        except Exception as e:
            logging.error(f"生成车辆错误: {e}")
            self.stats["spawn_failures"] += 1
            return None

    def spawn_vehicles(self):
        """生成NPC车辆"""
        vehicle_types = self.vehicle_configs["types"]
        vehicle_colors = self.vehicle_configs["colors"]
        spawn_indices = self.vehicle_configs["spawn_indices"]
        target_indices = self.vehicle_configs["target_indices"]
        num_vehicles = min(self.args.num_vehicles, len(vehicle_types))
        
        logging.info(f"   准备生成 {num_vehicles} 辆NPC车辆...")
        success_count = 0
        
        for i in range(num_vehicles):
            vehicle = self.spawn_vehicle(
                vehicle_types[i], 
                vehicle_colors[i], 
                spawn_indices[i], 
                target_indices[i]
            )
            if vehicle:
                success_count += 1
            time.sleep(0.05)  # 避免生成冲突
        
        logging.info(f"   成功生成 {success_count}/{num_vehicles} 辆NPC车辆")
        return success_count > 0

    def cleanup_vehicles(self):
        """修复：更安全地清理由本脚本生成的NPC车辆"""
        if not self.spawned_vehicle_ids:
            logging.info("   无需清理车辆（未生成任何NPC车辆）")
            return 0
            
        logging.info(f"   开始清理本脚本生成的 {len(self.spawned_vehicle_ids)} 辆NPC车辆...")
        
        # 先通过ID获取所有仍存在的车辆
        current_actors = self.world.get_actors()
        vehicles_to_cleanup = []
        
        for actor in current_actors:
            if hasattr(actor, 'id') and actor.id in self.spawned_vehicle_ids:
                try:
                    # 检查车辆是否仍然有效
                    if hasattr(actor, 'is_alive') and actor.is_alive:
                        vehicles_to_cleanup.append(actor)
                    elif hasattr(actor, 'get_location'):  # 如果没有 is_alive 属性，尝试获取位置来测试
                        actor.get_location()  # 如果抛出异常，说明已销毁
                        vehicles_to_cleanup.append(actor)
                except Exception:
                    # 车辆已经被销毁，从记录中移除
                    self.spawned_vehicle_ids.discard(actor.id)
                    logging.info(f"  ℹ 车辆 ID={actor.id} 已不存在")
        
        # 先禁用自动驾驶
        for vehicle in vehicles_to_cleanup:
            try:
                vehicle.set_autopilot(False)
            except Exception as e:
                logging.warning(f"  禁用车辆 {vehicle.id} 自动驾驶失败: {e}")
        
        # 等待一段时间让车辆停止
        if vehicles_to_cleanup:
            time.sleep(self.params["cleanup_wait_time"])
        
        # 销毁车辆
        destroyed_count = 0
        for vehicle in vehicles_to_cleanup:
            try:
                vehicle_id = vehicle.id
                # 再次检查车辆是否有效
                try:
                    vehicle.get_location()  # 测试车辆是否仍然有效
                    vehicle.destroy()
                    destroyed_count += 1
                    logging.info(f"  ✓ 销毁车辆 ID={vehicle_id}")
                except RuntimeError as e:
                    if "destroyed actor" in str(e).lower():
                        logging.info(f"  ℹ 车辆 ID={vehicle_id} 已被其他方式销毁")
                    else:
                        logging.warning(f"  ✗ 销毁车辆 ID={vehicle_id} 失败: {e}")
                finally:
                    # 无论是否成功销毁，都从记录中移除
                    self.spawned_vehicle_ids.discard(vehicle_id)
            except Exception as e:
                logging.warning(f"  ✗ 处理车辆 {getattr(vehicle, 'id', 'unknown')} 失败: {e}")
        
        # 清空记录
        self.spawned_vehicles.clear()
        self.spawned_vehicle_ids.clear()
        self.stats["vehicles_destroyed"] += destroyed_count
        self.stats["cleanup_operations"] += 1
        
        logging.info(f"   车辆清理完成，成功清理 {destroyed_count} 辆NPC车辆")
        return destroyed_count

    def has_spawned_vehicles(self):
        """检查是否有已生成的车辆需要清理"""
        return len(self.spawned_vehicle_ids) > 0

    def get_spawned_vehicle_count(self):
        """获取已生成车辆数量"""
        return len(self.spawned_vehicle_ids)

# -----------------------------------------------------------------------------
# 菜单系统
# -----------------------------------------------------------------------------
class MenuSystem:
    @staticmethod
    def display_main_menu():
        print("\n" + "="*70)
        print("   " + " "*20 + "自动驾驶测试系统 - 主菜单" + " "*20 + "   ")
        print("="*70)
        print("   导航测试:")
        print("  1️⃣  到达任务起点")
        print("  5️⃣  点对点导航到终点1")
        print("  8️⃣  导航到回环测试起点")
        print("  9️⃣  导航到NPC任务终点2")
        print()
        print("   NPC环境测试:")
        print("  2️⃣  进行一次NPC测试")
        print("  4️⃣  NPC导航任务(无车)")
        print()
        print("   回环测试:")
        print("  3️⃣  进行一次回环测试")
        print("  6️⃣  进行3次回环测试")
        print("  7️⃣  进行N次回环测试")
        print()
        print("   验证采集控制:")
        print("  🔟  启动验证采集（A1 Recorder + A2 录包 + B 分析器）")
        print("  1️⃣1️⃣  停止验证采集")
        print("  1️⃣2️⃣  查看验证采集状态")
        print()
        print("  退出:")
        print("  0️⃣  退出程序")
        print("="*70)
        print("🎮 可用控制键: T R P S")
        while True:
            try:
                choice = input("   请选择操作 (0-12): ").strip()
                if choice in [str(i) for i in range(0, 13)]:
                    return int(choice)
                else:
                    print("  无效选择，请输入 0-12 之间的数字")
            except KeyboardInterrupt:
                print("\n  用户中断，退出程序")
                return 0

    @staticmethod
    def get_loop_count():
        print("\n" + "="*50)
        print("   回环测试配置")
        print("="*50)
        while True:
            try:
                print("输入具体数字=指定次数；回车=无限；0=取消")
                count = input("   请输入回环测试次数: ").strip()
                if count == "": return -1
                if count == "0": return 0
                num = int(count)
                if num > 0: return num
                else: print("  请输入正整数")
            except ValueError:
                print("  请输入有效的数字")
            except KeyboardInterrupt:
                print("\n  用户中断"); return 0

    @staticmethod
    def confirm_action(message, default_yes=False):
        suffix = " (Y/n)" if default_yes else " (y/N)"
        try:
            resp = input(f"   {message}{suffix}: ").strip().lower()
            if resp == "": return default_yes
            return resp in ['y','yes','是','确认']
        except KeyboardInterrupt:
            print("\n  用户中断"); return False

# -----------------------------------------------------------------------------
# 默认参数与车辆配置
# -----------------------------------------------------------------------------
DEFAULT_PARAMETERS = {
    "wait_before_engage": 2.0,
    "wait_at_waypoint": 5.0,
    "position_check_interval": 0.5,
    "max_position_wait_time": 30.0,
    "cleanup_wait_time": 0.5,
    "wait_after_npc_removal": 5.0,
    "goal_distance_threshold": 8.0,
    "start_point_threshold": 10.0,
    "following_distance": 5.0,
    "speed_difference": 0.1,
    "max_speed_limit": 25,
    "spawn_retry_attempts": 5,
    "spawn_position_variance": 1.0,
    "navigation_timeout": 120.0,
    "engage_retry_attempts": 3,
    "npc_spawn_delay": 5.0,  # 新增：NPC生成延迟
}

VEHICLE_CONFIGS = {
    "types": [
        "vehicle.carlamotors.european_hgv",
        "vehicle.mini.cooper_s",
        "vehicle.nissan.patrol_2021",
        "vehicle.tesla.cybertruck",
        "vehicle.mini.cooper_s"
    ],
    "colors": ["202,88,176","159,0,0","0,38,132",None,"202,88,176"],
    "spawn_indices": [15, 40, 21, 44, 29],
    "target_indices": [5, 19, 17, 8, 8]
}

# -----------------------------------------------------------------------------
# 集成管理器（含一键采集控制）
# -----------------------------------------------------------------------------
class EnhancedIntegratedManager:
    def __init__(self, args):
        self.args = args
        self.params = DEFAULT_PARAMETERS.copy()
        self.update_params_from_args(args)
        # 先初始化容器，避免 AttributeError
        self.paths: Dict[str, str] = {}
        self.flags: Dict[str, bool] = {}
        self.carla_manager = CarlaManager(args, self.params)
        self.autoware_publisher = None
        self.keyboard_monitor = EnhancedKeyboardMonitor()

        self.running = True
        self.test_session_id = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        self.session_stats = {"tests_completed":0,"npc_tests_completed":0,"loop_tests_completed":0,
                            "navigation_successes":0,"navigation_failures":0,"admin_interventions":0,
                            "start_time": time.time()}

        signal.signal(signal.SIGINT, self.signal_handler)
        signal.signal(signal.SIGTERM, self.signal_handler)

        # 路径推导（基于 experiment/Validation）
        self.script_dir = Path(__file__).resolve().parent
        self.integ_dir = self.script_dir.parent
        self.experiment_dir = self.integ_dir.parent
        validation_main = self.experiment_dir / "Validation"
        self.validation_dir = validation_main if validation_main.is_dir() else (self.experiment_dir.parent / "Validation")

        self.a1_dir = self.validation_dir / "A_1_sensor_latency"
        self.a2_dir = self.validation_dir / "A_2_visual_location_error"
        self.b_dir  = self.validation_dir / "B_latency_baseline"
        self.c_dir  = self.validation_dir / "C_path_trajectory_gt"
        self.c_data_dir = self.c_dir / "data"
        self.val_logs_dir = self.validation_dir / "logs"
        self.val_logs_dir.mkdir(parents=True, exist_ok=True)
        # recorder 路径与运行标志
        self.paths["RECORDER_PY"] = str(self.script_dir / "recorder.py")
        self.flags["npc_ego_recorder"] = False
        # 会话级唯一时间戳，贯穿所有子进程
        self.shared_stamp = self.test_session_id  # 用现有 test_session_id 即可

        # 日志路径统一用 shared_stamp（确保所有子进程日志时间戳一致）
        self.paths.update({
            "A1_RECORDER_PY": str(self.a1_dir / "log_recorder_node.py"),
            "A1_CONFIG":      str(self.a1_dir / "config.yaml") if (self.a1_dir / "config.yaml").is_file()
                              else (str(self.validation_dir / "config.yaml") if (self.validation_dir / "config.yaml").is_file() else ""),
            "A1_LOG":         str(self.val_logs_dir / f"A1_recorder_{self.shared_stamp}.log"),
            "A2_REC_SH":      str(self.a2_dir / "a2_bag_recorder_plus.sh"),
            "A2_LOG":         str(self.val_logs_dir / f"A2_bag_{self.shared_stamp}.log"),
            "B_PLANNER_PY":   str(self.b_dir / "planner_latency_analyzer.py"),
            "B_TRACK_PY":     str(self.b_dir / "intelligent_tracking_error_measurer.py"),
            "B_PLANNER_LOG":  str(self.val_logs_dir / f"B_planner_{self.shared_stamp}.log"),
            "B_TRACK_LOG":    str(self.val_logs_dir / f"B_tracking_{self.shared_stamp}.log"),
            "CTE_LOGGER_PY":   str(self.c_dir / "ptgt_topic_logger_yaml.py"),
            "CTE_LOGGER_LOG":  str(self.val_logs_dir / f"CTE_logger_{self.shared_stamp}.log"),
            "CTE_ANALYSIS_PY": str(self.c_dir / "ptgt_topic_logger_analysis.py"),
            "CTE_ANALYSIS_LOG":str(self.val_logs_dir / f"CTE_analysis_{self.shared_stamp}.log"),
        })

        self.supervisor = ProcessSupervisor(session_prefix="validation")
        if not self.supervisor.is_available():
            logging.warning("未找到可用终端后端（tmux/gnome-terminal/...），验证采集将不可用")

        self.flags.update({
            "cte_logger": False,
            "a1_rec": False,
            "a2_bag": False,
            "b_planner": False,
            "b_track": False,
        })
    def start_npc_ego_recorder(self, bind_ids=True, export_topology=True, rate_hz=10.0):
        if self.flags.get("npc_ego_recorder"):
            logging.info("[Recorder] 已在运行"); return True
        rec_py = self.paths.get("RECORDER_PY")
        if not rec_py or not os.path.isfile(rec_py):
            logging.error(f"[Recorder] 找不到 recorder.py: {rec_py}"); return False

        out_dir = str(self.c_data_dir)
        stamp = self.shared_stamp
        role_ego = os.environ.get("AGENT_ROLE_NAME", "pygame_adtruck")

        npc_ids_arg = ""
        npc_role_arg = "--npc-role npc_vehicle_managed"
        if bind_ids and self.carla_manager.spawned_vehicle_ids:
            ids = ",".join(str(i) for i in sorted(self.carla_manager.spawned_vehicle_ids))
            npc_ids_arg = f"--npc-ids \"{ids}\""
            npc_role_arg = ""

        topo_args = "--export-topology --topo-file carla_topology.json --topo-step 2.0" if export_topology else ""
        cmd = (
            f"python3 \"{rec_py}\" --host \"{self.args.host}\" --port {self.args.port} "
            f"--out-dir \"{out_dir}\" --stamp \"{stamp}\" --rate {rate_hz} "
            f"--role-ego \"{role_ego}\" {npc_role_arg} {npc_ids_arg} --use-ros-clock {topo_args}"
        )
        log_path = str(self.val_logs_dir / f"Recorder_{stamp}.log")
        try:
            self.supervisor.start("NPC_EGO_Recorder", "NPC_EGO_Recorder",
                                  workdir=str(self.script_dir), cmd=cmd, logfile=log_path)
            self.flags["npc_ego_recorder"] = True
            logging.info(f"[Recorder] 启动成功，输出 -> {out_dir}/{stamp}")
            return True
        except Exception as e:
            logging.error(f"[Recorder] 启动失败: {e}")
            return False

    def stop_npc_ego_recorder(self):
        if not self.flags.get("npc_ego_recorder"): return
        try:
            self.supervisor.stop("NPC_EGO_Recorder")
        except Exception as e:
            logging.warning(f"[Recorder] 停止异常: {e}")
        finally:
            self.flags["npc_ego_recorder"] = False
            logging.info("[Recorder] 已停止")
    def update_params_from_args(self, args):
        for p in ['wait_before_engage','wait_at_waypoint','position_check_interval',
                  'max_position_wait_time','goal_distance_threshold','start_point_threshold']:
            if hasattr(args, p) and getattr(args, p) is not None:
                self.params[p] = getattr(args, p)
    
    def start_cte_yaml_logger(self, with_start_planner=False):
        if self.flags.get("cte_logger"):
            logging.info("CTE YAML Logger 已在运行"); return True
            
        py = self.paths["CTE_LOGGER_PY"]
        if not os.path.isfile(py):
            logging.error(f"CTE YAML Logger 不存在: {py}"); return False

        out_dir = str(self.c_data_dir)   # 关键：写入 C/data
        stamp = self.shared_stamp        # 与其他组件共用时间戳

        cmd = f"python3 \"{py}\" --out-dir \"{out_dir}\" --stamp \"{stamp}\""
        if with_start_planner:
            cmd += " --with-start-planner"

        try:
            self.supervisor.start("CTE_Logger", "CTE_Logger",
                                workdir=str(self.c_dir),
                                cmd=cmd,
                                logfile=self.paths["CTE_LOGGER_LOG"])
            self.flags["cte_logger"] = True
            logging.info(f"[CTE Logger] 输出目录: {out_dir}")
            logging.info(f"[CTE Logger] 文件: path_{stamp}.log, trajectory_{stamp}.log, transformed_pose_{stamp}.log")
            return True
        except Exception as e:
            logging.error(f"启动 CTE Logger 失败: {e}")
            return False
        
    def signal_handler(self, sig, frame):
        logging.info(f"   接收到信号 {sig}，启动清理流程...")
        self.running = False
        try:
            if hasattr(self, 'supervisor'):
                self.supervisor.terminate_all()
        except Exception as e:
            logging.warning(f"终止验证采集进程异常: {e}")
        if hasattr(self, 'keyboard_monitor'):
            self.keyboard_monitor.stop()

    def initialize(self):
        logging.info("   开始初始化系统组件...")
        if not self.carla_manager.connect():
            logging.error("  CARLA连接失败"); return False
        if not self.carla_manager.setup_traffic_manager():
            logging.error("  Traffic Manager设置失败"); return False
        
        # 记录脚本启动时已存在的车辆
        self.carla_manager.get_existing_vehicles()
        
        if not ROS2_AVAILABLE:
            logging.error("  ROS2/Autoware 未就绪，请检查环境（autoware_auto_vehicle_msgs 等）")
            return False
        try:
            if not rclpy.ok(): rclpy.init()
            self.autoware_publisher = AutowareGoalPublisher(self.params)  # type: ignore[name-defined]
            clock_ok = self.autoware_publisher.wait_for_clock(5.0)
            position_ok = self.autoware_publisher.wait_for_position_update(5.0)
            if clock_ok and position_ok:
                logging.info("  ROS2和Autoware发布器初始化成功")
            else:
                logging.warning("⚠ ROS2初始化部分成功，某些功能可能受限")
        except Exception as e:
            logging.error(f"  ROS2初始化失败: {e}"); return False
        self.keyboard_monitor.start()
        logging.info("  系统初始化完成")
        return True

    # ===== 一键采集控制 =====
    def start_a1_recorder(self):
        if self.flags["a1_rec"]:
            logging.info("A1 Recorder 已在运行"); return True
        if not Path(self.paths["A1_RECORDER_PY"]).is_file():
            logging.error(f"A1 Recorder 不存在: {self.paths['A1_RECORDER_PY']}"); return False
        cfg_arg = f"--config \"{self.paths['A1_CONFIG']}\"" if self.paths["A1_CONFIG"] else ""
        cmd = f"python3 \"{self.paths['A1_RECORDER_PY']}\" {cfg_arg}"
        try:
            self.supervisor.start("A1_Recorder", "A1_Recorder", str(self.a1_dir), cmd, self.paths["A1_LOG"])
            self.flags["a1_rec"] = True; return True
        except Exception as e:
            logging.error(f"启动 A1 Recorder 失败: {e}"); return False

    def start_a2_bag_record(self,
                            lidar_topic="/sensing/lidar/concatenated/pointcloud",
                            odom_topic="/localization/kinematic_state",
                            imu_topic="/sensing/imu/imu",
                            include_tf=True, include_imu=True, include_clock=True,
                            duration_sec=0, name_prefix="a2_session"):
        if self.flags["a2_bag"]:
            logging.info("A2 录包已在运行"); return True
        if not Path(self.paths["A2_REC_SH"]).is_file():
            logging.error(f"A2 录包脚本不存在: {self.paths['A2_REC_SH']}"); return False
        args = [f"--lidar-topic {lidar_topic}", f"--odom-topic {odom_topic}", f"--imu-topic {imu_topic}", f"--name {name_prefix}"]
        if not include_tf: args.append("--no-tf")
        if not include_imu: args.append("--no-imu")
        if not include_clock: args.append("--no-clock")
        if duration_sec and duration_sec > 0: args.append(f"--duration {int(duration_sec)}")
        cmd = f"bash \"{self.paths['A2_REC_SH']}\" " + " ".join(args)
        try:
            self.supervisor.start("A2_BagRecord", "A2_BagRecord", str(self.a2_dir), cmd, self.paths["A2_LOG"])
            self.flags["a2_bag"] = True; return True
        except Exception as e:
            logging.error(f"启动 A2 录包失败: {e}"); return False

    def start_b_analyzers(self):
        ok = True
        if not self.flags["b_planner"] and Path(self.paths["B_PLANNER_PY"]).is_file():
            try:
                self.supervisor.start("B_PlannerLatency", "B_PlannerLatency", str(self.b_dir),
                                      f"python3 \"{self.paths['B_PLANNER_PY']}\"", self.paths["B_PLANNER_LOG"])
                self.flags["b_planner"] = True
            except Exception as e:
                logging.error(f"启动 B Planner 延迟失败: {e}"); ok = False
        if not self.flags["b_track"] and Path(self.paths["B_TRACK_PY"]).is_file():
            try:
                self.supervisor.start("B_TrackingError", "B_TrackingError", str(self.b_dir),
                                      f"python3 \"{self.paths['B_TRACK_PY']}\"", self.paths["B_TRACK_LOG"])
                self.flags["b_track"] = True
            except Exception as e:
                logging.error(f"启动 B 跟踪误差失败: {e}"); ok = False
        return ok

    def stop_all_validation(self):
        logging.info("停止所有由本脚本拉起的验证采集进程...")
        try: self.supervisor.terminate_all()
        except Exception as e: logging.warning(f"终止验证采集进程异常: {e}")
        for k in self.flags: self.flags[k] = False
        logging.info("验证采集已停止")

    def show_validation_status(self):
        lines = self.supervisor.status_lines()
        if not lines: print("  无运行中的验证采集进程")
        else:
            print("  当前验证采集进程：")
            for ln in lines: print("   ", ln)

    def ask_validation_for_loops(self):
        """修改：询问而非强制要求验证采集"""
        print("\n[可选] 回环测试验证采集设置")
        print("建议启动数据采集以获得完整的验证数据，但也可以选择跳过。")
        
        want_validation = MenuSystem.confirm_action("是否启动验证采集", default_yes=True)
        if not want_validation:
            print("  跳过验证采集，继续进行回环测试。")
            return True
        
        # 用户选择启动验证采集
        success = True
        if not self.flags["a2_bag"]:
            if MenuSystem.confirm_action("启动 A2 录包（推荐）", default_yes=True):
                if not self.start_a2_bag_record():
                    print("  启动 A2 录包失败，但继续测试。")
                    success = False
        
        if MenuSystem.confirm_action("启动 A1 Recorder（可选）", default_yes=True):
            self.start_a1_recorder()
        
        if MenuSystem.confirm_action("启动 B 分析器（Planner+Tracking，可选）", default_yes=True):
            self.start_b_analyzers()
        
        return True  # 总是返回 True，不因验证采集失败而阻止测试

    # ===== 业务流程 =====
    def navigate_to_point(self, goal_pos, description="", check_interrupts=True, timeout=None):
        if timeout is None: timeout = self.params["navigation_timeout"]
        logging.info(f"   开始导航到 {description}...")
        self.autoware_publisher.publish_goal(goal_pos, description)  # type: ignore[union-attr]
        time.sleep(self.params['wait_before_engage'])
        self.autoware_publisher.publish_engage(True, f"导航到{description}")  # type: ignore[union-attr]

        reached_goal = False; start_time = time.time()
        while not reached_goal and self.running:
            if time.time() - start_time > timeout:
                logging.warning(f"   导航超时 ({timeout}秒)"); return False, "timeout"
            if ROS2_AVAILABLE: rclpy.spin_once(self.autoware_publisher, timeout_sec=0.1)  # type: ignore[arg-type]
            distance = self.autoware_publisher.get_current_position_distance_to(goal_pos)  # type: ignore[union-attr]
            if distance != float('inf'): logging.info(f"   距离 {description}: {distance:.2f} 米")
            if check_interrupts:
                res = self._check_keyboard_interrupts()
                if res: return False, res
            reached_goal = self.autoware_publisher.check_if_at_position(goal_pos)  # type: ignore[union-attr]
            if reached_goal:
                elapsed = time.time() - start_time
                logging.info(f"  车辆已到达 {description}! (用时: {elapsed:.1f}秒)")
                self.session_stats["navigation_successes"] += 1
                break
            time.sleep(self.params["position_check_interval"])
        if not reached_goal:
            self.session_stats["navigation_failures"] += 1
        time.sleep(self.params['wait_at_waypoint'])
        return reached_goal, "success" if reached_goal else "timeout"

    def _check_keyboard_interrupts(self):
        pressed = self.keyboard_monitor.get_pressed_keys()
        if pressed['t']:
            logging.warning("   管理员干预 (T)"); self.keyboard_monitor.reset_flags(); self.session_stats["admin_interventions"] += 1
            return "admin_interrupt"
        if pressed['r']: self.keyboard_monitor.reset_flags(); return "restart_request"
        if pressed['s']: self.keyboard_monitor.reset_flags(); return "stop_request"
        if pressed['p']: self.keyboard_monitor.reset_flags(); return "pause_request"
        if pressed['q']: self.keyboard_monitor.reset_flags(); self.running=False; return "quit_request"
        return None

    def ensure_at_position(self, target_pos, description, threshold=None):
        threshold = threshold if threshold is not None else self.params["start_point_threshold"]
        if ROS2_AVAILABLE: rclpy.spin_once(self.autoware_publisher, timeout_sec=0.1)  # type: ignore[arg-type]
        distance = self.autoware_publisher.get_current_position_distance_to(target_pos)  # type: ignore[union-attr]
        if distance > threshold:
            success, _ = self.navigate_to_point(target_pos, description, check_interrupts=False)
            return success
        return True

    def execute_option_1(self):
        npc_start = [[-48.4787, -32.6236, 0.0, 0.0, 0.0, -0.715607, 0.698503]][0]
        return self.ensure_at_position(npc_start, "NPC任务起点")

    def execute_option_2(self):
        """修复：执行选项2：进行一次NPC测试（修改生成时机和清理逻辑）"""
        npc_goals = [
            [-48.4787, -32.6236, 0.0, 0.0, 0.0, -0.715607, 0.698503],
            [29.7123, -36.908,   0.0, 0.0, 0.0,  0.248181, 0.968714],
            [-6.22938, 50.2089,  0.0, 0.0, 0.0, -0.999831, 0.0183731]
        ]
        npc_start, npc_end1, npc_end2 = npc_goals
        
        # 1. 确保在起点
        if not self.ensure_at_position(npc_start, "NPC任务起点"): 
            return False
        
        # 2. 发布目标
        self.autoware_publisher.publish_goal(npc_end1, "NPC任务终点1")  # type: ignore[union-attr]
        time.sleep(self.params['wait_before_engage'])
        
        # 3. 发送 engage 命令
        self.autoware_publisher.publish_engage(True, "NPC测试-到终点1")  # type: ignore[union-attr]
        logging.info(f"   已发送 engage 命令，等待 {self.params['npc_spawn_delay']} 秒后生成NPC车辆...")
        
        # 4. 等待指定时间后生成NPC车辆
        time.sleep(self.params['npc_spawn_delay'])
        
        if not self.carla_manager.spawn_vehicles():
            logging.error("NPC车辆生成失败，但继续测试")
        else:
            logging.info("   NPC车辆生成成功，车辆已开始在NPC环境中导航")
            # 启动轨迹 recorder（绑定当前生成的 NPC IDs）
            self.start_npc_ego_recorder(bind_ids=True, export_topology=True, rate_hz=10.0)
        
        # 5. 开始导航监控
        start = time.time()
        reached_end1 = False
        
        while not reached_end1 and self.running:
            if time.time() - start > self.params["navigation_timeout"]:
                logging.warning("导航到任务终点1超时")
                break
            if ROS2_AVAILABLE: 
                rclpy.spin_once(self.autoware_publisher, timeout_sec=0.1)  # type: ignore[arg-type]
            
            dist = self.autoware_publisher.get_current_position_distance_to(npc_end1)  # type: ignore[union-attr]
            if dist != float('inf'): 
                logging.info(f"   距离终点1: {dist:.2f} 米")
            
            # T键碰撞恢复处理
            if self.keyboard_monitor.get_pressed_keys()['t']:
                logging.info("  管理员触发碰撞恢复 (T键)")
                self.keyboard_monitor.reset_flags()
                destroyed = self.carla_manager.cleanup_vehicles()
                logging.info(f"  碰撞恢复：清理了 {destroyed} 辆NPC车辆")
                time.sleep(self.params['wait_after_npc_removal'])
                self.autoware_publisher.publish_engage(True, "NPC测试恢复-到终点1")  # type: ignore[union-attr]
            
            reached_end1 = self.autoware_publisher.check_if_at_position(npc_end1)  # type: ignore[union-attr]
            if reached_end1:
                logging.info("  成功到达NPC任务终点1!")
                break
            time.sleep(self.params["position_check_interval"])
        
        if not reached_end1: 
            # 如果导航失败，也要清理车辆
            if self.carla_manager.has_spawned_vehicles():
                destroyed = self.carla_manager.cleanup_vehicles()
                logging.info(f"  导航失败，清理了 {destroyed} 辆NPC车辆")
            return False
        
        time.sleep(self.params['wait_at_waypoint'])
        
        # 6. 导航到第二个终点
        succ, _ = self.navigate_to_point(npc_end2, "NPC任务终点2", check_interrupts=False)
        
        # 7. 测试完成后清理车辆
        self.stop_npc_ego_recorder()
        if self.carla_manager.has_spawned_vehicles():
            destroyed = self.carla_manager.cleanup_vehicles()
            logging.info(f"  NPC测试完成，清理了 {destroyed} 辆NPC车辆")
        
        return succ

    def execute_option_3(self):
        self.ask_validation_for_loops()  # 修改：询问而非强制
        return self.execute_single_loop()

    def execute_option_4(self):
        npc_goals = [
            [-48.4787, -32.6236, 0.0, 0.0, 0.0, -0.715607, 0.698503],
            [29.7123, -36.908,   0.0, 0.0, 0.0,  0.248181, 0.968714],
            [-6.22938, 50.2089,  0.0, 0.0, 0.0, -0.999831, 0.0183731]
        ]
        npc_start, npc_end1, npc_end2 = npc_goals
        if not self.ensure_at_position(npc_start, "NPC任务起点"): return False
        succ,_ = self.navigate_to_point(npc_end1, "任务终点1", check_interrupts=False)
        if not succ: return False
        succ,_ = self.navigate_to_point(npc_end2, "任务终点2", check_interrupts=False)
        return succ

    def execute_option_5(self):
        npc_end1 = [29.7123, -36.908, 0.0, 0.0, 0.0, 0.248181, 0.968714]
        succ,_ = self.navigate_to_point(npc_end1, "NPC任务终点1", check_interrupts=False)
        return succ

    def execute_option_6(self):
        self.ask_validation_for_loops()  # 修改：询问而非强制
        total = 3; ok = 0
        for i in range(total):
            print(f"   回环测试 {i+1}/{total}")
            if self.execute_single_loop(): ok+=1
            else: break
        return ok==total

    def execute_option_7(self):
        self.ask_validation_for_loops()  # 修改：询问而非强制
        cnt = MenuSystem.get_loop_count()
        if cnt == 0: return False
        done = 0; idx = 0
        try:
            if cnt == -1:
                while self.running:
                    idx += 1
                    res = self.execute_single_loop_with_interrupts()
                    if res == "success": done += 1
                    elif res == "pause":
                        if not MenuSystem.confirm_action("是否继续回环测试", default_yes=True): break
                        self.keyboard_monitor.reset_flags(); idx -= 1
                    elif res == "stop":
                        break
                    else:
                        if not MenuSystem.confirm_action("失败，是否继续", default_yes=False): break
            else:
                while idx < cnt and self.running:
                    idx += 1
                    res = self.execute_single_loop_with_interrupts()
                    if res == "success": done += 1
                    elif res == "pause":
                        if MenuSystem.confirm_action("是否继续回环测试", default_yes=True):
                            self.keyboard_monitor.reset_flags(); idx -= 1
                        else: break
                    elif res == "stop":
                        break
                    else:
                        if not MenuSystem.confirm_action("失败，是否继续", default_yes=False): break
        except KeyboardInterrupt:
            logging.info("  回环测试被用户中断")
        return done > 0

    def execute_option_8(self):
        loop_start = [-6.22938, 50.2089, 0.0, 0.0, 0.0, -0.999831, 0.0183731]
        succ,_ = self.navigate_to_point(loop_start, "回环测试起点", check_interrupts=False)
        return succ

    def execute_option_9(self):
        npc_end2 = [-6.22938, 50.2089, 0.0, 0.0, 0.0, -0.999831, 0.0183731]
        succ,_ = self.navigate_to_point(npc_end2, "NPC任务终点2", check_interrupts=False)
        return succ

    def execute_single_loop(self):
        loop_goals = [
            [-6.22938, 50.2089,  0.0, 0.0, 0.0, -0.999831, 0.0183731],
            [-48.3957, -19.3472, 0.0, 0.0, 0.0, -0.723422, 0.690406],
            [54.3231, -47.6682,  0.0, 0.0, 0.0,  0.300639, 0.953738],
            [26.589,   50.3549,  0.0, 0.0, 0.0, -0.999824, 0.01874]
        ]
        loop_start = loop_goals[0]
        if not self.ensure_at_position(loop_start, "回环测试起点"): return False
        for i in range(1, len(loop_goals)):
            waypoint = loop_goals[i]; name = f"回环路点{i}"
            succ,_ = self.navigate_to_point(waypoint, name, check_interrupts=False)
            if not succ: return False
        succ,_ = self.navigate_to_point(loop_start, "回环测试起点", check_interrupts=False)
        return succ

    def execute_single_loop_with_interrupts(self):
        loop_goals = [
            [-6.22938, 50.2089,  0.0, 0.0, 0.0, -0.999831, 0.0183731],
            [-48.3957, -19.3472, 0.0, 0.0, 0.0, -0.723422, 0.690406],
            [54.3231, -47.6682,  0.0, 0.0, 0.0,  0.300639, 0.953738],
            [26.589,   50.3549,  0.0, 0.0, 0.0, -0.999824, 0.01874]
        ]
        loop_start = loop_goals[0]
        if not self.ensure_at_position(loop_start, "回环测试起点"): return "error"
        for i in range(1, len(loop_goals)):
            waypoint = loop_goals[i]; name = f"回环路点{i}"
            succ, reason = self.navigate_to_point(waypoint, name, check_interrupts=True)
            if not succ:
                if reason == "pause_request": return "pause"
                if reason == "stop_request": return "stop"
                return "error"
        succ, reason = self.navigate_to_point(loop_start, "回环测试起点", check_interrupts=True)
        if not succ:
            if reason == "pause_request": return "pause"
            if reason == "stop_request": return "stop"
            return "error"
        return "success"

    def run_interactive_mode(self):
        logging.info("🎮 启动交互模式")
        print("\n" + "="*70)
        print("   欢迎使用增强版自动驾驶测试系统")
        print("="*70)
        while self.running:
            choice = MenuSystem.display_main_menu()
            if choice == 0: break
            try:
                self.keyboard_monitor.reset_flags()
                if choice in {1,2,3,4,5,6,7,8,9}:
                    ok = self._execute_option(choice)
                elif choice == 10:
                    ok = True
                    if not self.flags["a2_bag"]: ok = ok and self.start_a2_bag_record()
                    if not self.flags["a1_rec"]: ok = ok and self.start_a1_recorder()
                    if not (self.flags["b_planner"] and self.flags["b_track"]): ok = ok and self.start_b_analyzers()
                    # 只启动 C 记录器 → 输出到 Validation/C_path_trajectory_gt/data
                    if not self.flags.get("cte_logger"): ok = ok and self.start_cte_yaml_logger()
                elif choice == 11:
                    self.stop_all_validation(); ok = True
                elif choice == 12:
                    self.show_validation_status(); ok = True
                else:
                    ok = False
                logging.info("执行结果: %s", "成功" if ok else "失败")
                input("\n   按回车键返回主菜单...")
            except KeyboardInterrupt:
                if not MenuSystem.confirm_action("返回主菜单吗", default_yes=True): break
            except Exception as e:
                logging.error(f"执行过程中发生错误: {e}")
                if not MenuSystem.confirm_action("是否继续使用系统", default_yes=True): break

    def _execute_option(self, choice):
        mapping = {
            1:self.execute_option_1, 2:self.execute_option_2, 3:self.execute_option_3,
            4:self.execute_option_4, 5:self.execute_option_5, 6:self.execute_option_6,
            7:self.execute_option_7, 8:self.execute_option_8, 9:self.execute_option_9
        }
        if choice in mapping: return mapping[choice]()
        return False

    def cleanup(self):
        """资源清理（修改为更安全的清理逻辑）"""
        logging.info("   开始资源清理...")
        
        try:
            if hasattr(self, 'supervisor'): 
                self.supervisor.terminate_all()
        except Exception as e:
            logging.warning(f"清理子进程异常: {e}")
        
        if hasattr(self, 'keyboard_monitor'): 
            self.keyboard_monitor.stop()
        
        try:
            # 只清理本脚本生成的车辆
            if self.carla_manager.has_spawned_vehicles():
                destroyed = self.carla_manager.cleanup_vehicles()
                logging.info(f"  清理本脚本生成的车辆: {destroyed} 辆")
            else:
                logging.info(f"  无需清理车辆（未生成NPC车辆）")
        except Exception as e:
            logging.error(f"  CARLA清理出错: {e}")
        
        if ROS2_AVAILABLE and self.autoware_publisher is not None:
            try:
                self.autoware_publisher.destroy_node()  # type: ignore[union-attr]
                if rclpy.ok(): 
                    rclpy.shutdown()
            except Exception as e:
                logging.error(f"  ROS2清理出错: {e}")
        
        logging.info("  资源清理完成")

# -----------------------------------------------------------------------------
# 配置与参数解析
# -----------------------------------------------------------------------------
def load_config_file(config_path):
    try:
        with open(config_path,'r',encoding='utf-8') as f:
            return json.load(f)
    except Exception as e:
        logging.error(f"  加载配置失败: {e}"); return {}

def save_default_config(path):
    default = {
        "description":"增强版自动驾驶测试系统默认配置",
        "version":"2.0",
        "carla":{"host":"127.0.0.1","port":2000,"tm_port":8100,"alt_tm_port":8200},
        "vehicles":{"num_vehicles":5,"seed":42,"safe_mode":True,"batch_spawn":True},
        "navigation": DEFAULT_PARAMETERS,
        "logging":{"level":"INFO","max_log_files":10}
    }
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path,'w',encoding='utf-8') as f: json.dump(default,f,indent=2,ensure_ascii=False)

def parse_arguments():
    ap = argparse.ArgumentParser(description="Enhanced Autoware-CARLA Integration")
    g1 = ap.add_argument_group('CARLA连接参数')
    g1.add_argument('--host', default='127.0.0.1'); g1.add_argument('-p','--port', type=int, default=2000)
    g1.add_argument('--tm-port', type=int, default=8100); g1.add_argument('--alt-tm-port', type=int, default=8200)

    g2 = ap.add_argument_group('车辆参数')
    g2.add_argument('--num-vehicles', type=int, default=5)
    g2.add_argument('--seed', type=int, default=42)
    g2.add_argument('--safe-mode', action='store_true', default=True)
    g2.add_argument('--batch-spawn', action='store_true')

    g3 = ap.add_argument_group('导航参数')
    g3.add_argument('--wait-before-engage', type=float)
    g3.add_argument('--wait-at-waypoint', type=float)
    g3.add_argument('--position-check-interval', type=float)
    g3.add_argument('--max-position-wait-time', type=float)
    g3.add_argument('--goal-distance-threshold', type=float)
    g3.add_argument('--start-point-threshold', type=float)

    g4 = ap.add_argument_group('系统参数')
    g4.add_argument('--config', type=str)
    g4.add_argument('--log-file', type=str)
    g4.add_argument('--log-level', choices=['DEBUG','INFO','WARNING','ERROR'], default='INFO')
    g4.add_argument('--create-default-config', type=str)

    args = ap.parse_args()
    if args.create_default_config:
        save_default_config(args.create_default_config); sys.exit(0)
    if args.config and os.path.exists(args.config):
        cfg = load_config_file(args.config)
        carla_cfg = cfg.get('carla',{}); veh_cfg = cfg.get('vehicles',{}); nav_cfg = cfg.get('navigation',{})
        for k,v in carla_cfg.items():
            attr = k.replace('-','_')
            if hasattr(args,attr) and getattr(args,attr) == ap.get_default(attr):
                setattr(args, attr, v)
        for k,v in veh_cfg.items():
            attr = k.replace('-','_')
            if hasattr(args,attr) and getattr(args,attr) == ap.get_default(attr):
                setattr(args, attr, v)
        for k,v in nav_cfg.items():
            attr = k.replace('-','_')
            if hasattr(args,attr) and getattr(args,attr) is None:
                setattr(args, attr, v)
    return args

# -----------------------------------------------------------------------------
# 主函数
# -----------------------------------------------------------------------------
def main():
    args = parse_arguments()
    log_level = getattr(logging, args.log_level.upper())
    Logger.setup(args.log_file, log_level)
    Logger.log_system_info()

    if not ROS2_AVAILABLE:
        logging.error("ROS2/Autoware 包未加载（如 autoware_auto_vehicle_msgs）。请确认已正确 source 工作区。")
        return 1

    manager = EnhancedIntegratedManager(args)
    try:
        if not manager.initialize():
            logging.error("系统初始化失败"); return 1
        manager.run_interactive_mode()
        return 0
    except KeyboardInterrupt:
        logging.info('程序被用户中断'); return 130
    except Exception as e:
        logging.error(f'运行时错误: {e}')
        import traceback
        for ln in traceback.format_exc().splitlines():
            logging.error(ln)
        return 1
    finally:
        try: manager.cleanup()
        except Exception as e: logging.error(f'清理出错: {e}')

if __name__ == '__main__':
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)