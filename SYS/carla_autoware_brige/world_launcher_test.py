import os
import carla


class WorldLauncher(object):
    def __init__(self):
        self.local_host = os.environ["SIMULATOR_LOCAL_HOST"]
        self.port = int(os.environ["SIMULATOR_PORT"])
        self.frame_rate = float(os.environ["AGENT_FRAME_RATE"])
        self.bridge_mode = os.environ["OP_BRIDGE_MODE"]
        self.map_name = os.environ["FREE_MAP_NAME"]
        self.strict_sync = int(os.environ.get("STRICT_SYNC", "0"))
        self.client = None
        self.world = None
    
    def load_world(self):
        """
        加载世界并配置严格同步模式
        """
        self.client = carla.Client(self.local_host, self.port)
        self.client.set_timeout(20)

        # 检查世界是否已初始化
        exist_world_name = self.client.get_world().get_map().name
        exist_world_name = os.path.basename(exist_world_name)
        
        if exist_world_name == self.map_name:
            self.world = self.client.get_world()
            world_loaded = True
        else:
            # 获取所有可用地图
            maps_list = self.client.get_available_maps()
            target_map = None
            
            for map_path in maps_list:
                temp_map_name = os.path.basename(map_path)
                if temp_map_name == self.map_name:
                    target_map = map_path
                    break
            
            if self.bridge_mode == "free" or self.bridge_mode == '':
                try:
                    if target_map:
                        self.client.load_world(target_map)
                        self.world = self.client.get_world()
                        world_loaded = self.world.get_map().name
                    else:
                        raise RuntimeError(f"Map '{self.map_name}' not found!")
                except RuntimeError:
                    available_maps = [os.path.basename(map_path) for map_path in maps_list]
                    raise RuntimeError(f"The current map list is: {available_maps}, '{self.map_name}' is not supported!")
            else:
                raise NotImplementedError("Waiting for Implementation...")
        
        # 严格同步模式配置（改造清单第1项）
        if self.strict_sync:
            self._configure_strict_sync_mode()
        else:
            self._configure_normal_mode()
            
        return world_loaded

    def _configure_strict_sync_mode(self):
        """
        配置严格同步模式：固定步长+同步运行
        这是改造清单第1项的核心实现
        """
        settings = self.world.get_settings()
        
        # 启用同步模式和固定步长
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = 1.0 / self.frame_rate
        
        # 应用设置
        self.world.apply_settings(settings)
        
        print(f"=== 严格同步模式已启用 ===")
        print(f"同步模式: {settings.synchronous_mode}")
        print(f"固定步长: {settings.fixed_delta_seconds:.4f}s ({self.frame_rate}Hz)")
        print(f"此处为全局唯一配置，后续任何模块不得再改世界设置")
        
        # 验证配置是否生效
        current_settings = self.world.get_settings()
        assert current_settings.synchronous_mode == True, "同步模式设置失败"
        assert abs(current_settings.fixed_delta_seconds - 1.0/self.frame_rate) < 1e-6, "固定步长设置失败"
        
    def _configure_normal_mode(self):
        """
        配置普通模式（保持向后兼容）
        """
        settings = self.world.get_settings()
        settings.fixed_delta_seconds = 1.0 / self.frame_rate
        # 注意：在非严格同步模式下，不强制设置synchronous_mode
        self.world.apply_settings(settings)
        
        print(f"=== 普通模式已启用 ===")
        print(f"固定步长: {settings.fixed_delta_seconds:.4f}s ({self.frame_rate}Hz)")

    def get_world_info(self):
        """
        获取世界信息用于调试
        """
        if self.world:
            settings = self.world.get_settings()
            return {
                "map_name": os.path.basename(self.world.get_map().name),
                "synchronous_mode": settings.synchronous_mode,
                "fixed_delta_seconds": settings.fixed_delta_seconds,
                "frame_rate": 1.0 / settings.fixed_delta_seconds if settings.fixed_delta_seconds > 0 else "variable"
            }
        return None


if __name__ == "__main__":
    world_launcher = WorldLauncher()
    world_name = world_launcher.load_world()
    
    if world_name and isinstance(world_name, str):
        print(f"Launch world '{world_name}' successful!")
        
        # 显示世界配置信息
        world_info = world_launcher.get_world_info()
        if world_info:
            print("=== World Configuration ===")
            for key, value in world_info.items():
                print(f"{key}: {value}")
        
        print("Please enjoy!")
        
    elif isinstance(world_name, bool) and world_name:
        print(f"World {os.environ['FREE_MAP_NAME']} has been successfully launched before!")
        
        # 在严格同步模式下，仍需要确保设置正确
        if world_launcher.strict_sync:
            world_launcher._configure_strict_sync_mode()
            
        print("Please enjoy!")
        
    else:
        print("Launch world failed!")
        exit(1)