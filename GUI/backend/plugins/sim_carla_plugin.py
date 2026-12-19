# backend/plugins/sim_carla_plugin.py
from __future__ import annotations
import os
import asyncio
from typing import Any, Dict, Callable, Optional

try:
    import carla  # 需安装 CARLA Python API
except Exception:
    carla = None

from ..bus import EventBus
from ..backend_core import PluginBase
from .util import emit_log


class WorldLauncher:
    """改造自你的脚本：支持从传入 env 获取配置、阻塞式调用以便放入线程池"""
    def __init__(self, env: Optional[Dict[str, str]] = None):
        e = env or os.environ
        self.local_host = e.get("SIMULATOR_LOCAL_HOST", "127.0.0.1")
        self.port = int(e.get("SIMULATOR_PORT", "2000"))
        self.frame_rate = float(e.get("AGENT_FRAME_RATE", "20"))
        self.bridge_mode = e.get("OP_BRIDGE_MODE", "free")
        self.map_name = e.get("FREE_MAP_NAME", "Town05")
        self.client = None
        self.world = None

    def load_world_blocking(self):
        if carla is None:
            raise RuntimeError("CARLA Python API not installed. Please install carla package or wheel.")

        self.client = carla.Client(self.local_host, self.port)
        self.client.set_timeout(20.0)

        exist_world_name = os.path.basename(self.client.get_world().get_map().name)
        if exist_world_name == self.map_name:
            self.world = self.client.get_world()
            return True
        else:
            maps_list = self.client.get_available_maps()
            # 将短名转为全名
            for m in maps_list:
                if os.path.basename(m) == self.map_name:
                    self.map_name = m
                    break

            if self.bridge_mode == "free" or self.bridge_mode == "":
                try:
                    self.client.load_world(self.map_name)
                    self.world = self.client.get_world()
                    if self.world is not None:
                        settings = self.world.get_settings()
                        settings.fixed_delta_seconds = 1.0 / float(self.frame_rate)
                        # settings.synchronous_mode = True  # 如需同步模式可开启
                        self.world.apply_settings(settings)
                except RuntimeError as e:
                    raise RuntimeError(
                        f"The current map list is: {[os.path.basename(m) for m in maps_list]}, "
                        f"'{self.map_name}' is not supported! detail={e}"
                    )
            else:
                raise NotImplementedError("Waiting for Implementation...")

            return self.world.get_map().name


class CarlaSimPlugin(PluginBase):
    id = "sim.carla.plugin"
    commands = ["launch_world", "toggle_pause_simulation", "stop_validation_pack"]

    def __init__(self, bus: EventBus, server=None):
        super().__init__(bus, server)
        self.connected = False
        self.client = None
        self.world = None
        self.tm = None

        self.default_host = os.environ.get("SIMULATOR_LOCAL_HOST", "127.0.0.1")
        self.default_port = int(os.environ.get("SIMULATOR_PORT", "8000"))
        self.default_map = os.environ.get("FREE_MAP_NAME", "Town05")

    async def handle_command(self, command: str, params: Dict[str, Any]) -> Dict[str, Any]:
        if command == "launch_world":
            return await self.cmd_launch_world(params)
        if command == "toggle_pause_simulation":
            return await self.cmd_toggle_pause(params)
        if command == "stop_validation_pack":
            return await self.cmd_stop_all(params)
        raise RuntimeError(f"Unsupported command: {command}")

    async def cmd_launch_world(self, params: Dict[str, Any]):
        host = params.get("host", self.default_host)
        port = int(params.get("port", self.default_port))
        free_map = params.get("map", self.default_map)
        env_override = {
            "SIMULATOR_LOCAL_HOST": host,
            "SIMULATOR_PORT": str(port),
            "FREE_MAP_NAME": free_map,
            "AGENT_FRAME_RATE": os.environ.get("AGENT_FRAME_RATE", "20"),
            "OP_BRIDGE_MODE": os.environ.get("OP_BRIDGE_MODE", "free"),
        }

        await emit_log(self.bus, "carla.launch", f"Connecting to CARLA at {host}:{port}, map={free_map}")

        launcher = WorldLauncher(env_override)
        loop = asyncio.get_event_loop()
        try:
            result = await loop.run_in_executor(None, launcher.load_world_blocking)
        except Exception as e:
            await emit_log(self.bus, "carla.error", f"Launch failed: {e}")
            raise

        if result is True:
            map_name = os.path.basename(launcher.world.get_map().name)
            await emit_log(self.bus, "carla.launch", f"World already active: '{map_name}'")
        else:
            map_name = os.path.basename(result)
            await emit_log(self.bus, "carla.launch", f"World loaded: '{map_name}'")

        self.client = launcher.client
        self.world = launcher.world
        try:
            self.tm = self.client.get_trafficmanager()
        except Exception:
            self.tm = None
        self.connected = True

        await self.bus.publish("carla.state", {"connected": True, "map": map_name, "host": host, "port": port})
        return {"ok": True, "map": map_name, "host": host, "port": port}

    async def cmd_toggle_pause(self, params: Dict[str, Any]):
        if not self.connected or self.world is None:
            raise RuntimeError("CARLA not connected")

        def _toggle():
            settings = self.world.get_settings()
            # 示例：切换 no_rendering_mode 作为占位逻辑
            new_flag = not getattr(settings, "no_rendering_mode", False)
            settings.no_rendering_mode = new_flag
            self.world.apply_settings(settings)
            return new_flag

        loop = asyncio.get_event_loop()
        flag = await loop.run_in_executor(None, _toggle)
        await emit_log(self.bus, "carla.sim", f"Toggled 'no_rendering_mode' -> {flag}")
        return {"paused_flag": flag}

    async def cmd_stop_all(self, params: Dict[str, Any]):
        if self.world:
            def _cleanup():
                try:
                    settings = self.world.get_settings()
                    settings.no_rendering_mode = False
                    # settings.synchronous_mode = False
                    settings.fixed_delta_seconds = None
                    self.world.apply_settings(settings)
                except Exception:
                    pass
            loop = asyncio.get_event_loop()
            await loop.run_in_executor(None, _cleanup)

        self.connected = False
        self.client = None
        self.world = None
        self.tm = None
        await emit_log(self.bus, "carla.cleanup", "Stopped and reset world settings.")
        await self.bus.publish("carla.state", {"connected": False})
        return {"stopped": True}