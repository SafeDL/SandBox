# 场景编排插件：把你终端里的”执行选项/流程”封装为一个命令
# NOTE: Draft plugin — reworked to match PluginBase interface.
#       The original draft used get_commands() returning dict and imported
#       non-existent ControlServer.  This version follows the same pattern
#       as sim_carla_plugin / sut_autoware_plugin.
import asyncio
from typing import Any, Dict, Callable
from ..bus import EventBus
from ..backend_core import PluginBase
from .util import emit_log

class ScenarioOrchestratorPlugin(PluginBase):
    id = “scenario.orchestrator.plugin”
    commands = [“run_npc_test”]

    def __init__(self, bus: EventBus, server=None):
        super().__init__(bus, server)
        self.config = {}

    async def handle_command(self, command: str, params: Dict[str, Any]) -> Dict[str, Any]:
        if command == “run_npc_test”:
            return await self.cmd_run_npc_test(params)
        raise RuntimeError(f”Unsupported command: {command}”)

    async def cmd_run_npc_test(self, params: Dict[str, Any]):
        # 这里模拟你的”先起世界 -> 发布目标 -> 等待 -> 评估”的流水线
        await emit_log(self.bus, “scenario”, “Starting NPC test flow...”)
        # 1) 确保世界已起 (模拟延时, 真实实现应通过 backend_core dispatch)
        await asyncio.sleep(0.1)
        # 2) 给 SUT 一个目标 (模拟)
        await asyncio.sleep(0.1)
        # 3) 模拟运行一段时间并发布统计
        for i in range(3):
            await asyncio.sleep(0.8)
            await self.bus.publish(“scenario.progress”, {“step”: i+1, “msg”: “running...”})
        # 4) 输出一个示例指标
        await self.bus.publish(“metrics.ttc.min”, {“seconds”: 3.2})
        await emit_log(self.bus, “scenario”, “NPC test finished.”)
        return {“ok”: True}