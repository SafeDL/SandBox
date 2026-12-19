# backend/plugins/sut_autoware_plugin.py
import asyncio
import os
import shlex
from typing import Dict, Any, List, Optional
from ..backend_core import PluginBase

MMRHP_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
LAUNCH_CAR_SH = os.environ.get(
    "MMRHP_LAUNCH_CAR_SH",
    os.path.join(MMRHP_ROOT, "experiment", "_Sys", "car", "test_run_car.sh"),
)

class SUTAutowarePlugin(PluginBase):
    id = "sut.autoware"
    commands = ["launch_car", "stop_car"]

    def __init__(self, bus, server=None):
        super().__init__(bus, server)
        self.procs: List[asyncio.subprocess.Process] = []
        self._lock = asyncio.Lock()

    async def handle_command(self, command: str, params: Dict[str, Any]) -> Dict[str, Any]:
        if command == "launch_car":
            return await self.launch_car(params)
        if command == "stop_car":
            return await self.stop_car()
        raise RuntimeError(f"Unsupported command: {command}")

    def _build_env(self, params: Dict[str, Any]) -> Dict[str, str]:
        env = os.environ.copy()
        # 将原 bash 里的 export 放到这里：
        env.setdefault("ROS_DOMAIN_ID", str(params.get("ros_domain_id", os.environ.get("ROS_DOMAIN_ID", "0"))))
        env.setdefault("RMW_IMPLEMENTATION", os.environ.get("RMW_IMPLEMENTATION", "rmw_cyclonedds_cpp"))

        # Keep DDS traffic local-only (no LAN multicast) by default.
        # This is safer than forcing ROS_LOCALHOST_ONLY=1 in some setups.
        local_only = str(os.environ.get("MMRHP_CYCLONEDDS_LOCAL_ONLY", "1"))
        if local_only == "1":
            env.setdefault(
                "CYCLONEDDS_URI",
                f"file://{MMRHP_ROOT}/experiment/_Sys/config/cyclonedds_local_only.xml",
            )
        # 典型 ROS/Autoware 环境
        # env["AUTOWARE_HOME"] = env.get("AUTOWARE_HOME", "/opt/autoware")
        # env["PATH"] = f"{env['AUTOWARE_HOME']}/bin:" + env["PATH"]
        return env

    async def launch_car(self, params: Dict[str, Any]) -> Dict[str, Any]:
        async with self._lock:
            if self.procs:
                await self.bus.publish("sut.autoware.status", {"state": "already_running"})
                return {"status": "already_running"}

            dry_run = bool(params.get("dry_run", False))
            env = self._build_env(params)

            profile = params.get("profile", "autoware_default")
            map_name = params.get("map", "carla_town10")
            vehicle_model = params.get("vehicle_model", "lexus")

            steps: List[Dict[str, str]] = []

            if LAUNCH_CAR_SH:
                # The canonical launcher resolves and validates ROS/Autoware paths.
                cmd = (
                    f"{shlex.quote(LAUNCH_CAR_SH)} "
                    f"--profile {shlex.quote(profile)} "
                    f"--map {shlex.quote(map_name)} "
                    f"--vehicle {shlex.quote(vehicle_model)}"
                )
                steps.append({"name": "launch_car_sh", "cmd": cmd})
            else:
                # 模板：若没有一键脚本，则示例直接拉起 autoware（请按你真实流程替换）
                steps.extend([
                    {
                        "name": "autoware_core",
                        "cmd": "bash -lc 'source /opt/ros/humble/setup.bash && "
                               "source ~/autoware/install/setup.bash && "
                               f"ros2 launch autoware_launch autoware.launch.xml vehicle_model:={shlex.quote(vehicle_model)} map_path:={shlex.quote(map_name)}'"
                    },
                    # 如需 bridge 或 agent 另起进程可继续追加
                    # {"name":"agent","cmd":"bash -lc 'python3 /path/to/agent.py --args ...'"},
                ])

            if dry_run:
                await self.bus.publish("sut.autoware.log", {"message": f"[AUTOWARE] dry-run {steps}"})
                return {"status": "dry_run", "steps": steps}

            for step in steps:
                proc = await self._spawn(step["cmd"], env, step["name"])
                self.procs.append(proc)
                await asyncio.sleep(0.2)

            await self.bus.publish("sut.autoware.status", {"state": "running", "profile": profile, "map": map_name})
            return {"status": "started", "count": len(self.procs)}

    async def stop_car(self) -> Dict[str, Any]:
        async with self._lock:
            if not self.procs:
                return {"status": "not_running"}
            for p in self.procs:
                try:
                    p.terminate()
                except ProcessLookupError:
                    pass
            try:
                await asyncio.wait_for(asyncio.gather(*(p.wait() for p in self.procs)), timeout=8.0)
            except asyncio.TimeoutError:
                for p in self.procs:
                    try:
                        p.kill()
                    except ProcessLookupError:
                        pass
            finally:
                self.procs.clear()
            await self.bus.publish("sut.autoware.status", {"state": "stopped"})
            return {"status": "stopped"}

    async def _spawn(self, cmd: str, env: Dict[str, str], name: str) -> asyncio.subprocess.Process:
        await self.bus.publish("sut.autoware.log", {"message": f"[AUTOWARE] starting {name}: {cmd}"})
        proc = await asyncio.create_subprocess_exec(
            "/bin/bash", "-lc", cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=env
        )
        asyncio.create_task(self._pipe_to_bus(proc.stdout, f"[{name}][stdout]"))
        asyncio.create_task(self._pipe_to_bus(proc.stderr, f"[{name}][stderr]"))
        return proc

    async def _pipe_to_bus(self, stream, prefix: str):
        try:
            while True:
                line = await stream.readline()
                if not line:
                    break
                try:
                    text = line.decode(errors="ignore").rstrip()
                except Exception:
                    text = str(line)
                await self.bus.publish("sut.autoware.log", {"message": f"{prefix} {text}"})
        except Exception as e:
            await self.bus.publish("sut.autoware.log", {"message": f"{prefix} stream error: {e}"})
