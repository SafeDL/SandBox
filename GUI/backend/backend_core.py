# backend/backend_core.py
import asyncio
import json
import traceback
import importlib
import inspect
from pathlib import Path
from typing import Dict, Any, List, Callable, Optional

from .bus import EventBus

class PluginBase:
    id: str = "base"
    commands: List[str] = []

    def __init__(self, bus: EventBus, server: "BackendServer" = None):
        self.bus = bus
        self.server = server

    async def handle_command(self, command: str, params: Dict[str, Any]) -> Dict[str, Any]:
        raise NotImplementedError

def discover_plugins(bus: EventBus, server: "BackendServer") -> List[PluginBase]:
    plugins = []
    pkg_dir = Path(__file__).parent / "plugins"
    for py in pkg_dir.glob("*.py"):
        if py.name.startswith("__"):
            continue
        mod_name = f"{__package__}.plugins.{py.stem}"
        mod = importlib.import_module(mod_name)
        for _, obj in inspect.getmembers(mod, inspect.isclass):
            # 只加载继承自 PluginBase 的插件
            if issubclass(obj, PluginBase) and obj is not PluginBase:
                inst = obj(bus, server)
                plugins.append(inst)
    return plugins

class BackendServer:
    def __init__(self, host: str = "127.0.0.1", port: int = 8765):
        self.host = host
        self.port = port
        self.bus = EventBus()
        self.clients = set()
        self.plugins: List[PluginBase] = []
        # 注册事件桥
        self.bus.subscribe(self._on_bus_event)

    async def init(self):
        self.plugins = discover_plugins(self.bus, self)

    async def _on_bus_event(self, topic: str, payload: Dict[str, Any]):
        await self.broadcast({"type": "event", "topic": topic, "payload": payload})

    async def log(self, message: str):
        await self.broadcast({"type": "log", "payload": {"message": message}})

    async def handle_message(self, ws, msg: Dict[str, Any]):
        mtype = msg.get("type")
        if mtype == "ping":
            return
        if mtype == "get_plugins":
            await ws.send(json.dumps({
                "type": "plugins_list",
                "payload": [{"id": p.id, "commands": getattr(p, "commands", [])} for p in self.plugins]
            }))
            return

        command = msg.get("command")
        params = msg.get("params", {}) or {}
        cid = msg.get("correlation_id")

        if not command:
            return

        await ws.send(json.dumps({"type": "command_ack", "command": command, "correlation_id": cid}))

        handler = None
        for p in self.plugins:
            if hasattr(p, "commands") and command in p.commands:
                handler = p
                break

        ok = True
        error = None
        result = {}
        try:
            if handler is None:
                raise RuntimeError(f"No plugin handles command: {command}")
            result = await handler.handle_command(command, params)
        except Exception as e:
            ok = False
            error = f"{e}"
            traceback.print_exc()

        await ws.send(json.dumps({
            "type": "command_result",
            "command": command,
            "correlation_id": cid,
            "ok": ok,
            "result": result,
            "error": error
        }))

    async def broadcast(self, obj: Dict[str, Any]):
        if not self.clients:
            return
        data = json.dumps(obj)
        snapshot = list(self.clients)
        results = await asyncio.gather(*[c.send(data) for c in snapshot], return_exceptions=True)
        for client, result in zip(snapshot, results):
            if isinstance(result, Exception):
                self.clients.discard(client)

    async def send_binary_to_all(self, header: Dict[str, Any], payload: bytes):
        # 二进制格式：8字节 headerLen (LE uint64) + header(JSON utf-8) + payload(bytes)
        if not self.clients:
            return
        header_bytes = json.dumps(header).encode("utf-8")
        header_len = len(header_bytes)
        prefix = (header_len).to_bytes(8, byteorder="little", signed=False)
        packet = prefix + header_bytes + payload
        snapshot = list(self.clients)
        results = await asyncio.gather(*[c.send(packet) for c in snapshot], return_exceptions=True)
        for client, result in zip(snapshot, results):
            if isinstance(result, Exception):
                self.clients.discard(client)

    async def ws_handler(self, websocket):
        self.clients.add(websocket)
        try:
            await self.log("Client connected")
            async for raw in websocket:
                if isinstance(raw, bytes):
                    # 本系统不接受来自前端的二进制，agent 会直连后端，统一走 text 或专用端点
                    continue
                try:
                    msg = json.loads(raw)
                except Exception:
                    continue
                await self.handle_message(websocket, msg)
        finally:
            self.clients.discard(websocket)
            await self.log("Client disconnected")

async def run_server():
    import websockets
    server = BackendServer()
    await server.init()
    async with websockets.serve(server.ws_handler, server.host, server.port, ping_interval=20, ping_timeout=20, max_size=None, max_queue=None):
        print(f"[Backend] WebSocket server at ws://{server.host}:{server.port}")
        await asyncio.Future()

if __name__ == "__main__":
    asyncio.run(run_server())