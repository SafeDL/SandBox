# backend/video.py
import asyncio
import json
from typing import Dict, Any
from .backend_core import BackendServer

class VideoRelay:
    def __init__(self, server: BackendServer, host: str = "127.0.0.1", port: int = 8766):
        self.server = server
        self.host = host
        self.port = port
        self.clients = set()

    async def handler(self, websocket):
        # Agent 侧连到此端口，发送二进制帧
        self.clients.add(websocket)
        try:
            async for raw in websocket:
                if not isinstance(raw, (bytes, bytearray)):
                    # 控制消息（可选）
                    continue
                buf = memoryview(raw)
                if len(buf) < 8:
                    continue
                header_len = int.from_bytes(buf[:8], byteorder="little", signed=False)
                if header_len > 10 * 1024 * 1024:  # header 不应超过 10MB，防止恶意/损坏包耗尽内存
                    continue
                if len(buf) < 8 + header_len:
                    continue
                header_bytes = bytes(buf[8:8+header_len])
                payload = bytes(buf[8+header_len:])
                try:
                    header = json.loads(header_bytes.decode("utf-8"))
                except Exception:
                    continue
                # 直接转发给前端
                await self.server.send_binary_to_all(header, payload)
        finally:
            self.clients.discard(websocket)

async def run_video_server(server: BackendServer, host="127.0.0.1", port=8766):
    import websockets
    relay = VideoRelay(server, host, port)
    async with websockets.serve(relay.handler, relay.host, relay.port, ping_interval=20, ping_timeout=20, max_size=None, max_queue=None):
        print(f"[VideoRelay] listening at ws://{host}:{port}")
        await asyncio.Future()