# backend/run_all.py
import asyncio
from .backend_core import BackendServer
from .video import run_video_server

async def main():
    server = BackendServer()
    await server.init()
    import websockets
    core = websockets.serve(server.ws_handler, server.host, server.port, ping_interval=20, ping_timeout=20, max_size=None, max_queue=None)
    video = run_video_server(server, host="127.0.0.1", port=8766)
    print(f"[Backend] WS: ws://{server.host}:{server.port}, VideoRelay: ws://127.0.0.1:8766")
    await asyncio.gather(core, video, return_exceptions=False)

if __name__ == "__main__":
    asyncio.run(main())