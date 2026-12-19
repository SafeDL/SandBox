# backend/agent_video_adapter.py
import asyncio
import io
import json
import numpy as np
from typing import Optional
try:
    from PIL import Image
except ImportError:
    Image = None

VIDEO_WS_URL = "ws://127.0.0.1:8766"

def _pack(header: dict, payload: bytes) -> bytes:
    h = json.dumps(header).encode("utf-8")
    return len(h).to_bytes(8, "little", signed=False) + h + payload

async def connect_video_ws():
    import websockets
    ws = await websockets.connect(VIDEO_WS_URL, max_size=None, max_queue=None)
    return ws

async def send_frame_jpeg(ws, kind: str, frame: np.ndarray, quality: int = 80):
    """
    kind: 'bev' or 'front'
    frame: numpy ndarray (H,W,3) RGB 或 BGR，自动检测
    """
    if Image is None:
        raise RuntimeError("Pillow not installed. pip install pillow")
    if frame is None:
        return
    arr = frame
    # 估计是否 BGR（常见 OpenCV）
    if arr.shape[-1] == 3:
        # 简单启发：如果平均 B>R 很多，可能是 BGR；这里不做重度判断，允许你自行明确
        # 可传入参数 force_bgr=True 来控制，这里简化假设使用 BGR->RGB
        arr = arr[..., ::-1]  # BGR->RGB
    img = Image.fromarray(arr)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    payload = buf.getvalue()
    header = {"type": f"{kind}_frame"}
    await ws.send(_pack(header, payload))

async def send_pygame_surface(ws, kind: str, surface, quality: int = 80):
    """
    kind: 'bev' or 'front'
    surface: pygame.Surface
    """
    import pygame
    if surface is None:
        return
    raw_str = pygame.image.tostring(surface, "RGB")  # 获取 RGB 像素
    w, h = surface.get_size()
    if Image is None:
        raise RuntimeError("Pillow not installed. pip install pillow")
    img = Image.frombytes("RGB", (w, h), raw_str)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    payload = buf.getvalue()
    header = {"type": f"{kind}_frame"}
    await ws.send(_pack(header, payload))

async def demo_loop_from_ndarray():
    """
    演示：假设你在 agent 中周期性获得两路 numpy 帧，调用 send_frame_jpeg 即可。
    """
    ws = await connect_video_ws()
    try:
        import numpy as np
        while True:
            # 生成假数据：彩条
            h, w = 480, 640
            bev = np.zeros((h, w, 3), dtype=np.uint8)
            bev[:, :, 0] = (np.arange(w) % 255)[None, :]
            front = np.zeros((h, w, 3), dtype=np.uint8)
            front[:, :, 1] = (np.arange(h) % 255)[:, None]
            await send_frame_jpeg(ws, "bev", bev)
            await send_frame_jpeg(ws, "front", front)
            await asyncio.sleep(0.05)
    finally:
        await ws.close()