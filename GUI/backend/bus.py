# backend/bus.py
import asyncio
from typing import Callable, Awaitable, Dict, Any, List

class EventBus:
  def __init__(self):
    self._subs: List[Callable[[str, Dict[str, Any]], Awaitable[None]]] = []

  def subscribe(self, cb: Callable[[str, Dict[str, Any]], Awaitable[None]]):
    self._subs.append(cb)

  async def publish(self, topic: str, payload: Dict[str, Any]):
    await asyncio.gather(*(cb(topic, payload) for cb in list(self._subs)), return_exceptions=True)