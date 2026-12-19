from ..bus import EventBus

async def emit_log(bus: EventBus, topic: str, message: str):
    await bus.publish("log", {"topic": topic, "message": message})