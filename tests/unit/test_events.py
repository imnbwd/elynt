import pytest

from elynt.core.models import RunEvent
from elynt.runtime.events import EventBus, HookRegistry


@pytest.mark.asyncio
async def test_event_bus_and_hooks_dispatch():
    received = []
    bus = EventBus()
    hooks = HookRegistry()
    bus.subscribe(lambda event: received.append(event.type))
    hooks.register("run.started", lambda event: received.append("hook:" + event.type))
    event = RunEvent(type="run.started", run_id="r1")
    await bus.publish(event)
    await hooks.dispatch(event)
    assert received == ["run.started", "hook:run.started"]
