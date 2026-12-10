"""Bounded event streaming that isolates runtime execution from consumers."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator, AsyncIterator
from typing import cast

_STREAM_END = object()


async def isolate_stream[T](
    source: AsyncIterator[T], *, max_queue_size: int = 64
) -> AsyncGenerator[T, None]:
    """Pump an async iterator independently, with bounded buffering and cancellation.

    Consumer-side processing time is not charged to the source's execution timeout.
    A full queue applies backpressure, preventing unbounded event accumulation.
    Closing this iterator cancels and closes the underlying source.
    """
    if max_queue_size < 1:
        raise ValueError("max_queue_size must be positive.")

    queue: asyncio.Queue[object] = asyncio.Queue(maxsize=max_queue_size)
    failure: BaseException | None = None

    async def pump() -> None:
        nonlocal failure
        try:
            async for item in source:
                await queue.put(item)
                # Let a waiting consumer observe the event before execution advances.
                await asyncio.sleep(0)
        except asyncio.CancelledError as exc:
            task = asyncio.current_task()
            if task is not None and task.cancelling():
                raise
            failure = exc
        except BaseException as exc:
            failure = exc
        finally:
            close = getattr(source, "aclose", None)
            if close is not None:
                try:
                    await close()
                except BaseException as exc:
                    failure = failure or exc
                    # A run timeout can cancel the pump while it is waiting to
                    # deliver an event. The source reports that timeout on close.
                    task = asyncio.current_task()
                    if task is not None:
                        while task.cancelling():
                            task.uncancel()
            task = asyncio.current_task()
            if task is not None and not task.cancelling():
                await queue.put(_STREAM_END)

    producer = asyncio.create_task(pump())
    try:
        while True:
            item = await queue.get()
            if item is _STREAM_END:
                if failure is not None:
                    raise failure
                break
            yield cast(T, item)
    finally:
        if not producer.done():
            producer.cancel()
        await asyncio.gather(producer, return_exceptions=True)
