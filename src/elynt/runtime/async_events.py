"""Opt-in, bounded asynchronous export of runtime events."""

from __future__ import annotations

import asyncio
import inspect
import logging
from typing import Literal, Self

from elynt.core.models import RunEvent
from elynt.runtime.events import EventHandler

logger = logging.getLogger(__name__)
OverflowPolicy = Literal["drop_newest", "drop_oldest"]


class AsyncEventExporter:
    """FIFO event subscriber with an explicitly owned background worker.

    An exporter is best-effort: queue overflow never stalls the runtime.
    Subscribe it to EventBus or HookRegistry after calling start(), or use
    an async context manager. Applications must unsubscribe before closing it.
    """

    def __init__(
        self,
        handler: EventHandler,
        *,
        max_queue_size: int = 256,
        overflow: OverflowPolicy = "drop_newest",
        shutdown_timeout: float = 5.0,
    ) -> None:
        if max_queue_size < 1:
            raise ValueError("max_queue_size must be positive.")
        if overflow not in ("drop_newest", "drop_oldest"):
            raise ValueError("overflow must be 'drop_newest' or 'drop_oldest'.")
        if shutdown_timeout <= 0:
            raise ValueError("shutdown_timeout must be positive.")
        self._handler = handler
        self._queue: asyncio.Queue[RunEvent] = asyncio.Queue(maxsize=max_queue_size)
        self._overflow = overflow
        self._shutdown_timeout = shutdown_timeout
        self._worker: asyncio.Task[None] | None = None
        self._closed = False
        self.delivered = 0
        self.failed = 0
        self.dropped = 0

    async def start(self) -> None:
        if self._closed:
            raise RuntimeError("This exporter has been closed.")
        if self._worker is None:
            self._worker = asyncio.create_task(self._consume())

    def __call__(self, event: RunEvent) -> None:
        if self._closed or self._worker is None or self._worker.done():
            raise RuntimeError("Start the exporter before publishing events.")
        snapshot = event.model_copy(deep=True)
        try:
            self._queue.put_nowait(snapshot)
        except asyncio.QueueFull:
            self.dropped += 1
            if self._overflow == "drop_oldest":
                self._queue.get_nowait()
                self._queue.task_done()
                self._queue.put_nowait(snapshot)

    async def _consume(self) -> None:
        while True:
            event = await self._queue.get()
            try:
                # A synchronous sink may perform blocking I/O. Keep it off the
                # event-loop thread while preserving one-worker FIFO delivery.
                if inspect.iscoroutinefunction(self._handler):
                    await self._handler(event)
                else:
                    result = await asyncio.to_thread(self._handler, event)
                    if inspect.isawaitable(result):
                        await result
                self.delivered += 1
            except asyncio.CancelledError:
                self.dropped += 1
                raise
            except Exception as exc:
                self.failed += 1
                logger.warning(
                    "Async event export failed for %s (%s).",
                    event.type,
                    type(exc).__name__,
                )
            finally:
                self._queue.task_done()

    async def flush(self) -> None:
        """Wait for all events accepted so far to be processed."""
        if self._worker is None or self._worker.done():
            raise RuntimeError("Exporter is not running.")
        await self._queue.join()

    async def aclose(self) -> None:
        if self._closed:
            return
        self._closed = True
        worker = self._worker
        if worker is None:
            return
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self._shutdown_timeout
        try:
            await asyncio.wait_for(self._queue.join(), timeout=self._shutdown_timeout)
        except TimeoutError:
            logger.warning("Async event export drain timed out; dropping queued events.")
        finally:
            worker.cancel()
            # A sink can suppress cancellation or await cleanup in finally.
            # Never turn an export drain timeout into an unbounded shutdown.
            try:
                _, pending = await asyncio.wait(
                    {worker}, timeout=max(0.0, deadline - loop.time())
                )
                if pending:
                    logger.warning(
                        "Async event exporter worker did not stop by its deadline; "
                        "its in-flight handler may still be running."
                    )
                    worker.add_done_callback(self._observe_late_worker)
            finally:
                while not self._queue.empty():
                    self._queue.get_nowait()
                    self._queue.task_done()
                    self.dropped += 1
                self._worker = None

    @staticmethod
    def _observe_late_worker(worker: asyncio.Task[None]) -> None:
        # Retrieve eventual exceptions so detached shutdown tasks do not
        # produce unhandled-task warnings, without exposing raw payloads.
        try:
            worker.result()
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            logger.warning(
                "Late async exporter worker failed (%s).",
                type(exc).__name__,
            )

    async def __aenter__(self) -> Self:
        await self.start()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: object,
    ) -> None:
        await self.aclose()
