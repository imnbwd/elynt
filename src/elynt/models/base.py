from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from types import TracebackType
from typing import Protocol, Self, runtime_checkable

from elynt.core.models import ModelRequest, ModelResponse, ModelStreamEvent


@runtime_checkable
class ModelProvider(Protocol):
    async def complete(self, request: ModelRequest) -> ModelResponse: ...

    def stream(self, request: ModelRequest) -> AsyncIterator[ModelStreamEvent]: ...


class BaseModelProvider(ABC):
    """Convenience base class; adapters may override stream for token streaming."""

    @abstractmethod
    async def complete(self, request: ModelRequest) -> ModelResponse:
        raise NotImplementedError

    async def stream(self, request: ModelRequest) -> AsyncIterator[ModelStreamEvent]:
        response = await self.complete(request)
        if response.message.content:
            yield ModelStreamEvent(kind="text_delta", delta=response.message.content)
        yield ModelStreamEvent(kind="response", response=response)

    async def aclose(self) -> None:
        """Release provider-owned resources. Stateless providers may keep this no-op."""
        return None

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        await self.aclose()
