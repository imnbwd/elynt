from __future__ import annotations

import inspect
import json
import logging
from collections.abc import AsyncIterator
from typing import Any

from elynt.core.exceptions import ProviderError, RetryableProviderError
from elynt.core.models import (
    Message,
    ModelRequest,
    ModelResponse,
    ModelStreamEvent,
    ToolCall,
    Usage,
)
from elynt.models.base import BaseModelProvider

logger = logging.getLogger(__name__)


class OpenAICompatibleProvider(BaseModelProvider):
    """Adapter for OpenAI and OpenAI-compatible chat-completions APIs."""

    def __init__(
        self,
        model: str,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: float = 60.0,
        include_stream_usage: bool = True,
    ) -> None:
        try:
            from openai import AsyncOpenAI
        except ImportError as exc:
            raise ImportError(
                "OpenAICompatibleProvider requires the optional 'openai' dependency. "
                "Install it with: pip install elynt[openai]"
            ) from exc

        self.model = model
        # Some OpenAI-compatible endpoints do not support stream_options.
        self.include_stream_usage = include_stream_usage
        self._client: Any = AsyncOpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=timeout,
            max_retries=0,  # Avoid multiplying SDK retries with runtime retries.
        )
        self._closed = False

    async def aclose(self) -> None:
        """Close the owned SDK client; safe to call more than once."""
        if self._closed:
            return
        close = getattr(self._client, "close", None)
        if callable(close):
            result = close()
            if inspect.isawaitable(result):
                await result
        self._closed = True

    async def complete(self, request: ModelRequest) -> ModelResponse:
        try:
            response = await self._client.chat.completions.create(
                **self._request_payload(request),
                stream=False,
            )
        except Exception as exc:
            raise self._provider_error(exc, "Model request failed") from exc

        if not response.choices:
            raise ProviderError("Model response contained no choices.")
        choice = response.choices[0]
        message = choice.message
        calls = [
            ToolCall(
                id=call.id or f"call_{index}",
                name=call.function.name,
                arguments=self._parse_arguments(call.function.arguments),
            )
            for index, call in enumerate(message.tool_calls or [])
        ]
        usage = None
        if response.usage:
            usage = Usage(
                prompt_tokens=response.usage.prompt_tokens,
                completion_tokens=response.usage.completion_tokens,
                total_tokens=response.usage.total_tokens,
            )
        return ModelResponse(
            message=Message(
                role="assistant",
                content=message.content,
                tool_calls=calls,
            ),
            finish_reason=choice.finish_reason,
            usage=usage,
        )

    async def stream(self, request: ModelRequest) -> AsyncIterator[ModelStreamEvent]:
        accumulated_text: list[str] = []
        tool_parts: dict[int, dict[str, str]] = {}
        finish_reason: str | None = None
        usage: Usage | None = None
        stream: Any | None = None

        try:
            payload = self._request_payload(request)
            if self.include_stream_usage:
                payload["stream_options"] = {"include_usage": True}
            created_stream = await self._client.chat.completions.create(
                **payload,
                stream=True,
            )
            stream = created_stream
            async for chunk in created_stream:
                if getattr(chunk, "usage", None):
                    usage = Usage(
                        prompt_tokens=chunk.usage.prompt_tokens,
                        completion_tokens=chunk.usage.completion_tokens,
                        total_tokens=chunk.usage.total_tokens,
                    )
                for choice in chunk.choices:
                    delta = choice.delta
                    if delta.content:
                        accumulated_text.append(delta.content)
                        yield ModelStreamEvent(kind="text_delta", delta=delta.content)
                    for part in (getattr(delta, "tool_calls", None) or []):
                        slot = tool_parts.setdefault(
                            part.index,
                            {"id": "", "name": "", "arguments": ""},
                        )
                        if part.id:
                            slot["id"] = part.id
                        if part.function and part.function.name:
                            slot["name"] += part.function.name
                        if part.function and part.function.arguments:
                            slot["arguments"] += part.function.arguments
                    if choice.finish_reason:
                        finish_reason = choice.finish_reason
        except Exception as exc:
            raise self._provider_error(exc, "Streaming model request failed") from exc
        finally:
            if stream is not None:
                await self._close_stream(stream)

        calls = [
            ToolCall(
                id=part["id"] or f"call_{index}",
                name=part["name"],
                arguments=self._parse_arguments(part["arguments"]),
            )
            for index, part in sorted(tool_parts.items())
        ]
        yield ModelStreamEvent(
            kind="response",
            response=ModelResponse(
                message=Message(
                    role="assistant",
                    content="".join(accumulated_text) or None,
                    tool_calls=calls,
                ),
                finish_reason=finish_reason,
                usage=usage,
            ),
        )

    @staticmethod
    async def _close_stream(stream: Any) -> None:
        """Close a provider stream on exhaustion, failure, or cancellation."""
        close = getattr(stream, "close", None)
        if not callable(close):
            close = getattr(stream, "aclose", None)
        if not callable(close):
            return
        try:
            result = close()
            if inspect.isawaitable(result):
                await result
        except Exception as exc:
            # Cleanup must not mask the original provider error or cancellation.
            logger.warning("Provider stream cleanup failed (%s).", type(exc).__name__)

    def _request_payload(self, request: ModelRequest) -> dict[str, Any]:
        messages: list[dict[str, Any]] = []
        for message in request.messages:
            item: dict[str, Any] = {"role": message.role}
            if message.content is not None:
                item["content"] = message.content
            if message.name:
                item["name"] = message.name
            if message.tool_call_id:
                item["tool_call_id"] = message.tool_call_id
            if message.tool_calls:
                item["tool_calls"] = [
                    {
                        "id": call.id,
                        "type": "function",
                        "function": {
                            "name": call.name,
                            "arguments": json.dumps(call.arguments),
                        },
                    }
                    for call in message.tool_calls
                ]
            messages.append(item)

        payload: dict[str, Any] = {
            "model": request.model or self.model,
            "messages": messages,
        }
        if request.tools:
            payload["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": definition.name,
                        "description": definition.description,
                        "parameters": definition.parameters,
                    },
                }
                for definition in request.tools
            ]
        if request.temperature is not None:
            payload["temperature"] = request.temperature
        if request.max_tokens is not None:
            payload["max_tokens"] = request.max_tokens
        return payload

    @staticmethod
    def _provider_error(exc: Exception, label: str) -> ProviderError:
        from openai import APIConnectionError, APITimeoutError

        status = getattr(exc, "status_code", None)
        transient_status = isinstance(status, int) and (
            status in (408, 409, 425, 429) or status >= 500
        )
        error_type = (
            RetryableProviderError
            if transient_status or isinstance(exc, (APIConnectionError, APITimeoutError))
            else ProviderError
        )
        return error_type(f"{label}: {exc}")

    @staticmethod
    def _parse_arguments(raw: str | None) -> dict[str, Any]:
        if not raw:
            return {}
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            return {"__invalid_json__": raw}
        return parsed if isinstance(parsed, dict) else {"__invalid_value__": parsed}
