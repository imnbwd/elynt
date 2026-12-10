from types import SimpleNamespace

import pytest

from elynt.core.models import Message, ModelRequest
from elynt.models.openai_compatible import OpenAICompatibleProvider


@pytest.mark.asyncio
async def test_openai_stream_usage_is_requested_and_collected():
    options = {}

    class FakeCompletions:
        async def create(self, **kwargs):
            options.update(kwargs)

            async def chunks():
                yield SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            delta=SimpleNamespace(content="Hello", tool_calls=[]),
                            finish_reason="stop",
                        )
                    ],
                    usage=None,
                )
                yield SimpleNamespace(
                    choices=[],
                    usage=SimpleNamespace(
                        prompt_tokens=5, completion_tokens=2, total_tokens=7
                    ),
                )

            return chunks()

    provider = object.__new__(OpenAICompatibleProvider)
    provider.model = "test-model"
    provider.include_stream_usage = True
    provider._client = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))
    events = [
        event async for event in provider.stream(
            ModelRequest(messages=[Message(role="user", content="Hi")])
        )
    ]
    assert options["stream_options"] == {"include_usage": True}
    assert events[-1].response.usage.total_tokens == 7


@pytest.mark.asyncio
async def test_stream_usage_option_can_be_disabled_for_compatible_endpoints():
    provider = object.__new__(OpenAICompatibleProvider)
    provider.model = "test-model"
    provider.include_stream_usage = False
    captured = {}

    class FakeCompletions:
        async def create(self, **kwargs):
            captured.update(kwargs)

            async def chunks():
                yield SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            delta=SimpleNamespace(content="ok", tool_calls=[]),
                            finish_reason="stop",
                        )
                    ],
                    usage=None,
                )

            return chunks()

    provider._client = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))
    await anext(provider.stream(ModelRequest(messages=[Message(role="user", content="Hi")])))
    assert "stream_options" not in captured


@pytest.mark.asyncio
async def test_openai_transient_and_permanent_errors_are_distinguished():
    from elynt.core.exceptions import ProviderError, RetryableProviderError

    class StatusError(Exception):
        def __init__(self, status_code: int) -> None:
            super().__init__(f"HTTP {status_code}")
            self.status_code = status_code

    temporary = OpenAICompatibleProvider._provider_error(StatusError(429), "failed")
    server = OpenAICompatibleProvider._provider_error(StatusError(503), "failed")
    permanent = OpenAICompatibleProvider._provider_error(StatusError(400), "failed")
    assert isinstance(temporary, RetryableProviderError)
    assert isinstance(server, RetryableProviderError)
    assert isinstance(permanent, ProviderError)
    assert not isinstance(permanent, RetryableProviderError)
