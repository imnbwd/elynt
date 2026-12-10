import pytest

from elynt.core.models import Message, ModelResponse
from elynt.models.base import BaseModelProvider


class ScriptedProvider(BaseModelProvider):
    def __init__(self, responses: list[ModelResponse]) -> None:
        self.responses = list(responses)
        self.requests = []

    async def complete(self, request):
        self.requests.append(request)
        if not self.responses:
            raise AssertionError("No scripted model response remains.")
        return self.responses.pop(0)


@pytest.fixture
def scripted_provider():
    return ScriptedProvider(
        [ModelResponse(message=Message(role="assistant", content="Hello from Elynt."))]
    )
