from enum import StrEnum
from typing import Protocol

from elynt.core.models import RunContext, ToolCall


class PolicyDecision(StrEnum):
    ALLOW = "allow"
    DENY = "deny"
    REQUIRE_APPROVAL = "require_approval"


class ExecutionPolicy(Protocol):
    async def authorize(
        self,
        tool_call: ToolCall,
        context: RunContext,
    ) -> PolicyDecision: ...
