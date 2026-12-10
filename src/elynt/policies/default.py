from elynt.core.models import RunContext, ToolCall
from elynt.policies.base import PolicyDecision


class AllowAllPolicy:
    """Default policy for local development; applications should narrow access."""

    async def authorize(
        self,
        tool_call: ToolCall,
        context: RunContext,
    ) -> PolicyDecision:
        return PolicyDecision.ALLOW
