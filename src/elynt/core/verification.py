"""Application-defined outcome checks, separate from schema validation."""
from typing import Protocol

from elynt.core.exceptions import ElyntError
from elynt.core.models import RunContext, RunResult


class OutcomeVerifier(Protocol):
    async def __call__(self, result: RunResult, context: RunContext) -> bool: ...


class OutcomeVerificationError(ElyntError):
    """The application did not accept the proposed final outcome."""
