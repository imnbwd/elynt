class ElyntError(Exception):
    """Base exception for Elynt."""


class ProviderError(ElyntError):
    """Raised when a model provider cannot complete a request."""


class RetryableProviderError(ProviderError):
    """Transient provider failure; safe to retry before a stream emits events."""


class ContextBudgetError(ElyntError):
    """The latest turn and fixed context cannot fit within the token budget."""


class ToolNotFoundError(ElyntError):
    """Raised when a requested tool is not registered."""


class SkillNotFoundError(ElyntError):
    """Raised when a configured skill cannot be loaded."""


class SessionBusyError(ElyntError):
    """Raised when another run is active in the same session."""


class SessionNotFoundError(ElyntError):
    """Raised when a session identifier does not exist."""


class RunNotFoundError(ElyntError):
    """Raised when a run identifier does not exist."""


class SessionScopeError(ElyntError):
    """Raised when an existing session's trusted owner/memory scope differs."""


class SessionRecoveryRequiredError(ElyntError):
    """Unpaired prior tool calls require explicit recovery before a new run."""


class RuntimeLimitError(ElyntError):
    """Raised when a configured execution limit is reached."""


class RunTimeoutError(ElyntError):
    """Raised when a run exceeds its total time budget."""


class StructuredOutputError(ElyntError):
    """Safe error for invalid final JSON or a failed Pydantic schema check."""

    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(f"Structured output validation failed ({reason}).")
