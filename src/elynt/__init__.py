"""Elynt's small, stable public API for application developers.

Advanced adapters and extension protocols live under their feature packages.
Importing this module does not instantiate or require optional providers.
"""

from elynt.core.agent import Agent
from elynt.core.exceptions import StructuredOutputError
from elynt.core.models import RunEvent, RunResult
from elynt.models import OpenAICompatibleProvider
from elynt.runtime.config import RuntimeConfig
from elynt.runtime.engine import AgentRuntime
from elynt.skills import SkillRegistry
from elynt.tools import tool

__version__ = "0.1.0a1"

__all__ = [
    "Agent",
    "AgentRuntime",
    "OpenAICompatibleProvider",
    "RunEvent",
    "RunResult",
    "RuntimeConfig",
    "SkillRegistry",
    "StructuredOutputError",
    "tool",
    "__version__",
]
