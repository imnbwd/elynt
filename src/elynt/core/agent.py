from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel

from elynt.core.verification import OutcomeVerifier


@dataclass(slots=True)
class Agent:
    """Declarative configuration for one agent."""

    name: str
    instructions: str
    tools: Sequence[Any] = field(default_factory=tuple)
    skills: Sequence[str] = field(default_factory=tuple)
    memory: bool = False
    model: str | None = None
    output_type: type[BaseModel] | None = None
    verifier: OutcomeVerifier | None = None
    dynamic_tools: bool = False
    dynamic_skills: bool = False

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("Agent name must not be empty.")
        if not self.instructions.strip():
            raise ValueError("Agent instructions must not be empty.")
        if self.output_type is not None and (
            not isinstance(self.output_type, type)
            or not issubclass(self.output_type, BaseModel)
        ):
            raise TypeError("output_type must be a Pydantic BaseModel subclass.")
