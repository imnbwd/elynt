from typing import Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict


class Skill(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    description: str
    instructions: str = ""
    path: str
    revision: str | None = None


@runtime_checkable
class SkillSource(Protocol):
    def load(self, name: str) -> Skill: ...


@runtime_checkable
class SkillCatalog(Protocol):
    def discover(self) -> list[Skill]: ...


@runtime_checkable
class SkillResourceSource(Protocol):
    def read_resource(self, name: str, relative_path: str) -> str: ...
