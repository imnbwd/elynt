"""Bounded, run-local artifact storage and a paginated read tool."""
from __future__ import annotations

from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Protocol
from uuid import uuid4

from elynt.core.models import ToolCall
from elynt.tools.base import ToolExecutionContext, ToolOutput, stringify_tool_output, tool
from elynt.tools.middleware import ToolNext
from elynt.tools.registry import ToolRegistry


@dataclass(frozen=True, slots=True)
class Artifact:
    id: str
    length: int


class ArtifactStore(Protocol):
    def put(self, content: str) -> Artifact | None: ...
    def read(self, artifact_id: str, offset: int, limit: int) -> str: ...


ArtifactStoreFactory = Callable[[int], AbstractContextManager[ArtifactStore]]


def memory_artifact_store(max_chars: int) -> AbstractContextManager[ArtifactStore]:
    return nullcontext(InMemoryArtifactStore(max_chars))


class FileArtifactStore:
    """Bounded UTF-8 artifacts in a private, temporary directory for one run."""

    def __init__(self, max_chars: int, *, directory: str | Path | None = None) -> None:
        if max_chars < 1:
            raise ValueError("Artifact capacity must be positive.")
        self.max_chars = max_chars
        self._directory = directory
        self._temp: TemporaryDirectory[str] | None = None
        self._used = 0
        self._lengths: dict[str, int] = {}

    def __enter__(self) -> FileArtifactStore:
        if self._temp is not None:
            raise RuntimeError("Artifact store is already open.")
        self._temp = TemporaryDirectory(prefix="elynt-", dir=self._directory)
        self._lengths.clear()
        self._used = 0
        return self

    def __exit__(self, *_: object) -> None:
        if self._temp is not None:
            self._temp.cleanup()
            self._temp = None
            self._lengths.clear()
            self._used = 0

    def _root(self) -> Path:
        if self._temp is None:
            raise RuntimeError("Artifact store is not open.")
        return Path(self._temp.name)

    def put(self, content: str) -> Artifact | None:
        root = self._root()
        if len(content) > self.max_chars - self._used:
            return None
        artifact = Artifact(uuid4().hex, len(content))
        path = root / artifact.id
        try:
            with path.open("x", encoding="utf-8", newline="") as stream:
                stream.write(content)
        except BaseException:
            path.unlink(missing_ok=True)
            raise
        self._lengths[artifact.id] = artifact.length
        self._used += artifact.length
        return artifact

    def read(self, artifact_id: str, offset: int, limit: int) -> str:
        if offset < 0 or limit < 1:
            raise ValueError("Invalid artifact range.")
        root = self._root()
        length = self._lengths[artifact_id]  # Reject arbitrary paths before opening.
        if offset >= length:
            return ""
        with (root / artifact_id).open(encoding="utf-8", newline="") as stream:
            # Offsets are Unicode characters, not UTF-8 bytes. Skip bounded chunks.
            remaining = offset
            while remaining:
                chunk = stream.read(min(remaining, 8192))
                if not chunk:
                    return ""
                remaining -= len(chunk)
            return stream.read(min(limit, length - offset))


class InMemoryArtifactStore:
    """One instance per run. No artifact access across runs or sessions."""

    def __init__(self, max_chars: int) -> None:
        if max_chars < 1:
            raise ValueError("Artifact capacity must be positive.")
        self.max_chars = max_chars
        self._used = 0
        self._data: dict[str, str] = {}

    def put(self, content: str) -> Artifact | None:
        if len(content) > self.max_chars - self._used:
            return None
        artifact = Artifact(uuid4().hex, len(content))
        self._data[artifact.id] = content
        self._used += artifact.length
        return artifact

    def read(self, artifact_id: str, offset: int, limit: int) -> str:
        if offset < 0 or limit < 1:
            raise ValueError("Invalid artifact range.")
        return self._data[artifact_id][offset:offset + limit]


class ArtifactMiddleware:
    """Preserve successful oversized outputs before dispatcher truncation."""

    def __init__(self, store: ArtifactStore, threshold: int) -> None:
        self.store = store
        self.threshold = threshold

    def register_reader(self, registry: ToolRegistry) -> None:
        @tool(name="elynt_read_artifact")
        async def read_artifact(artifact_id: str, offset: int = 0) -> ToolOutput:
            """Read an Artifact reference from this run, starting at a character offset."""
            size = max(1, self.threshold - 48)
            try:
                page = self.store.read(artifact_id, offset, size)
            except (KeyError, ValueError):
                return ToolOutput("Artifact or offset unavailable.", is_error=True)
            return ToolOutput(f"Offset {offset}; characters {len(page)}\n{page}")

        registry.add(read_artifact)

    async def __call__(
        self, call: ToolCall, context: ToolExecutionContext, call_next: ToolNext
    ) -> Any:
        value = await call_next(call.arguments)
        if call.name == "elynt_read_artifact":
            return value
        if isinstance(value, ToolOutput) and value.is_error:
            return value
        content = value.content if isinstance(value, ToolOutput) else stringify_tool_output(value)
        if len(content) <= self.threshold:
            return value
        try:
            artifact = self.store.put(content)
        except OSError:
            artifact = None  # Storage failure does not repeat an executed tool.
        if artifact is None:
            return value  # Existing dispatcher truncation is the bounded fallback.
        metadata = dict(value.metadata) if isinstance(value, ToolOutput) else {}
        metadata.update({"artifact_id": artifact.id, "artifact_length": artifact.length})
        return ToolOutput(
            (f"Artifact {artifact.id}; length {artifact.length}. Use elynt_read_artifact."
             if self.threshold >= 128 else f"Artifact {artifact.id}; len={artifact.length}"),
            metadata=metadata,
        )
