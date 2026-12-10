from __future__ import annotations

from collections.abc import Iterable
from hashlib import sha256
from pathlib import Path

from elynt.core.exceptions import SkillNotFoundError
from elynt.skills.base import Skill


class SkillRegistry:
    """Filesystem-backed skill discovery with explicit, on-demand loading."""

    def __init__(self, directories: Iterable[str | Path] = ()) -> None:
        self.directories = tuple(Path(item).expanduser() for item in directories)
        self._paths: dict[str, Path] = {}

    def discover(self) -> list[Skill]:
        found: dict[str, Skill] = {}
        paths: dict[str, Path] = {}
        for directory in self.directories:
            if not directory.exists():
                continue
            for path in sorted(directory.glob("*/SKILL.md")):
                if not path.resolve().is_relative_to(directory.resolve()):
                    raise ValueError("Skill path escapes its configured directory.")
                content = path.read_text(encoding="utf-8")
                name, description, _ = self._parse(content, path)
                if name in found:
                    raise ValueError(f"Duplicate skill name '{name}'.")
                paths[name] = path
                found[name] = Skill(
                    name=name,
                    description=description,
                    instructions="",
                    path=str(path),
                    revision=sha256(content.encode("utf-8")).hexdigest(),
                )
        # Publish a complete snapshot only after successful discovery.
        # Removed skills disappear, and duplicate/parse errors keep the old index.
        self._paths = paths
        return list(found.values())

    def load(self, name: str) -> Skill:
        path = self._paths.get(name)
        if path is None or not path.is_file():
            self.discover()
            path = self._paths.get(name)
        if path is None:
            raise SkillNotFoundError(f"Skill '{name}' was not found.")
        try:
            if not any(path.resolve().is_relative_to(d.resolve()) for d in self.directories):
                raise ValueError("Skill path escapes its configured directory.")
            content = path.read_text(encoding="utf-8")
        except FileNotFoundError:
            # The filesystem may have changed between discovery and opening.
            self.discover()
            raise SkillNotFoundError(f"Skill '{name}' was not found.") from None
        parsed_name, description, instructions = self._parse(content, path)
        if parsed_name != name:
            # Metadata changed after discovery; rebuild the index for future loads.
            self.discover()
            if name not in self._paths:
                raise SkillNotFoundError(f"Skill '{name}' was not found.")
            raise ValueError(f"Skill metadata name changed while loading '{name}'.")
        return Skill(
            name=name,
            description=description,
            instructions=instructions,
            path=str(path),
            revision=sha256(content.encode("utf-8")).hexdigest(),
        )

    def read_resource(self, name: str, relative_path: str) -> str:
        """Read bounded text resources; never run scripts or traverse outside a skill."""
        self.load(name)
        skill_path = self._paths[name]
        root = skill_path.parent.resolve()
        relative = Path(relative_path)
        if (
            relative.is_absolute() or ".." in relative.parts or not relative.parts
            or relative.parts[0] not in {"references", "scripts", "assets"}
        ):
            raise ValueError("Invalid skill resource path.")
        target = (root / relative).resolve()
        if not target.is_relative_to(root) or not target.is_file():
            raise ValueError("Resource escapes the skill or does not exist.")
        with target.open("rb") as stream:
            data = stream.read(64_001)
        if len(data) > 64_000:
            raise ValueError("Skill resource exceeds the byte limit.")
        return data.decode("utf-8")

    @staticmethod
    def _parse(content: str, path: Path) -> tuple[str, str, str]:
        metadata: dict[str, str] = {}
        body = content
        if content.startswith("---\n"):
            parts = content.split("---", 2)
            if len(parts) == 3:
                for line in parts[1].splitlines():
                    if ":" not in line:
                        continue
                    key, value = line.split(":", 1)
                    metadata[key.strip()] = value.strip().strip("\"'")
                body = parts[2].lstrip()

        name = metadata.get("name") or path.parent.name
        description = metadata.get("description") or ""
        if not description:
            first_line = next(
                (line.strip("# ").strip() for line in body.splitlines() if line.strip()),
                name,
            )
            description = first_line[:200]
        return name, description, body.strip()
