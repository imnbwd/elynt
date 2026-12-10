from __future__ import annotations

import argparse
from pathlib import Path

from elynt import __version__
from elynt.core.exceptions import SkillNotFoundError
from elynt.skills.registry import SkillRegistry


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="elynt",
        description="Elynt Agent Runtime utilities.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    subparsers = parser.add_subparsers(dest="command")
    skills_parser = subparsers.add_parser("skills", help="Inspect filesystem skills.")
    skills_subparsers = skills_parser.add_subparsers(dest="skills_command")
    list_parser = skills_subparsers.add_parser("list", help="List discovered skills.")
    list_parser.add_argument("--dir", type=Path, default=Path("skills"))
    show_parser = skills_subparsers.add_parser("show", help="Show a skill's instructions.")
    show_parser.add_argument("name")
    show_parser.add_argument("--dir", type=Path, default=Path("skills"))
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "skills" and args.skills_command == "list":
        registry = SkillRegistry([args.dir])
        skills = registry.discover()
        if not skills:
            print("No skills found.")
            return
        for skill in skills:
            print(f"{skill.name}: {skill.description}")
        return
    if args.command == "skills" and args.skills_command == "show":
        registry = SkillRegistry([args.dir])
        try:
            skill = registry.load(args.name)
        except (SkillNotFoundError, ValueError) as exc:
            raise SystemExit(f"error: {exc}") from None
        print(f"# {skill.name}\n\n{skill.description}\n\n{skill.instructions}")
        return
    build_parser().print_help()


if __name__ == "__main__":
    main()
