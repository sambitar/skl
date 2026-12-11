"""Install the packaged SKL agent skill into a project.

The wheel ships ``skl/agent_skill.md``. ``skl-agent install`` writes it where
IDE agents look:

    .claude/skills/skl/SKILL.md   (Claude Code)
    AGENTS.md                     (generic coding agents)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

try:
    from importlib.resources import files as _resource_files
except ImportError:  # pragma: no cover - Python < 3.9
    _resource_files = None

from .errors import ConfigError

TARGETS = ("claude", "agents", "all")


def skill_text() -> str:
    """Return the packaged agent skill Markdown."""

    if _resource_files is not None:
        try:
            return _resource_files("skl").joinpath("agent_skill.md").read_text(
                encoding="utf-8"
            )
        except (FileNotFoundError, ModuleNotFoundError):
            pass
    return (Path(__file__).with_name("agent_skill.md")).read_text(
        encoding="utf-8"
    )


def skill_path() -> Path:
    """Return the most useful local path to the packaged skill."""

    if _resource_files is not None:
        try:
            return Path(str(_resource_files("skl").joinpath("agent_skill.md")))
        except (FileNotFoundError, ModuleNotFoundError):
            pass
    return Path(__file__).with_name("agent_skill.md")


def strip_frontmatter(text: str) -> str:
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return text
    for index in range(1, len(lines)):
        if lines[index].strip() == "---":
            return "\n".join(lines[index + 1 :]).lstrip("\n")
    return text


def install(
    root: str | Path = ".",
    *,
    target: str = "claude",
    force: bool = False,
) -> list[Path]:
    """Write the skill into ``root``. Returns the paths written."""

    if target not in TARGETS:
        raise ConfigError(f"target must be one of {', '.join(TARGETS)}")
    root = Path(root)
    text = skill_text()
    body = strip_frontmatter(text)

    files: list[tuple[Path, str]] = []
    if target in ("claude", "all"):
        files.append(
            (root / ".claude" / "skills" / "skl" / "SKILL.md", text)
        )
    if target in ("agents", "all"):
        files.append((root / "AGENTS.md", body))

    for path, _ in files:
        if path.exists() and not force:
            raise ConfigError(
                f"{path} already exists; pass --force to overwrite"
            )

    written = []
    for path, content in files:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        written.append(path)
    return written


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="skl-agent",
        description="Install the packaged SKL agent skill into a project.",
    )
    parser.add_argument(
        "action",
        nargs="?",
        choices=("install", "print", "path"),
        default="install",
    )
    parser.add_argument("--root", default=".", help="project root")
    parser.add_argument(
        "--target",
        choices=TARGETS,
        default="claude",
        help="where to install (default: claude)",
    )
    parser.add_argument("--force", action="store_true")
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.action == "print":
            print(skill_text())
            return 0
        if args.action == "path":
            print(skill_path())
            return 0
        written = install(
            args.root, target=args.target, force=args.force
        )
    except (ConfigError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    for path in written:
        print(f"Wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
