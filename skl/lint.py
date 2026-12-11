"""Lint a SKL application: every skill must be a readable file package.

The checks are deliberately opinionated:

- ``skills/<name>/SKILL.md`` and ``skills/<name>/skill.json`` must exist and
  validate.
- Flat ``skills/<name>.md`` files are rejected; the package folder is the unit
  a human can open, review, and version.
- Application Python must not call ``runtime.register(Skill(...))`` or pass a
  prompt string through ``Skill(...)``. ``register`` is for tests and
  host-supplied stubs only.
- Every literal ``runtime.ask("name")`` / ``runtime.agent("name")`` must have a
  matching package.

CLI::

    skl-lint /path/to/project
    skl-lint . --allow-no-skills   # projects that only use host stubs

Exit status is 0 when clean, 1 when problems are found.
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Sequence

from .errors import SklError
from .skill import load_skill_package

SKIP_DIRS = {
    ".git", ".hg", ".svn", ".venv", "venv", "env", "__pycache__",
    "node_modules", "build", "dist", ".tox", ".mypy_cache", ".pytest_cache",
    ".ruff_cache", "site-packages", ".idea",
}

REGISTER_RE = re.compile(r"(?<!atexit)\.register\s*\(")
SKILL_STRING_RE = re.compile(
    r"\bSkill\s*\([^)]*?instructions\s*=\s*[rbuRBU]?[\"']", re.DOTALL
)
ASK_RE = re.compile(r"\.(?:ask|agent)\s*\(\s*[\"']([A-Za-z_]\w*)[\"']")
RUN_SKILL_RE = re.compile(r"\brun_skill\s*\(\s*[\"']([A-Za-z_]\w*)[\"']")
ALLOW = "skl-lint: allow"


@dataclass(frozen=True)
class Problem:
    path: Path
    line: int
    message: str


def _python_files(root: Path) -> Iterable[Path]:
    for path in sorted(root.rglob("*.py")):
        relative = path.relative_to(root)
        if any(part in SKIP_DIRS or part.startswith(".") for part in relative.parts[:-1]):
            continue
        if path.name.startswith("test_") or path.name == "conftest.py":
            continue
        yield path


def _skill_packages(root: Path, problems: List[Problem]) -> set[str]:
    skills_dir = root / "skills"
    names: set[str] = set()
    if not skills_dir.is_dir():
        problems.append(Problem(
            root, 0,
            "no skills/ directory; create skills/<name>/SKILL.md and skill.json",
        ))
        return names

    for entry in sorted(skills_dir.iterdir()):
        if entry.name.startswith("."):
            continue
        if entry.is_file() and entry.suffix == ".md":
            problems.append(Problem(
                entry, 0,
                "flat skill files are not allowed; move it to "
                f"skills/{entry.stem}/SKILL.md with a skill.json",
            ))
            continue
        if not entry.is_dir():
            continue

        names.add(entry.name)
        instructions = entry / "SKILL.md"
        manifest = entry / "skill.json"
        if not instructions.is_file():
            problems.append(Problem(
                entry, 0, "missing SKILL.md",
            ))
            continue
        if not manifest.is_file():
            problems.append(Problem(
                entry, 0, "missing skill.json",
            ))
            continue
        try:
            load_skill_package(entry.name, entry)
        except SklError as error:
            problems.append(Problem(entry, 0, f"invalid skill package: {error}"))
            continue
        try:
            payload = json.loads(manifest.read_text(encoding="utf-8"))
            if not str(payload.get("description", "")).strip():
                problems.append(Problem(
                    manifest, 0,
                    "skill.json needs a non-empty description",
                ))
        except (OSError, json.JSONDecodeError, AttributeError) as error:
            problems.append(Problem(manifest, 0, f"invalid skill.json: {error}"))

    return names


def _line_for(text: str, offset: int) -> int:
    return text.count("\n", 0, offset) + 1


def lint(root: str | Path = ".", *, allow_no_skills: bool = False) -> List[Problem]:
    """Return the problems found under ``root`` (empty means clean)."""

    root = Path(root).resolve()
    problems: List[Problem] = []
    skills_dir = root / "skills"

    if not skills_dir.is_dir():
        if not allow_no_skills:
            problems.append(Problem(
                root, 0,
                "no skills/ directory; skills must live in "
                "skills/<name>/SKILL.md with a skill.json",
            ))
        names: set[str] = set()
    else:
        names = _skill_packages(root, problems)

    for path in _python_files(root):
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as error:
            problems.append(Problem(path, 0, f"could not read: {error}"))
            continue

        for match in REGISTER_RE.finditer(text):
            line = _line_for(text, match.start())
            line_text = text.splitlines()[line - 1]
            if ALLOW in line_text:
                continue
            problems.append(Problem(
                path, line,
                "runtime.register() is forbidden in application code; put the "
                "instructions in skills/<name>/SKILL.md",
            ))

        for match in SKILL_STRING_RE.finditer(text):
            line = _line_for(text, match.start())
            snippet = text[match.start(): match.end() + 200]
            if ALLOW in snippet:
                continue
            problems.append(Problem(
                path, line,
                "Skill(instructions=\"...\") embeds a prompt in Python; move it "
                "to skills/<name>/SKILL.md",
            ))

        for pattern in (ASK_RE, RUN_SKILL_RE):
            for match in pattern.finditer(text):
                name = match.group(1)
                if name not in names:
                    problems.append(Problem(
                        path, _line_for(text, match.start()),
                        f"skill {name!r} is used but skills/{name}/SKILL.md "
                        "does not exist",
                    ))

    return problems


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="skl-lint",
        description="Check that every SKL skill is a file package and no prompt "
                    "strings are registered from Python.",
    )
    parser.add_argument("root", nargs="?", default=".",
                        help="project root to lint (default: .)")
    parser.add_argument("--allow-no-skills", action="store_true",
                        help="do not require a skills/ directory")
    args = parser.parse_args(argv)

    root = Path(args.root).resolve()
    problems = lint(root, allow_no_skills=args.allow_no_skills)
    if not problems:
        count = len(list((root / "skills").glob("*/SKILL.md"))) if (root / "skills").is_dir() else 0
        print(f"skl-lint: {root} OK ({count} skill package(s))")
        return 0

    for problem in problems:
        try:
            location = problem.path.relative_to(root)
        except ValueError:
            location = problem.path
        suffix = f":{problem.line}" if problem.line else ""
        print(f"{location}{suffix}: {problem.message}")
    print(f"skl-lint: {len(problems)} problem(s)")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
