"""Skills: Markdown instructions plus optional contracts and tools.

A flat ``skills/NAME.md`` remains supported. A skill package is a directory:

    skills/NAME/
      SKILL.md     instructions
      skill.json   manifest: contracts, tools, examples, evals

The manifest is a sidecar rather than YAML frontmatter so nested JSON Schemas
stay dependency-free and machine-checkable.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Mapping

from .actions import Tool
from .errors import ConfigError
from .output import validate_schema


@dataclass(frozen=True)
class Skill:
    """A loaded skill: instructions plus whatever the package declared."""

    name: str
    instructions: str
    path: Path | None = None
    version: str | None = None
    model: str | None = None
    description: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)
    input: Mapping[str, Any] | None = None
    output: Mapping[str, Any] | None = None
    tools: tuple = ()
    examples: tuple = ()
    evals: tuple = ()
    mode: str = "text"
    manifest: Mapping[str, Any] | None = None


def parse_skill(name: str, text: str, path: Path | None = None) -> Skill:
    """Parse a flat skill file. Frontmatter is optional and deliberately flat."""

    metadata, instructions = _split_frontmatter(text, path)
    return Skill(
        name=name,
        instructions=instructions,
        path=path,
        version=_text(metadata.get("version")),
        model=_text(metadata.get("model")),
        description=_text(metadata.get("description")),
        metadata=metadata,
    )


def load_skill_package(name: str, directory: Path) -> Skill:
    """Load ``directory/skill.json`` plus ``directory/SKILL.md``."""

    directory = Path(directory)
    manifest_path = directory / "skill.json"
    instructions_path = directory / "SKILL.md"

    try:
        raw = manifest_path.read_text(encoding="utf-8")
    except OSError as error:
        raise ConfigError(
            f"could not read skill manifest {manifest_path}: {error}"
        ) from error
    try:
        manifest = json.loads(raw)
    except json.JSONDecodeError as error:
        raise ConfigError(
            f"invalid JSON in {manifest_path}: {error}"
        ) from error
    if not isinstance(manifest, dict):
        raise ConfigError(f"{manifest_path} must contain a JSON object")

    api_version = manifest.get("apiVersion")
    if api_version not in (None, "skl/v1"):
        raise ConfigError(
            f"{manifest_path}: unsupported apiVersion {api_version!r}"
        )

    manifest_name = manifest.get("name", name)
    if manifest_name != name:
        raise ConfigError(
            f"{manifest_path}: name {manifest_name!r} does not match {name!r}"
        )

    try:
        text = instructions_path.read_text(encoding="utf-8")
    except OSError as error:
        raise ConfigError(
            f"could not read skill instructions {instructions_path}: {error}"
        ) from error
    parsed = parse_skill(name, text, path=instructions_path)

    input_schema = _schema(
        manifest.get("input"), "input", manifest_path
    )
    output_schema = _schema(
        manifest.get("output"), "output", manifest_path
    )
    tools = _tools(manifest.get("tools"), manifest_path)
    mode = manifest.get("mode") or _infer_mode(output_schema, tools)
    if mode not in ("text", "json", "actions"):
        raise ConfigError(
            f"{manifest_path}: mode must be text, json, or actions"
        )
    if mode == "json" and output_schema is None:
        raise ConfigError(
            f"{manifest_path}: json mode requires an output schema"
        )
    if mode == "actions" and not tools:
        raise ConfigError(
            f"{manifest_path}: actions mode requires at least one tool"
        )
    if mode == "text" and (output_schema is not None or tools):
        raise ConfigError(
            f"{manifest_path}: text mode cannot declare output or tools"
        )

    examples = _items(manifest.get("examples"), "examples", manifest_path)
    evals = _items(manifest.get("evals"), "evals", manifest_path)

    return replace(
        parsed,
        version=_text(manifest.get("version")) or parsed.version,
        model=_text(manifest.get("model")) or parsed.model,
        description=(
            _text(manifest.get("description")) or parsed.description
        ),
        input=input_schema,
        output=output_schema,
        tools=tuple(tools),
        examples=tuple(examples),
        evals=tuple(evals),
        mode=mode,
        manifest=manifest,
    )


def _infer_mode(output, tools) -> str:
    if tools:
        return "actions"
    if output is not None:
        return "json"
    return "text"


def _schema(value, label: str, manifest_path: Path):
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise ConfigError(
            f"{manifest_path}: {label} must be a JSON Schema object"
        )
    schema = dict(value)
    validate_schema(schema)
    return schema


def _tools(value, manifest_path: Path):
    if value is None:
        return []
    if not isinstance(value, list):
        raise ConfigError(f"{manifest_path}: tools must be a list")
    tools = []
    names = set()
    for index, item in enumerate(value):
        if not isinstance(item, Mapping):
            raise ConfigError(
                f"{manifest_path}: tools[{index}] must be an object"
            )
        name = item.get("name")
        if not isinstance(name, str) or not name:
            raise ConfigError(
                f"{manifest_path}: tools[{index}].name is required"
            )
        if name in names:
            raise ConfigError(
                f"{manifest_path}: duplicate tool name {name!r}"
            )
        schema = _schema(
            item.get("input"), f"tools[{index}].input", manifest_path
        )
        try:
            tool = Tool(
                name=name,
                description=str(item.get("description", "")),
                input=schema,
            )
        except ConfigError as error:
            raise ConfigError(f"{manifest_path}: {error}") from error
        tools.append(tool)
        names.add(name)
    return tools


def _items(value, label: str, manifest_path: Path):
    if value is None:
        return []
    if not isinstance(value, list):
        raise ConfigError(f"{manifest_path}: {label} must be a list")
    items = []
    for index, item in enumerate(value):
        if not isinstance(item, Mapping):
            raise ConfigError(
                f"{manifest_path}: {label}[{index}] must be an object"
            )
        items.append(dict(item))
    return items


def _split_frontmatter(
    text: str, path: Path | None
) -> tuple[dict[str, str], str]:
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return {}, text

    closing = None
    for index in range(1, len(lines)):
        if lines[index].strip() == "---":
            closing = index
            break
    if closing is None:
        where = f" in {path}" if path else ""
        raise ConfigError(f"unterminated frontmatter{where}")

    metadata: dict[str, str] = {}
    for raw in lines[1:closing]:
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        key, separator, value = stripped.partition(":")
        if not separator:
            continue
        metadata[key.strip()] = _scalar(value.strip())

    instructions = "\n".join(lines[closing + 1 :]).lstrip("\n")
    return metadata, instructions


def _scalar(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
        return value[1:-1]
    return value


def _text(value: str | None) -> str | None:
    if value is None:
        return None
    stripped = str(value).strip()
    return stripped or None
