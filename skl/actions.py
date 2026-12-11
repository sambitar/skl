"""Tools and action proposals.

An agent never executes a tool. It proposes actions; the host decides whether to
call :meth:`Tool.call`. That keeps side effects under the host's policy.
"""

from __future__ import annotations

import copy
import dataclasses
import json
import re
from collections.abc import Mapping as MappingABC
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

from .errors import ConfigError, ContractError
from .output import OutputSpec, coerce_output


@dataclass(frozen=True)
class Tool:
    """A capability an agent may propose, with a typed argument contract."""

    name: str
    description: str
    input: object = None
    handler: Optional[Callable[..., Any]] = None

    def __post_init__(self):
        if not re.fullmatch(r"\w+", self.name or ""):
            raise ConfigError(f"bad tool name: {self.name!r}")

    @property
    def spec(self) -> OutputSpec | None:
        return coerce_output(self.input) if self.input is not None else None

    def schema(self) -> dict[str, Any]:
        spec = self.spec
        if spec is None:
            return {"type": "object", "properties": {}}
        return dict(spec.schema)

    def parse(self, arguments: Any) -> Any:
        """Validate arguments and build the typed value."""

        if not isinstance(arguments, MappingABC):
            raise ContractError("tool arguments must be an object")
        spec = self.spec
        if spec is None:
            return {}
        return spec.parse_value(dict(arguments))

    def call(self, arguments: Any) -> Any:
        """Apply the tool. Hosts call this explicitly, after their own policy."""

        if self.handler is None:
            raise ConfigError(f"tool {self.name} has no handler")
        parsed = self.parse(arguments)
        if parsed is None:
            return self.handler()
        if dataclasses.is_dataclass(parsed) and not isinstance(parsed, type):
            return self.handler(
                **{
                    field.name: getattr(parsed, field.name)
                    for field in dataclasses.fields(parsed)
                }
            )
        if isinstance(parsed, MappingABC):
            return self.handler(**parsed)
        return self.handler(parsed)


@dataclass
class ProposedAction:
    tool: str
    arguments: Dict[str, Any]
    reason: str = ""


@dataclass
class ActionPlan:
    summary: str
    actions: List[ProposedAction]


def plan_spec(tools) -> OutputSpec:
    """Build the output contract that asks an agent for an ActionPlan."""

    tools = list(tools)
    if not tools:
        raise ConfigError("at least one tool is required")
    for tool in tools:
        if not isinstance(tool, Tool):
            raise ConfigError("actions must contain Tool instances")
    registry = {tool.name: tool for tool in tools}
    if len(registry) != len(tools):
        raise ConfigError("tool names must be unique")

    base = coerce_output(ActionPlan)
    schema = copy.deepcopy(dict(base.schema))
    schema["properties"]["actions"]["items"]["properties"]["tool"] = {
        "enum": sorted(registry)
    }

    docs = [
        "You may propose actions from this list. "
        "The host decides whether to run them."
    ]
    for tool in tools:
        docs.append(
            f"- {tool.name}: {tool.description} "
            f"(arguments: {json.dumps(tool.schema(), ensure_ascii=False)})"
        )

    def construct(value: Any) -> ActionPlan:
        plan = base.construct(value)
        for index, action in enumerate(plan.actions):
            tool = registry.get(action.tool)
            if tool is None:
                raise ContractError(
                    f"$.actions[{index}].tool: unknown tool {action.tool!r}"
                )
            try:
                tool.parse(action.arguments)
            except (ContractError, ConfigError) as error:
                raise ContractError(
                    f"$.actions[{index}].arguments: {error}"
                ) from error
        return plan

    return OutputSpec(
        schema=schema,
        construct=construct,
        notes="\n".join(docs),
    )
