"""Structured outputs: dataclass or JSON Schema contracts, validation, repair.

This module is deliberately dependency-free. It supports the useful subset of
JSON Schema that applications actually use for agent contracts, and can derive a
schema (and a constructor) from a dataclass.
"""

from __future__ import annotations

import dataclasses
import enum
import json
import re
import types
import typing
from collections.abc import Mapping as MappingABC
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Union, get_args, get_origin, get_type_hints

from .errors import ConfigError, ContractError

_NONE = type(None)
_UNIONS = {Union}
if hasattr(types, "UnionType"):  # Python 3.10+
    _UNIONS.add(types.UnionType)

_PRIMITIVES = {
    str: "string",
    int: "integer",
    float: "number",
    bool: "boolean",
    _NONE: "null",
}

_TYPE_CHECKS = {
    "object": lambda value: isinstance(value, dict),
    "array": lambda value: isinstance(value, list),
    "string": lambda value: isinstance(value, str),
    "integer": lambda value: isinstance(value, int)
    and not isinstance(value, bool),
    "number": lambda value: isinstance(value, (int, float))
    and not isinstance(value, bool),
    "boolean": lambda value: isinstance(value, bool),
    "null": lambda value: value is None,
}


@dataclass(frozen=True)
class OutputSpec:
    """A validated contract plus the function that builds the Python object."""

    schema: Mapping[str, Any]
    construct: Callable[[Any], Any]
    notes: str = ""

    def instruction(self) -> str:
        schema = json.dumps(dict(self.schema), ensure_ascii=False, indent=2)
        parts = []
        if self.notes:
            parts.append(self.notes)
        parts.append(
            "Reply with a single JSON value that conforms to this JSON Schema.\n"
            "Return only the JSON value: no Markdown fences, no explanation.\n\n"
            f"{schema}"
        )
        return "\n\n".join(parts)

    def parse(self, text: str) -> Any:
        return self.parse_value(parse_json_text(text))

    def parse_value(self, value: Any) -> Any:
        validate_json(value, self.schema)
        try:
            return self.construct(value)
        except ContractError:
            raise
        except Exception as error:
            raise ContractError(
                f"could not build the output object: {error}"
            ) from error


def coerce_output(output: object | None) -> OutputSpec | None:
    """Turn a JSON Schema mapping or dataclass type into an OutputSpec."""

    if output is None:
        return None
    if isinstance(output, MappingABC):
        schema = dict(output)
        validate_schema(schema)
        return OutputSpec(schema=schema, construct=lambda value: value)
    if isinstance(output, type) and dataclasses.is_dataclass(output):
        return OutputSpec(
            schema=_schema_for(output),
            construct=lambda value: _construct(output, value),
        )
    raise ConfigError(
        "output must be a JSON Schema mapping or a dataclass type; "
        f"got {output!r}"
    )


def parse_json_text(text: str) -> Any:
    """Extract a JSON value from model output, tolerating fences and prose."""

    stripped = text.strip()
    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        pass

    fenced = re.search(
        r"```(?:json)?\s*(.*?)```", text, re.DOTALL | re.IGNORECASE
    )
    if fenced:
        try:
            return json.loads(fenced.group(1).strip())
        except json.JSONDecodeError:
            pass

    decoder = json.JSONDecoder()
    for match in re.finditer(r"[\[{]", text):
        try:
            value, _ = decoder.raw_decode(text, match.start())
            return value
        except json.JSONDecodeError:
            continue
    raise ContractError("response did not contain valid JSON")


def validate_schema(schema: Any, path: str = "$") -> None:
    """Fail early (before spending a request) on unsupported schemas."""

    if not isinstance(schema, MappingABC):
        raise ConfigError(f"schema at {path} must be an object")
    if "$ref" in schema:
        raise ConfigError("$ref is not supported; inline the schema instead")

    expected = schema.get("type")
    if expected is not None:
        names = [expected] if isinstance(expected, str) else expected
        if not isinstance(names, (list, tuple)):
            raise ConfigError(f"type at {path} must be a string or a list")
        for name in names:
            if name not in _TYPE_CHECKS:
                raise ConfigError(f"unknown type {name!r} at {path}")

    properties = schema.get("properties")
    if properties is not None:
        if not isinstance(properties, MappingABC):
            raise ConfigError(f"properties at {path} must be an object")
        for name, subschema in properties.items():
            validate_schema(subschema, f"{path}.{name}")

    items = schema.get("items")
    if isinstance(items, MappingABC):
        validate_schema(items, f"{path}[]")

    additional = schema.get("additionalProperties")
    if isinstance(additional, MappingABC):
        validate_schema(additional, f"{path}.*")

    for key in ("anyOf", "oneOf", "allOf"):
        options = schema.get(key)
        if options is not None:
            if not isinstance(options, list):
                raise ConfigError(f"{key} at {path} must be a list")
            for index, subschema in enumerate(options):
                validate_schema(subschema, f"{path}.{key}[{index}]")


def validate_json(value: Any, schema: Any, path: str = "$") -> None:
    """Validate ``value`` against the supported JSON Schema subset."""

    if not isinstance(schema, MappingABC):
        raise ConfigError(f"schema at {path} must be an object")
    if "$ref" in schema:
        raise ConfigError("$ref is not supported; inline the schema instead")

    expected = schema.get("type")
    if expected is not None:
        names = [expected] if isinstance(expected, str) else list(expected)
        for name in names:
            if name not in _TYPE_CHECKS:
                raise ConfigError(f"unknown type {name!r} at {path}")
        if not any(_TYPE_CHECKS[name](value) for name in names):
            raise ContractError(
                f"{path}: expected {' or '.join(names)}, got {_describe(value)}"
            )

    if "const" in schema and value != schema["const"]:
        raise ContractError(f"{path}: expected {schema['const']!r}")
    if "enum" in schema and value not in schema["enum"]:
        raise ContractError(f"{path}: expected one of {schema['enum']!r}")

    if isinstance(value, dict):
        for name in schema.get("required", []):
            if name not in value:
                raise ContractError(f"{path}: missing required property {name!r}")
        properties = schema.get("properties", {})
        if not isinstance(properties, MappingABC):
            raise ConfigError(f"properties at {path} must be an object")
        for name, subschema in properties.items():
            if name in value:
                validate_json(value[name], subschema, f"{path}.{name}")
        additional = schema.get("additionalProperties", True)
        if additional is False:
            extras = [key for key in value if key not in properties]
            if extras:
                raise ContractError(f"{path}: unexpected properties {extras!r}")
        elif isinstance(additional, MappingABC):
            for name, entry in value.items():
                if name not in properties:
                    validate_json(entry, additional, f"{path}.{name}")

    if isinstance(value, list):
        items = schema.get("items")
        if isinstance(items, MappingABC):
            for index, entry in enumerate(value):
                validate_json(entry, items, f"{path}[{index}]")
        if "minItems" in schema and len(value) < schema["minItems"]:
            raise ContractError(f"{path}: expected at least {schema['minItems']} items")
        if "maxItems" in schema and len(value) > schema["maxItems"]:
            raise ContractError(f"{path}: expected at most {schema['maxItems']} items")

    if isinstance(value, str):
        if "minLength" in schema and len(value) < schema["minLength"]:
            raise ContractError(
                f"{path}: expected at least {schema['minLength']} characters"
            )
        if "maxLength" in schema and len(value) > schema["maxLength"]:
            raise ContractError(
                f"{path}: expected at most {schema['maxLength']} characters"
            )
        if "pattern" in schema:
            try:
                matches = re.search(schema["pattern"], value)
            except re.error as error:
                raise ConfigError(f"invalid pattern at {path}: {error}") from error
            if not matches:
                raise ContractError(
                    f"{path}: did not match pattern {schema['pattern']!r}"
                )

    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            raise ContractError(f"{path}: expected >= {schema['minimum']}")
        if "maximum" in schema and value > schema["maximum"]:
            raise ContractError(f"{path}: expected <= {schema['maximum']}")

    if "allOf" in schema:
        for subschema in schema["allOf"]:
            validate_json(value, subschema, path)

    if "anyOf" in schema:
        failures = []
        for subschema in schema["anyOf"]:
            try:
                validate_json(value, subschema, path)
                break
            except ContractError as error:
                failures.append(str(error))
        else:
            raise ContractError(
                f"{path}: did not match any allowed schema ({failures[0]})"
            )

    if "oneOf" in schema:
        matches = 0
        for subschema in schema["oneOf"]:
            try:
                validate_json(value, subschema, path)
                matches += 1
            except ContractError:
                pass
        if matches != 1:
            raise ContractError(
                f"{path}: matched {matches} schemas, expected exactly one"
            )


def to_jsonable(value: Any) -> Any:
    """Convert a result object into JSON-compatible data."""

    if isinstance(value, enum.Enum):
        return to_jsonable(value.value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {
            field.name: to_jsonable(getattr(value, field.name))
            for field in dataclasses.fields(value)
        }
    if isinstance(value, MappingABC):
        return {str(key): to_jsonable(entry) for key, entry in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [to_jsonable(entry) for entry in value]
    raise ConfigError(f"cannot serialize {type(value).__name__} to JSON")


def serialize_input(value: Any) -> str:
    """Turn a string, dataclass instance, or mapping into user-message text."""

    if isinstance(value, str):
        return value
    return json.dumps(to_jsonable(value), ensure_ascii=False)


def _schema_for(
    tp: Any, seen: frozenset = frozenset()
) -> dict[str, Any]:
    if tp is Any:
        return {}
    if tp in _PRIMITIVES:
        return {"type": _PRIMITIVES[tp]}

    origin = get_origin(tp)
    args = get_args(tp)

    if origin is typing.Literal:
        if not args:
            raise ConfigError("Literal must contain at least one value")
        return {"enum": list(args)}

    if origin in _UNIONS:
        non_null = [arg for arg in args if arg is not _NONE]
        if len(non_null) != 1:
            raise ConfigError(
                f"only Optional[...] unions are supported, got {tp!r}"
            )
        return {
            "anyOf": [_schema_for(non_null[0], seen), {"type": "null"}]
        }

    if origin is list:
        item = args[0] if args else Any
        return {"type": "array", "items": _schema_for(item, seen)}

    if origin is tuple:
        if args and args[-1] is Ellipsis:
            item = args[0]
        elif len(args) <= 1:
            item = args[0] if args else Any
        else:
            raise ConfigError(
                "fixed-length tuples are not supported; use tuple[T, ...]"
            )
        return {"type": "array", "items": _schema_for(item, seen)}

    if origin is dict:
        key, value_type = args if len(args) == 2 else (str, Any)
        if key is not str:
            raise ConfigError("only dict[str, ...] output fields are supported")
        return {
            "type": "object",
            "additionalProperties": _schema_for(value_type, seen),
        }

    if isinstance(tp, type) and dataclasses.is_dataclass(tp):
        if tp in seen:
            raise ConfigError(
                f"recursive dataclass is not supported: {tp.__name__}"
            )
        hints = _hints(tp)
        properties: dict[str, Any] = {}
        required: list[str] = []
        for field in dataclasses.fields(tp):
            field_type = hints.get(field.name, field.type)
            properties[field.name] = _schema_for(field_type, seen | {tp})
            if (
                field.default is dataclasses.MISSING
                and field.default_factory is dataclasses.MISSING
            ):
                required.append(field.name)
        schema: dict[str, Any] = {"type": "object", "properties": properties}
        if required:
            schema["required"] = required
        return schema

    raise ConfigError(f"unsupported output type: {tp!r}")


def _construct(tp: Any, value: Any) -> Any:
    if tp is Any:
        return value

    origin = get_origin(tp)
    args = get_args(tp)

    if origin in _UNIONS:
        if value is None:
            return None
        non_null = [arg for arg in args if arg is not _NONE]
        return _construct(non_null[0], value) if len(non_null) == 1 else value

    if isinstance(tp, type) and dataclasses.is_dataclass(tp):
        hints = _hints(tp)
        kwargs = {}
        for field in dataclasses.fields(tp):
            if isinstance(value, MappingABC) and field.name in value:
                kwargs[field.name] = _construct(
                    hints.get(field.name, field.type), value[field.name]
                )
        return tp(**kwargs)

    if origin is list:
        item = args[0] if args else Any
        return [_construct(item, entry) for entry in value]

    if origin is tuple:
        if args and args[-1] is Ellipsis:
            item = args[0]
        elif len(args) <= 1:
            item = args[0] if args else Any
        else:
            item = Any
        return tuple(_construct(item, entry) for entry in value)

    if origin is dict:
        value_type = args[1] if len(args) == 2 else Any
        return {
            key: _construct(value_type, entry) for key, entry in value.items()
        }

    if tp is _NONE:
        return None
    return value


def _hints(cls: type) -> dict[str, Any]:
    try:
        return get_type_hints(cls)
    except Exception as error:
        raise ConfigError(
            f"cannot resolve annotations for {cls.__name__}: {error}"
        ) from error


def _describe(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, list):
        return "array"
    if isinstance(value, dict):
        return "object"
    return type(value).__name__
