"""Convert MCP JSON Schema tool inputs into Pydantic parameter models.

The registry requires a concrete Pydantic model class for every tool. MCP
servers advertise ``inputSchema`` as JSON Schema, so this module maps the common
subset used by real servers and falls back to a permissive model for complex
schemas. The server remains the final validator; the generated model exists to
reject obviously malformed arguments early and to export a faithful declaration
to the LLM.
"""

from __future__ import annotations

import copy
import hashlib
import keyword
import re
from functools import reduce
from operator import or_
from typing import Any, ClassVar, Literal, cast

from pydantic import BaseModel, ConfigDict, Field, create_model

MAX_SCHEMA_DEPTH = 6
_IDENTIFIER_PATTERN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


class _SchemaModel(BaseModel):
    """Base for generated models whose exported schema is the original one."""

    model_config = ConfigDict(extra="allow")

    _mcp_schema: ClassVar[dict[str, Any]] = {}

    @classmethod
    def model_json_schema(
        cls,
        *args: Any,
        **kwargs: Any,
    ) -> dict[str, Any]:
        return copy.deepcopy(cls._mcp_schema)


def _schema_name(tool_name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_]", "_", tool_name) or "tool"
    digest = hashlib.sha1(tool_name.encode("utf-8")).hexdigest()[:8]
    return f"McpParams_{cleaned[:40]}_{digest}"


def _annotation_for(schema: Any, depth: int = 0) -> Any:
    """Return a Python annotation for a JSON Schema fragment."""
    if depth >= MAX_SCHEMA_DEPTH or not isinstance(schema, dict):
        return Any

    if "$ref" in schema:
        return Any

    enum_values = schema.get("enum")
    if isinstance(enum_values, list) and enum_values:
        literals = tuple(
            value
            for value in enum_values
            if isinstance(value, (str, int, float, bool, type(None)))
        )
        if len(literals) == len(enum_values):
            return Literal[literals]
        return Any

    for union_key in ("anyOf", "oneOf"):
        branches = schema.get(union_key)
        if isinstance(branches, list) and branches:
            annotations = tuple(
                _annotation_for(branch, depth + 1) for branch in branches
            )
            if len(annotations) == 1:
                return annotations[0]
            return reduce(or_, annotations)

    type_value = schema.get("type")
    if isinstance(type_value, list):
        annotations = tuple(
            _annotation_for({"type": item}, depth + 1) for item in type_value
        )
        if len(annotations) == 1:
            return annotations[0]
        return reduce(or_, annotations)

    if type_value == "string":
        return str
    if type_value == "integer":
        return int
    if type_value == "number":
        return float
    if type_value == "boolean":
        return bool
    if type_value == "null":
        return type(None)
    if type_value == "array":
        # Item-level Pydantic validation is intentionally shallow: MCP servers
        # validate their own schemas, and dynamic generic annotations are not
        # reliably understood by static type checkers.
        return list[Any]
    if type_value == "object" or "properties" in schema:
        return dict[str, Any]
    return Any


def _field_for(schema: Any, *, required: bool) -> Any:
    if not isinstance(schema, dict):
        return Any, Field(default=... if required else None)

    annotation = _annotation_for(schema)
    if not required:
        if annotation is not Any:
            annotation = annotation | None
        default: Any = schema.get("default", None)
    else:
        default = ...

    metadata: dict[str, Any] = {}
    description = schema.get("description")
    if isinstance(description, str) and description.strip():
        metadata["description"] = description.strip()[:2_000]

    for source, target in (
        ("minimum", "ge"),
        ("maximum", "le"),
        ("exclusiveMinimum", "gt"),
        ("exclusiveMaximum", "lt"),
        ("minLength", "min_length"),
        ("maxLength", "max_length"),
        ("pattern", "pattern"),
        ("minItems", "min_length"),
        ("maxItems", "max_length"),
    ):
        value = schema.get(source)
        if isinstance(value, (int, float, str)) and target not in metadata:
            metadata[target] = value

    return annotation, Field(default, **metadata)


def _permissive_model(tool_name: str, schema: dict[str, Any]) -> type[BaseModel]:
    base = type(
        f"{_schema_name(tool_name)}Base",
        (_SchemaModel,),
        {"_mcp_schema": copy.deepcopy(schema)},
    )
    return cast(type[BaseModel], base)


def build_parameters_model(
    tool_name: str,
    schema: dict[str, Any] | None,
) -> type[BaseModel]:
    """Build a validated parameter model for one MCP tool.

    Common object/array/scalar schemas produce a real Pydantic model. Names
    that are not valid Python identifiers and unsupported constructs fall back
    to a permissive model that still exports the original JSON Schema.
    """
    if not isinstance(schema, dict):
        schema = {"type": "object", "properties": {}}

    properties = schema.get("properties")
    if not isinstance(properties, dict):
        return _permissive_model(tool_name, schema)

    required_value = schema.get("required", [])
    required = set(required_value) if isinstance(required_value, list) else set()

    fields: dict[str, Any] = {}
    for name, prop in properties.items():
        if (
            not isinstance(name, str)
            or not _IDENTIFIER_PATTERN.fullmatch(name)
            or keyword.iskeyword(name)
            or name.startswith("model_")
            or name.startswith("_")
        ):
            return _permissive_model(tool_name, schema)
        fields[name] = _field_for(prop, required=name in required)

    try:
        base = type(
            f"{_schema_name(tool_name)}Base",
            (_SchemaModel,),
            {"_mcp_schema": copy.deepcopy(schema)},
        )
        model: type[BaseModel] = create_model(
            _schema_name(tool_name),
            __base__=base,
            **fields,
        )
    except Exception:
        return _permissive_model(tool_name, schema)

    return model


__all__ = ["build_parameters_model"]
