"""Tests for MCP schema conversion and the local tool adapter."""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError

from gemini_cli.mcp.adapter import (
    McpToolAdapter,
    fit_tool_name,
    sanitize_text,
    sanitize_tool_name,
)
from gemini_cli.mcp.schema import build_parameters_model
from gemini_cli.mcp.server_config import (
    McpServerConfig,
    McpToolDefinition,
    TransportType,
)
from gemini_cli.tools.base import RiskLevel, ToolResult


def server_config(**overrides: Any) -> McpServerConfig:
    values: dict[str, Any] = {
        "name": "test",
        "transport": TransportType.STDIO,
        "command": "server",
    }
    values.update(overrides)
    return McpServerConfig(**values)


def definition(**overrides: Any) -> McpToolDefinition:
    values: dict[str, Any] = {
        "name": "echo",
        "description": "Echo text.",
        "input_schema": {
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "Text to echo."},
            },
            "required": ["text"],
        },
    }
    values.update(overrides)
    return McpToolDefinition(**values)


def test_generated_model_validates_required_arguments() -> None:
    model = build_parameters_model("echo", definition().input_schema)

    instance = model.model_validate({"text": "hello"})
    assert instance.model_dump() == {"text": "hello"}

    with pytest.raises(ValidationError):
        model.model_validate({})
    with pytest.raises(ValidationError):
        model.model_validate({"text": 42})


def test_generated_model_exports_the_original_schema() -> None:
    schema = definition().input_schema

    model = build_parameters_model("echo", schema)

    assert model.model_json_schema() == schema


def test_optional_arguments_default_to_none() -> None:
    schema = {
        "type": "object",
        "properties": {
            "text": {"type": "string"},
            "count": {"type": "integer"},
        },
    }

    model = build_parameters_model("echo", schema)
    instance = model.model_validate({"text": "x"})

    assert instance.model_dump(exclude_none=True) == {"text": "x"}


def test_complex_schema_falls_back_to_permissive_model() -> None:
    schema = {
        "type": "object",
        "properties": {"value": {"$ref": "#/definitions/value"}},
        "required": ["value"],
    }

    model = build_parameters_model("echo", schema)
    instance = model.model_validate({"value": {"nested": True}})

    assert instance.model_dump()["value"] == {"nested": True}
    assert model.model_json_schema() == schema


def test_invalid_property_name_falls_back_to_permissive_model() -> None:
    schema = {
        "type": "object",
        "properties": {"not-a-python-name": {"type": "string"}},
    }

    model = build_parameters_model("echo", schema)

    assert model.model_validate({"not-a-python-name": "x"})


@pytest.mark.parametrize(
    ("hints", "override", "expected"),
    [
        ({"read_only_hint": True}, None, RiskLevel.READ),
        ({"destructive_hint": True}, None, RiskLevel.DESTRUCTIVE),
        ({}, None, RiskLevel.WRITE),
        ({"read_only_hint": True}, RiskLevel.DESTRUCTIVE, RiskLevel.DESTRUCTIVE),
    ],
)
def test_risk_mapping(
    hints: dict[str, bool],
    override: RiskLevel | None,
    expected: RiskLevel,
) -> None:
    config = server_config(risk_level=override)
    adapter = McpToolAdapter(definition(**hints), client=object(), config=config)  # type: ignore[arg-type]

    assert adapter.risk_level is expected


async def test_adapter_delegates_with_server_tool_name() -> None:
    calls: list[tuple[str, dict[str, Any]]] = []

    class FakeClient:
        async def call_tool(self, name: str, arguments: dict[str, Any]) -> ToolResult:
            calls.append((name, arguments))
            return ToolResult(success=True, output="ok")

    adapter = McpToolAdapter(
        definition(name="server.echo"),
        client=FakeClient(),  # type: ignore[arg-type]
        config=server_config(),
        name="echo",
    )
    params = adapter.parameters_schema.model_validate({"text": "hello"})

    result = await adapter.execute(params)

    assert result.success is True
    assert calls == [("server.echo", {"text": "hello"})]
    assert adapter.name == "echo"
    assert adapter.category.value == "mcp"


async def test_adapter_rejects_an_unexpected_parameter_type() -> None:
    adapter = McpToolAdapter(definition(), client=object(), config=server_config())  # type: ignore[arg-type]

    class OtherParams:
        pass

    result = await adapter.execute(OtherParams())  # type: ignore[arg-type]

    assert result.success is False
    assert "Unexpected parameter type" in (result.error or "")


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("echo", "echo"),
        ("server.echo", "server_echo"),
        ("1starts-with-digit", "mcp_1starts-with-digit"),
        ("", "tool"),
        ("a" * 100, "a" * 64),
    ],
)
def test_tool_names_are_sanitized(raw: str, expected: str) -> None:
    assert sanitize_tool_name(raw) == expected


def test_untrusted_text_control_characters_are_removed() -> None:
    assert sanitize_text("safe\x1b[31m text\x07") == "safe[31m text"


def test_tool_names_are_fitted_to_the_limit() -> None:
    name = fit_tool_name("a" * 60, prefix="server_", suffix="_2")

    assert len(name) <= 64
    assert name.startswith("server_")
    assert name.endswith("_2")
