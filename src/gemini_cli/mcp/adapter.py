"""Adapt MCP tools to the local ``BaseTool`` contract."""

from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel

from gemini_cli.mcp.client import McpClient
from gemini_cli.mcp.schema import build_parameters_model
from gemini_cli.mcp.server_config import McpServerConfig, McpToolDefinition
from gemini_cli.tools.base import BaseTool, RiskLevel, ToolCategory, ToolResult

GEMINI_TOOL_NAME_PATTERN = re.compile(r"^[A-Za-z_][A-Za-z0-9_-]{0,63}$")
MAX_DESCRIPTION_CHARS = 2_000
_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")


def sanitize_text(text: str, limit: int = MAX_DESCRIPTION_CHARS) -> str:
    """Remove terminal control characters from untrusted MCP text."""
    return _CONTROL_CHARS.sub("", text).strip()[:limit]


def sanitize_tool_name(raw_name: str) -> str:
    """Return a Gemini-compatible tool name derived from *raw_name*."""
    cleaned = re.sub(r"[^A-Za-z0-9_-]", "_", raw_name).strip("_-")
    if not cleaned:
        cleaned = "tool"
    if not (cleaned[0].isalpha() or cleaned[0] == "_"):
        cleaned = f"mcp_{cleaned}"
    return cleaned[:64]


def fit_tool_name(name: str, prefix: str = "", suffix: str = "") -> str:
    """Fit *name* into the 64-character tool-name limit."""
    budget = 64 - len(prefix) - len(suffix)
    if budget < 1:
        return (prefix + suffix)[:64]
    return f"{prefix}{name[:budget]}{suffix}"


class McpToolAdapter(BaseTool):
    """Expose one MCP tool as a validated local tool."""

    def __init__(
        self,
        definition: McpToolDefinition,
        client: McpClient,
        config: McpServerConfig,
        *,
        name: str | None = None,
    ) -> None:
        self._definition = definition
        self._client = client
        self._config = config
        self._name = name or sanitize_tool_name(definition.name)
        self._parameters_schema = build_parameters_model(
            self._name,
            definition.input_schema,
        )

    @property
    def name(self) -> str:
        return self._name

    @property
    def original_name(self) -> str:
        """The tool name advertised by the MCP server."""
        return self._definition.name

    @property
    def server_name(self) -> str:
        return self._config.name

    @property
    def description(self) -> str:
        text = sanitize_text(self._definition.description)
        if not text:
            text = (
                f"Tool '{self._definition.name}' from MCP server '{self._config.name}'."
            )
        return sanitize_text(f"[MCP:{self._config.name}] {text}")

    @property
    def parameters_schema(self) -> type[BaseModel]:
        return self._parameters_schema

    @property
    def category(self) -> ToolCategory:
        return ToolCategory.MCP

    @property
    def risk_level(self) -> RiskLevel:
        return self._config.tool_risk(self._definition)

    async def execute(self, params: BaseModel) -> ToolResult:
        if not isinstance(params, self._parameters_schema):
            return ToolResult(
                success=False,
                output="",
                error=f"Unexpected parameter type for MCP tool '{self._name}'.",
            )

        arguments: dict[str, Any] = params.model_dump(exclude_none=True)
        return await self._client.call_tool(self._definition.name, arguments)


__all__ = [
    "GEMINI_TOOL_NAME_PATTERN",
    "McpToolAdapter",
    "fit_tool_name",
    "sanitize_text",
    "sanitize_tool_name",
]
