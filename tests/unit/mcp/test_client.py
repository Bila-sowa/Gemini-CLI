"""Tests for the MCP client lifecycle and result mapping."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any
from unittest.mock import ANY

import pytest
from mcp import types

from gemini_cli.mcp.client import McpClient, McpConnectionError
from gemini_cli.mcp.server_config import McpServerConfig, TransportType
from tests.fixtures.mcp_servers import build_tool_server, transport_factory


def config(
    *,
    timeout: float = 30.0,
    transport: TransportType = TransportType.STDIO,
) -> McpServerConfig:
    if transport is TransportType.SSE:
        return McpServerConfig(
            name="test",
            transport=transport,
            url="http://localhost:3000/sse",
            timeout_seconds=timeout,
        )
    return McpServerConfig(
        name="test",
        transport=transport,
        command="unused-in-memory-server",
        timeout_seconds=timeout,
    )


async def test_connect_list_and_call() -> None:
    builder = build_tool_server()
    client = McpClient(transport_factory=transport_factory(builder))

    await client.connect(config())
    try:
        assert client.is_connected
        assert client.server_name == "test"

        tools = await client.list_tools()
        assert [tool.name for tool in tools] == ["echo"]
        assert tools[0].input_schema["required"] == ["text"]

        result = await client.call_tool("echo", {"text": "hello"})
        assert result.success is True
        assert result.output == "echo: hello"
        assert result.metadata["server"] == "test"
    finally:
        await client.disconnect()

    assert client.is_connected is False


async def test_annotations_are_preserved() -> None:
    builder = build_tool_server(
        annotations=types.ToolAnnotations(
            read_only_hint=True,
            destructive_hint=False,
        )
    )
    client = McpClient(transport_factory=transport_factory(builder))
    await client.connect(config())
    try:
        tools = await client.list_tools()
    finally:
        await client.disconnect()

    assert tools[0].read_only_hint is True
    assert tools[0].destructive_hint is False


async def test_error_result_is_a_failed_tool_result() -> None:
    builder = build_tool_server(error=True)
    client = McpClient(transport_factory=transport_factory(builder))
    await client.connect(config())
    try:
        result = await client.call_tool("echo", {"text": "boom"})
    finally:
        await client.disconnect()

    assert result.success is False
    assert result.error == "echo: boom"
    assert result.output == "echo: boom"


async def test_output_is_truncated_at_the_configured_limit() -> None:
    builder = build_tool_server(response_size=5_000)
    client = McpClient(
        max_output_bytes=100,
        transport_factory=transport_factory(builder),
    )
    await client.connect(config())
    try:
        result = await client.call_tool("echo", {"text": "x"})
    finally:
        await client.disconnect()

    assert result.success is True
    assert result.metadata["truncated"] is True
    assert "[output truncated at 100 bytes]" in result.output
    assert len(result.output.encode("utf-8")) < 200


async def test_timeout_closes_the_connection() -> None:
    builder = build_tool_server(delay=0.25)
    client = McpClient(transport_factory=transport_factory(builder))
    await client.connect(config(timeout=0.05))
    try:
        result = await client.call_tool("echo", {"text": "slow"})
        assert result.success is False
        assert "timed out" in (result.error or "").lower()
        assert client.is_connected is False
    finally:
        await client.disconnect()


async def test_call_before_connect_is_rejected() -> None:
    client = McpClient()

    with pytest.raises(McpConnectionError, match="not connected"):
        await client.call_tool("echo", {})


async def test_connect_twice_is_rejected() -> None:
    builder = build_tool_server()
    client = McpClient(transport_factory=transport_factory(builder))
    await client.connect(config())
    try:
        with pytest.raises(McpConnectionError, match="already connected"):
            await client.connect(config())
    finally:
        await client.disconnect()


async def test_stdio_transport_parameters(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    @asynccontextmanager
    async def fake_stdio(server: Any, errlog: Any):
        captured["server"] = server
        captured["errlog"] = errlog
        yield (object(), object())

    monkeypatch.setattr("gemini_cli.mcp.client.stdio_client", fake_stdio)
    client = McpClient()
    server_config = McpServerConfig(
        name="stdio",
        transport=TransportType.STDIO,
        command="server",
        args=["--flag"],
        env={"KEY": "value"},
    )

    async with client._default_transport(server_config) as streams:
        assert streams == (ANY, ANY)

    assert captured["server"].command == "server"
    assert captured["server"].args == ["--flag"]
    assert captured["server"].env == {"KEY": "value"}


async def test_sse_transport_parameters(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    @asynccontextmanager
    async def fake_sse(url: str, **kwargs: Any):
        captured["url"] = url
        captured["kwargs"] = kwargs
        yield (object(), object())

    monkeypatch.setattr("gemini_cli.mcp.client.sse_client", fake_sse)
    client = McpClient(startup_timeout_seconds=4)
    server_config = McpServerConfig(
        name="sse",
        transport=TransportType.SSE,
        url="https://example.com/sse",
        headers={"Authorization": "Bearer token"},
    )

    async with client._default_transport(server_config):
        pass

    assert captured["url"] == "https://example.com/sse"
    assert captured["kwargs"]["headers"] == {"Authorization": "Bearer token"}
    assert captured["kwargs"]["timeout"] == 4
