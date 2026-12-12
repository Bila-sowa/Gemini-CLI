"""Integration test for the real stdio transport and process lifecycle."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from gemini_cli.mcp.client import McpClient
from gemini_cli.mcp.server_config import McpServerConfig, TransportType

SERVER_SCRIPT = Path(__file__).parents[1] / "fixtures" / "mcp_stdio_server.py"


@pytest.mark.integration
async def test_stdio_server_lifecycle() -> None:
    config = McpServerConfig(
        name="stdio",
        transport=TransportType.STDIO,
        command=sys.executable,
        args=[str(SERVER_SCRIPT)],
        timeout_seconds=10,
    )
    client = McpClient(startup_timeout_seconds=10)

    await client.connect(config)
    try:
        tools = await client.list_tools()
        assert [tool.name for tool in tools] == ["echo"]

        result = await client.call_tool("echo", {"text": "hello"})
        assert result.success is True
        assert result.output == "stdio: hello"
    finally:
        await client.disconnect()

    assert client.is_connected is False
