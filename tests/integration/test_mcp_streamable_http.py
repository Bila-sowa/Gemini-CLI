"""Integration test for the real Streamable HTTP transport."""

from __future__ import annotations

import socket
import threading
import time

import pytest
import uvicorn
from mcp.server.mcpserver import MCPServer

from gemini_cli.mcp.client import McpClient
from gemini_cli.mcp.server_config import McpServerConfig, TransportType


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@pytest.mark.integration
async def test_streamable_http_server_lifecycle() -> None:
    server = MCPServer("streamable-http-test")

    @server.tool()
    def echo(text: str) -> str:
        return f"http: {text}"

    port = _free_port()
    uvicorn_server = uvicorn.Server(
        uvicorn.Config(
            server.streamable_http_app(),
            host="127.0.0.1",
            port=port,
            log_level="error",
            lifespan="on",
        )
    )
    thread = threading.Thread(target=uvicorn_server.run, daemon=True)
    thread.start()
    try:
        for _ in range(50):
            if uvicorn_server.started:
                break
            time.sleep(0.1)
        assert uvicorn_server.started

        config = McpServerConfig(
            name="http",
            transport=TransportType.STREAMABLE_HTTP,
            url=f"http://127.0.0.1:{port}/mcp",
            timeout_seconds=10,
        )
        client = McpClient(startup_timeout_seconds=10)
        await client.connect(config)
        try:
            tools = await client.list_tools()
            assert [tool.name for tool in tools] == ["echo"]

            result = await client.call_tool("echo", {"text": "hello"})
            assert result.success is True
            assert result.output == "http: hello"
        finally:
            await client.disconnect()
    finally:
        uvicorn_server.should_exit = True
        thread.join(timeout=5)
