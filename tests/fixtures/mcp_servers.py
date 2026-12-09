"""In-process MCP servers and transports for deterministic tests."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager, suppress
from typing import Any

from mcp import types
from mcp.server.lowlevel import Server
from mcp.shared.memory import create_client_server_memory_streams

from gemini_cli.mcp.client import TransportStreams

ServerBuilder = Callable[[], Server]


def build_tool_server(
    *,
    tool_name: str = "echo",
    description: str = "Echo text.",
    annotations: types.ToolAnnotations | None = None,
    error: bool = False,
    response_size: int = 0,
    delay: float = 0.0,
) -> Server:
    """Build a small server with one text tool."""
    server = Server("test-server")

    async def on_list_tools(
        context: Any,
        params: types.PaginatedRequestParams | None,
    ) -> types.ListToolsResult:
        del context, params
        return types.ListToolsResult(
            tools=[
                types.Tool(
                    name=tool_name,
                    description=description,
                    input_schema={
                        "type": "object",
                        "properties": {
                            "text": {
                                "type": "string",
                                "description": "Text to echo.",
                            }
                        },
                        "required": ["text"],
                    },
                    annotations=annotations,
                )
            ]
        )

    async def on_call_tool(
        context: Any,
        params: types.CallToolRequestParams,
    ) -> types.CallToolResult:
        del context
        if delay:
            await asyncio.sleep(delay)
        text = str(params.arguments.get("text", ""))
        if response_size:
            text = text.ljust(response_size, "x")
        return types.CallToolResult(
            content=[types.TextContent(type="text", text=f"echo: {text}")],
            is_error=error,
        )

    server.add_request_handler(
        "tools/list",
        types.PaginatedRequestParams,
        on_list_tools,
    )
    server.add_request_handler(
        "tools/call",
        types.CallToolRequestParams,
        on_call_tool,
    )
    return server


@asynccontextmanager
async def memory_transport(
    builder: ServerBuilder,
) -> AsyncIterator[TransportStreams]:
    """Run *builder* over an in-memory MCP transport."""
    async with create_client_server_memory_streams() as (
        client_streams,
        server_streams,
    ):
        server = builder()
        task = asyncio.create_task(
            server.run(
                server_streams[0],
                server_streams[1],
                server.create_initialization_options(),
            )
        )
        try:
            yield client_streams
        finally:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task


def transport_factory(builder: Server | ServerBuilder) -> Callable[[Any], Any]:
    """Return a transport factory compatible with ``McpClient``."""
    builder_fn: ServerBuilder = builder if callable(builder) else lambda: builder

    @asynccontextmanager
    async def factory(config: Any) -> AsyncIterator[TransportStreams]:
        del config
        async with memory_transport(builder_fn) as streams:
            yield streams

    return factory


__all__ = [
    "ServerBuilder",
    "build_tool_server",
    "memory_transport",
    "transport_factory",
]
