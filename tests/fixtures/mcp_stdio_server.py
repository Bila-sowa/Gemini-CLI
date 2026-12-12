"""Minimal MCP stdio server used by the transport integration test."""

from __future__ import annotations

from typing import Any

import anyio
from mcp import types
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server


def build_server() -> Server:
    server = Server("stdio-test-server")

    async def on_list_tools(
        context: Any,
        params: types.PaginatedRequestParams | None,
    ) -> types.ListToolsResult:
        del context, params
        return types.ListToolsResult(
            tools=[
                types.Tool(
                    name="echo",
                    description="Echo text over stdio.",
                    input_schema={
                        "type": "object",
                        "properties": {"text": {"type": "string"}},
                        "required": ["text"],
                    },
                )
            ]
        )

    async def on_call_tool(
        context: Any,
        params: types.CallToolRequestParams,
    ) -> types.CallToolResult:
        del context
        text = str(params.arguments.get("text", ""))
        return types.CallToolResult(
            content=[types.TextContent(type="text", text=f"stdio: {text}")]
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


async def main() -> None:
    server = build_server()
    async with stdio_server() as (read_stream, write_stream):
        await server.run(
            read_stream,
            write_stream,
            server.create_initialization_options(),
        )


if __name__ == "__main__":
    anyio.run(main)
