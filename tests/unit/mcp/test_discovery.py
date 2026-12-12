"""Tests for MCP tool discovery and registry integration."""

from __future__ import annotations

from collections.abc import Callable

from gemini_cli.mcp.client import McpClient
from gemini_cli.mcp.discovery import McpDiscovery
from gemini_cli.mcp.server_config import McpServerConfig, TransportType
from gemini_cli.tools import ToolRegistry
from tests.fixtures.fake_tools import FakeTool
from tests.fixtures.mcp_servers import build_tool_server, transport_factory


def stdio_config(name: str, *, enabled: bool = True) -> McpServerConfig:
    return McpServerConfig(
        name=name,
        transport=TransportType.STDIO,
        command="in-memory",
        enabled=enabled,
    )


async def test_discovery_registers_tools_and_keeps_client() -> None:
    registry = ToolRegistry()
    discovery = McpDiscovery(
        client_factory=lambda: McpClient(
            transport_factory=transport_factory(build_tool_server())
        )
    )

    runtime = await discovery.discover_and_register(
        [stdio_config("test")],
        registry,
    )
    try:
        assert runtime.registered_tools == ["echo"]
        assert [tool.name for tool in registry.list_tools()] == ["echo"]
        assert len(runtime.clients) == 1
        assert runtime.failures == []
    finally:
        await runtime.close()


async def test_name_conflict_uses_the_server_prefix() -> None:
    registry = ToolRegistry()
    registry.register(FakeTool(name="echo"))
    discovery = McpDiscovery(
        client_factory=lambda: McpClient(
            transport_factory=transport_factory(build_tool_server())
        )
    )

    runtime = await discovery.discover_and_register(
        [stdio_config("test")],
        registry,
    )
    try:
        assert runtime.registered_tools == ["test_echo"]
        assert {tool.name for tool in registry.list_tools()} == {
            "echo",
            "test_echo",
        }
    finally:
        await runtime.close()


async def test_two_servers_with_the_same_tool_do_not_overwrite() -> None:
    registry = ToolRegistry()
    builders: list[Callable[[], object]] = [
        lambda: build_tool_server(),
        lambda: build_tool_server(),
    ]
    discovery = McpDiscovery(
        client_factory=lambda: McpClient(
            transport_factory=transport_factory(builders.pop(0))  # type: ignore[arg-type]
        )
    )

    runtime = await discovery.discover_and_register(
        [stdio_config("one"), stdio_config("two")],
        registry,
    )
    try:
        assert len(runtime.registered_tools) == 2
        assert len(set(runtime.registered_tools)) == 2
    finally:
        await runtime.close()


async def test_disabled_server_is_skipped() -> None:
    registry = ToolRegistry()
    discovery = McpDiscovery(
        client_factory=lambda: McpClient(
            transport_factory=transport_factory(build_tool_server())
        )
    )

    runtime = await discovery.discover_and_register(
        [stdio_config("test", enabled=False)],
        registry,
    )

    assert runtime.clients == []
    assert runtime.registered_tools == []
    assert registry.list_tools() == []


async def test_connection_failure_is_reported_without_crashing() -> None:
    registry = ToolRegistry()

    class FailingClient:
        server_name = "broken"

        async def connect(self, config: McpServerConfig) -> None:
            del config
            raise RuntimeError("server not installed")

        async def list_tools(self) -> list:
            return []

        async def disconnect(self) -> None:
            return None

    discovery = McpDiscovery(
        client_factory=lambda: FailingClient()  # type: ignore[return-value]
    )

    runtime = await discovery.discover_and_register(
        [stdio_config("broken")],
        registry,
    )

    assert runtime.clients == []
    assert runtime.registered_tools == []
    assert len(runtime.failures) == 1
    assert "server not installed" in runtime.failures[0].error


async def test_server_without_tools_is_disconnected() -> None:
    registry = ToolRegistry()
    connected: list[bool] = []
    disconnected: list[bool] = []

    class EmptyClient:
        server_name = "empty"

        async def connect(self, config: McpServerConfig) -> None:
            del config
            connected.append(True)

        async def list_tools(self) -> list:
            return []

        async def disconnect(self) -> None:
            disconnected.append(True)

    discovery = McpDiscovery(
        client_factory=lambda: EmptyClient()  # type: ignore[return-value]
    )

    runtime = await discovery.discover_and_register(
        [stdio_config("empty")],
        registry,
    )

    assert connected == [True]
    assert disconnected == [True]
    assert runtime.clients == []


async def test_runtime_close_disconnects_every_client() -> None:
    disconnected: list[str] = []

    class FakeClient:
        def __init__(self, name: str) -> None:
            self.server_name = name

        async def disconnect(self) -> None:
            disconnected.append(self.server_name)

    runtime = type("Runtime", (), {})()
    from gemini_cli.mcp.discovery import McpRuntime

    runtime = McpRuntime(
        clients=[FakeClient("one"), FakeClient("two")],  # type: ignore[list-item]
    )

    await runtime.close()

    assert disconnected == ["two", "one"]
    assert runtime.clients == []
