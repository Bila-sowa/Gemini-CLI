"""Tests for MCP integration in the CLI runtime."""

from __future__ import annotations

from pathlib import Path

import pytest

from gemini_cli.auth.api_key import ResolvedApiKey
from gemini_cli.cli.runtime import build_runtime
from gemini_cli.config import Settings
from gemini_cli.mcp.discovery import McpRuntime
from gemini_cli.mcp.server_config import McpConfigStore, McpServerConfig, TransportType
from gemini_cli.tools import ToolRegistry
from tests.fixtures.fake_tools import FakeTool


def fake_key(settings: Settings) -> ResolvedApiKey:
    del settings
    return ResolvedApiKey(key="test-key", source="environment")


async def test_build_runtime_registers_mcp_tools(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "mcp.toml"
    monkeypatch.setenv("GEMINI_MCP_CONFIG_PATH", str(config_path))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        "gemini_cli.cli.runtime.resolve_api_key",
        fake_key,
    )
    McpConfigStore(config_path).save(
        [
            McpServerConfig(
                name="test",
                transport=TransportType.STDIO,
                command="server",
            )
        ]
    )

    disconnected: list[str] = []

    class FakeClient:
        server_name = "test"

        async def disconnect(self) -> None:
            disconnected.append("test")

    async def fake_discover(
        self: object,
        configs: list[McpServerConfig],
        registry: ToolRegistry,
    ) -> McpRuntime:
        del self
        assert [config.name for config in configs] == ["test"]
        registry.register(FakeTool(name="mcp_tool"))
        return McpRuntime(
            clients=[FakeClient()],  # type: ignore[list-item]
            registered_tools=["mcp_tool"],
        )

    monkeypatch.setattr(
        "gemini_cli.cli.runtime.McpDiscovery.discover_and_register",
        fake_discover,
    )

    runtime = await build_runtime(Settings(_env_file=None, allowed_roots=[]))
    try:
        assert "mcp_tool" in {tool.name for tool in runtime.registry.list_tools()}
        assert runtime.mcp.registered_tools == ["mcp_tool"]
    finally:
        await runtime.close()
    await runtime.close()

    assert disconnected == ["test"]


async def test_mcp_is_skipped_when_disabled(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        "gemini_cli.cli.runtime.resolve_api_key",
        fake_key,
    )
    monkeypatch.setattr(
        "gemini_cli.cli.runtime.McpDiscovery.discover_and_register",
        lambda *args, **kwargs: pytest.fail("MCP discovery must not run"),
    )

    runtime = await build_runtime(
        Settings(_env_file=None, allowed_roots=[], mcp_enabled=False)
    )
    try:
        assert runtime.mcp.registered_tools == []
        assert runtime.mcp.clients == []
    finally:
        await runtime.close()


async def test_invalid_mcp_configuration_does_not_break_builtins(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "mcp.toml"
    config_path.write_text("not = [valid", encoding="utf-8")
    monkeypatch.setenv("GEMINI_MCP_CONFIG_PATH", str(config_path))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        "gemini_cli.cli.runtime.resolve_api_key",
        fake_key,
    )

    runtime = await build_runtime(Settings(_env_file=None, allowed_roots=[]))
    try:
        names = {tool.name for tool in runtime.registry.list_tools()}
        assert "read_file" in names
        assert runtime.mcp.clients == []
    finally:
        await runtime.close()
