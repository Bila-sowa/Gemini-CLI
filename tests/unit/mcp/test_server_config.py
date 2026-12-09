"""Tests for MCP server configuration and persistence."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

from gemini_cli.mcp.server_config import (
    McpConfigError,
    McpConfigStore,
    McpServerConfig,
    TransportType,
    parse_transport,
)
from gemini_cli.tools.base import RiskLevel


def test_stdio_configuration_is_valid() -> None:
    config = McpServerConfig(
        name="filesystem",
        transport=TransportType.STDIO,
        command="npx",
        args=["-y", "@modelcontextprotocol/server-filesystem"],
        env={"LOG_LEVEL": "info"},
        timeout_seconds=20,
        risk_level=RiskLevel.READ,
    )

    assert config.command == "npx"
    assert config.args[0] == "-y"
    assert config.env == {"LOG_LEVEL": "info"}
    assert config.risk_level is RiskLevel.READ


def test_sse_configuration_is_valid() -> None:
    config = McpServerConfig(
        name="remote",
        transport=TransportType.SSE,
        url="http://localhost:3000/sse",
        headers={"Authorization": "Bearer token"},
    )

    assert config.url == "http://localhost:3000/sse"
    assert config.headers["Authorization"].startswith("Bearer")


def test_streamable_http_configuration_is_valid() -> None:
    config = McpServerConfig(
        name="github",
        transport=TransportType.STREAMABLE_HTTP,
        url="https://api.githubcopilot.com/mcp/",
        headers={"Authorization": "Bearer github_pat_token"},
    )

    assert config.transport is TransportType.STREAMABLE_HTTP
    assert config.url == "https://api.githubcopilot.com/mcp/"


def test_http_transport_alias_is_accepted() -> None:
    config = McpServerConfig(
        name="github",
        transport="http",  # type: ignore[arg-type]
        url="https://api.githubcopilot.com/mcp/",
    )

    assert config.transport is TransportType.STREAMABLE_HTTP


def test_parse_transport_accepts_aliases() -> None:
    assert parse_transport("http") is TransportType.STREAMABLE_HTTP
    assert parse_transport("streamable_http") is TransportType.STREAMABLE_HTTP
    assert parse_transport("STREAMABLE-HTTP") is TransportType.STREAMABLE_HTTP
    assert parse_transport("sse") is TransportType.SSE


def test_streamable_http_requires_a_url() -> None:
    with pytest.raises(ValidationError, match="requires a URL"):
        McpServerConfig(
            name="github",
            transport=TransportType.STREAMABLE_HTTP,
        )


def test_streamable_http_rejects_stdio_fields() -> None:
    with pytest.raises(ValidationError, match="must not define a command"):
        McpServerConfig(
            name="github",
            transport=TransportType.STREAMABLE_HTTP,
            url="https://api.githubcopilot.com/mcp/",
            command="server",
        )


def test_stdio_requires_a_command() -> None:
    with pytest.raises(ValidationError, match="requires a command"):
        McpServerConfig(
            name="filesystem",
            transport=TransportType.STDIO,
        )


def test_stdio_rejects_a_url() -> None:
    with pytest.raises(ValidationError, match="must not define a URL"):
        McpServerConfig(
            name="filesystem",
            transport=TransportType.STDIO,
            command="server",
            url="http://localhost:1/sse",
        )


def test_stdio_rejects_control_characters_in_command() -> None:
    with pytest.raises(ValidationError, match="control characters"):
        McpServerConfig(
            name="filesystem",
            transport=TransportType.STDIO,
            command="server\x1b[31m",
        )


def test_sse_requires_a_url() -> None:
    with pytest.raises(ValidationError, match="requires a URL"):
        McpServerConfig(name="remote", transport=TransportType.SSE)


def test_sse_rejects_a_command() -> None:
    with pytest.raises(ValidationError, match="must not define a command"):
        McpServerConfig(
            name="remote",
            transport=TransportType.SSE,
            url="http://localhost:1/sse",
            command="server",
        )


def test_sse_rejects_stdio_environment() -> None:
    with pytest.raises(ValidationError, match="stdio environment"):
        McpServerConfig(
            name="remote",
            transport=TransportType.SSE,
            url="http://localhost:1/sse",
            env={"KEY": "value"},
        )


@pytest.mark.parametrize(
    "name",
    ["", "bad name", "a/b", "-leading", "x" * 33],
)
def test_invalid_server_names_are_rejected(name: str) -> None:
    with pytest.raises(ValidationError, match="Server names"):
        McpServerConfig(
            name=name,
            transport=TransportType.STDIO,
            command="server",
        )


@pytest.mark.parametrize(
    "url",
    [
        "ftp://example.com/sse",
        "https://",
        "https://user:secret@example.com/sse",
        "https://example.com/sse#fragment",
    ],
)
def test_invalid_remote_urls_are_rejected(url: str) -> None:
    with pytest.raises(ValidationError, match="MCP remote URLs"):
        McpServerConfig(
            name="remote",
            transport=TransportType.SSE,
            url=url,
        )


def test_store_round_trip_preserves_all_fields(tmp_path: Path) -> None:
    path = tmp_path / "mcp.toml"
    store = McpConfigStore(path)
    config = McpServerConfig(
        name="remote",
        transport=TransportType.SSE,
        url="https://example.com/sse",
        headers={"X-API-Key": "value"},
        enabled=False,
        timeout_seconds=12.5,
        risk_level=RiskLevel.DESTRUCTIVE,
    )

    store.save([config])

    loaded = store.load()
    assert loaded == [config]
    if sys.platform != "win32":
        assert path.stat().st_mode & 0o777 == 0o600


def test_store_returns_empty_when_file_is_missing(tmp_path: Path) -> None:
    assert McpConfigStore(tmp_path / "missing.toml").load() == []


def test_store_rejects_duplicate_names(tmp_path: Path) -> None:
    store = McpConfigStore(tmp_path / "mcp.toml")
    store.add(
        McpServerConfig(
            name="one",
            transport=TransportType.STDIO,
            command="server",
        )
    )

    with pytest.raises(McpConfigError, match="already exists"):
        store.add(
            McpServerConfig(
                name="one",
                transport=TransportType.STDIO,
                command="other",
            )
        )


def test_store_removes_a_server(tmp_path: Path) -> None:
    store = McpConfigStore(tmp_path / "mcp.toml")
    first = McpServerConfig(
        name="one",
        transport=TransportType.STDIO,
        command="server",
    )
    second = McpServerConfig(
        name="two",
        transport=TransportType.STDIO,
        command="server",
    )
    store.save([first, second])

    removed = store.remove("one")

    assert removed == first
    assert [config.name for config in store.load()] == ["two"]


def test_store_remove_unknown_server_raises(tmp_path: Path) -> None:
    store = McpConfigStore(tmp_path / "mcp.toml")

    with pytest.raises(McpConfigError, match="No MCP server"):
        store.remove("missing")


def test_store_rejects_invalid_toml(tmp_path: Path) -> None:
    path = tmp_path / "mcp.toml"
    path.write_text("not = [valid", encoding="utf-8")

    with pytest.raises(McpConfigError, match="Could not parse"):
        McpConfigStore(path).load()


def test_store_rejects_invalid_entry_without_echoing_secret(
    tmp_path: Path,
) -> None:
    path = tmp_path / "mcp.toml"
    path.write_text(
        "\n".join(
            [
                "[[servers]]",
                'name = "filesystem"',
                'transport = "stdio"',
                'command = "server"',
                'env = { SECRET = "secret\\nvalue" }',
            ]
        ),
        encoding="utf-8",
    )

    with pytest.raises(McpConfigError) as excinfo:
        McpConfigStore(path).load()

    assert "secret" not in str(excinfo.value)


def test_store_refuses_symlink(tmp_path: Path) -> None:
    target = tmp_path / "target.toml"
    target.write_text("", encoding="utf-8")
    link = tmp_path / "mcp.toml"
    link.symlink_to(target)
    store = McpConfigStore(link)

    with pytest.raises(McpConfigError, match="symlink"):
        store.load()
    with pytest.raises(McpConfigError, match="symlink"):
        store.save([])
