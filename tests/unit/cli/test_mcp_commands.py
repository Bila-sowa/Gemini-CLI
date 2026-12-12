"""Tests for the MCP management commands."""

from __future__ import annotations

import tomllib
from pathlib import Path

import pytest
from typer.testing import CliRunner

from gemini_cli.cli.app import app
from gemini_cli.mcp.server_config import McpToolDefinition

runner = CliRunner()


@pytest.fixture(autouse=True)
def _isolate_mcp_config(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Path:
    path = tmp_path / "mcp.toml"
    monkeypatch.setenv("GEMINI_MCP_CONFIG_PATH", str(path))
    return path


def test_mcp_help_lists_commands() -> None:
    result = runner.invoke(app, ["mcp", "--help"])

    assert result.exit_code == 0
    for command in ("list", "add", "remove", "test"):
        assert command in result.stdout


def test_mcp_list_reports_empty_configuration(_isolate_mcp_config: Path) -> None:
    result = runner.invoke(app, ["mcp", "list"])

    assert result.exit_code == 0
    assert "No MCP servers are configured" in result.stdout


def test_mcp_add_stdio_and_list(_isolate_mcp_config: Path) -> None:
    result = runner.invoke(
        app,
        [
            "mcp",
            "add",
            "filesystem",
            "--transport",
            "stdio",
            "--command",
            "npx",
            "--arg",
            "-y",
            "--arg",
            "server",
        ],
    )

    assert result.exit_code == 0, result.stderr
    document = tomllib.loads(_isolate_mcp_config.read_text(encoding="utf-8"))
    assert document["servers"][0]["name"] == "filesystem"
    assert document["servers"][0]["args"] == ["-y", "server"]

    listed = runner.invoke(app, ["mcp", "list"])
    assert listed.exit_code == 0
    assert "filesystem" in listed.stdout
    assert "stdio" in listed.stdout
    assert "npx" in listed.stdout
    assert "-y" not in listed.stdout


def test_mcp_add_sse_with_header(_isolate_mcp_config: Path) -> None:
    result = runner.invoke(
        app,
        [
            "mcp",
            "add",
            "remote",
            "--transport",
            "sse",
            "--url",
            "https://example.com/sse?token=secret",
            "--header",
            "Authorization=Bearer secret",
        ],
    )

    assert result.exit_code == 0, result.stderr
    document = tomllib.loads(_isolate_mcp_config.read_text(encoding="utf-8"))
    server = document["servers"][0]
    assert server["url"] == "https://example.com/sse?token=secret"
    assert server["headers"] == {"Authorization": "Bearer secret"}
    assert "secret" not in result.stdout


def test_mcp_add_streamable_http_alias(_isolate_mcp_config: Path) -> None:
    result = runner.invoke(
        app,
        [
            "mcp",
            "add",
            "github",
            "--transport",
            "http",
            "--url",
            "https://api.githubcopilot.com/mcp/?token=secret",
            "--header",
            "Authorization=Bearer secret",
        ],
    )

    assert result.exit_code == 0, result.stderr
    document = tomllib.loads(_isolate_mcp_config.read_text(encoding="utf-8"))
    server = document["servers"][0]
    assert server["transport"] == "streamable-http"
    assert server["url"] == "https://api.githubcopilot.com/mcp/?token=secret"
    assert "secret" not in result.stdout

    listed = runner.invoke(app, ["mcp", "list"])
    assert listed.exit_code == 0
    assert "streamable-http" in listed.stdout
    assert "token=secret" not in listed.stdout


def test_mcp_add_rejects_unknown_transport() -> None:
    result = runner.invoke(
        app,
        ["mcp", "add", "bad", "--transport", "websocket"],
    )

    assert result.exit_code == 1
    assert "unknown transport" in result.stderr


def test_mcp_add_rejects_missing_stdio_command() -> None:
    result = runner.invoke(app, ["mcp", "add", "bad", "--transport", "stdio"])

    assert result.exit_code == 1
    assert "requires a command" in result.stderr


def test_mcp_add_rejects_invalid_env_pair() -> None:
    result = runner.invoke(
        app,
        [
            "mcp",
            "add",
            "bad",
            "--command",
            "server",
            "--env",
            "NOT_A_PAIR",
        ],
    )

    assert result.exit_code == 1
    assert "expected KEY=VALUE" in result.stderr


def test_mcp_add_rejects_invalid_risk() -> None:
    result = runner.invoke(
        app,
        [
            "mcp",
            "add",
            "bad",
            "--command",
            "server",
            "--risk",
            "unknown",
        ],
    )

    assert result.exit_code == 1
    assert "unknown" in result.stderr.lower()


def test_mcp_remove(_isolate_mcp_config: Path) -> None:
    runner.invoke(
        app,
        ["mcp", "add", "filesystem", "--command", "server"],
    )

    result = runner.invoke(app, ["mcp", "remove", "filesystem"])

    assert result.exit_code == 0
    assert "Removed" in result.stdout
    assert tomllib.loads(_isolate_mcp_config.read_text(encoding="utf-8")) == {}


def test_mcp_remove_unknown_server() -> None:
    result = runner.invoke(app, ["mcp", "remove", "missing"])

    assert result.exit_code == 1
    assert "No MCP server" in result.stderr


def test_mcp_test_lists_tools(
    _isolate_mcp_config: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner.invoke(
        app,
        ["mcp", "add", "filesystem", "--command", "server"],
    )

    async def fake_probe(
        config: object,
        *,
        startup_timeout: float,
        max_output_bytes: int,
    ) -> list[McpToolDefinition]:
        del config, startup_timeout, max_output_bytes
        return [
            McpToolDefinition(
                name="read_file",
                description="Read a file.",
                input_schema={"type": "object"},
            )
        ]

    monkeypatch.setattr(
        "gemini_cli.cli.commands.mcp._probe_server",
        fake_probe,
    )

    result = runner.invoke(app, ["mcp", "test", "filesystem"])

    assert result.exit_code == 0
    assert "read_file" in result.stdout


def test_mcp_list_probe_reports_failures(
    _isolate_mcp_config: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner.invoke(
        app,
        ["mcp", "add", "filesystem", "--command", "server"],
    )

    async def failing_probe(
        config: object,
        *,
        startup_timeout: float,
        max_output_bytes: int,
    ) -> list[McpToolDefinition]:
        del config, startup_timeout, max_output_bytes
        raise RuntimeError("not available")

    monkeypatch.setattr(
        "gemini_cli.cli.commands.mcp._probe_server",
        failing_probe,
    )

    result = runner.invoke(app, ["mcp", "list", "--probe"])

    assert result.exit_code == 0
    assert "could not probe" in result.stderr
