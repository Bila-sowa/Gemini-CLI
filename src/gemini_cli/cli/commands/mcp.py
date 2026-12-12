"""MCP server management commands."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Annotated
from urllib.parse import urlsplit, urlunsplit

import typer
from pydantic import ValidationError

from gemini_cli.config import Settings
from gemini_cli.mcp import (
    McpClient,
    McpConfigError,
    McpConfigStore,
    McpServerConfig,
    McpToolDefinition,
    TransportType,
    parse_transport,
)
from gemini_cli.mcp.adapter import sanitize_text
from gemini_cli.tools.base import RiskLevel

_ERROR_COLOR = typer.colors.RED


def _print_error(message: str) -> None:
    typer.secho(f"Error: {message}", fg=_ERROR_COLOR, err=True)


def _store() -> McpConfigStore:
    settings = Settings()
    configured = settings.mcp_config_path.strip()
    path = Path(configured).expanduser() if configured else None
    return McpConfigStore(path)


def _format_validation_error(exc: ValidationError) -> str:
    parts: list[str] = []
    for error in exc.errors(include_url=False, include_input=False):
        location = ".".join(str(part) for part in error.get("loc", ()))
        message = error.get("msg", "invalid value")
        parts.append(f"{location}: {message}" if location else message)
    return "; ".join(parts) or "invalid configuration"


def _parse_pairs(
    values: list[str] | None,
    *,
    label: str,
) -> dict[str, str]:
    pairs: dict[str, str] = {}
    for item in values or []:
        key, separator, value = item.partition("=")
        if not separator or not key.strip():
            msg = f"Invalid {label} value {item!r}; expected KEY=VALUE."
            raise ValueError(msg)
        pairs[key.strip()] = value
    return pairs


def _safe_target(config: McpServerConfig) -> str:
    if config.transport is TransportType.STDIO:
        suffix = f" (+{len(config.args)} args)" if config.args else ""
        return sanitize_text(f"{config.command}{suffix}")
    parts = urlsplit(config.url or "")
    return sanitize_text(urlunsplit((parts.scheme, parts.netloc, parts.path, "", "")))


def list_servers(
    probe: bool = typer.Option(
        False,
        "--probe",
        help="Connect to enabled servers and list their tools.",
    ),
) -> None:
    """List configured MCP servers."""
    try:
        configs = _store().load()
    except McpConfigError as exc:
        _print_error(str(exc))
        raise typer.Exit(code=1) from exc

    if not configs:
        typer.echo("No MCP servers are configured.")
        typer.echo("Add one with 'gemini-cli-py mcp add <name> ...'.")
        return

    typer.echo("NAME\tTRANSPORT\tENABLED\tTARGET")
    for config in configs:
        enabled = "yes" if config.enabled else "no"
        typer.echo(
            f"{config.name}\t{config.transport.value}\t{enabled}\t"
            f"{_safe_target(config)}"
        )

    if not probe:
        return

    settings = Settings()
    for config in configs:
        if not config.enabled:
            continue
        typer.echo(f"\n[{config.name}]")
        try:
            tools = asyncio.run(
                _probe_server(
                    config,
                    startup_timeout=settings.mcp_startup_timeout_seconds,
                    max_output_bytes=settings.mcp_max_output_bytes,
                )
            )
        except Exception as exc:
            _print_error(f"could not probe '{config.name}': {exc}")
            continue
        if not tools:
            typer.echo("  (no tools)")
            continue
        for definition in tools:
            description = sanitize_text(definition.description).splitlines()
            summary = description[0] if description else "(no description)"
            name = sanitize_text(definition.name, limit=120)
            typer.echo(f"  {name}\t{summary[:120]}")


def add_server(
    name: str = typer.Argument(..., help="Unique server name."),
    transport: str = typer.Option(
        "stdio",
        "--transport",
        "-t",
        help="Transport: stdio, sse, or streamable-http (alias: http).",
    ),
    command: str | None = typer.Option(
        None,
        "--command",
        "-c",
        help="Executable for a stdio server.",
    ),
    args: Annotated[
        list[str] | None,
        typer.Option(
            "--arg",
            help="Argument for a stdio server. Repeat for multiple values.",
        ),
    ] = None,
    url: str | None = typer.Option(
        None,
        "--url",
        help="Remote MCP endpoint URL (SSE or Streamable HTTP).",
    ),
    env: Annotated[
        list[str] | None,
        typer.Option(
            "--env",
            help="Environment variable for a stdio server (KEY=VALUE).",
        ),
    ] = None,
    header: Annotated[
        list[str] | None,
        typer.Option(
            "--header",
            help="HTTP header for a remote server (KEY=VALUE).",
        ),
    ] = None,
    disabled: bool = typer.Option(
        False,
        "--disabled",
        help="Store the server but do not connect at startup.",
    ),
    timeout: float = typer.Option(
        30.0,
        "--timeout",
        help="Tool call timeout in seconds.",
    ),
    risk: str | None = typer.Option(
        None,
        "--risk",
        help="Approval override: read, write, or destructive.",
    ),
) -> None:
    """Add an MCP server configuration."""
    try:
        transport_type = parse_transport(transport)
    except ValueError as exc:
        allowed = ", ".join(item.value for item in TransportType)
        _print_error(f"unknown transport '{transport}'. Available: {allowed}")
        raise typer.Exit(code=1) from exc

    try:
        env_values = _parse_pairs(env, label="--env")
        header_values = _parse_pairs(header, label="--header")
        risk_level = RiskLevel(risk.strip().lower()) if risk is not None else None
    except ValueError as exc:
        _print_error(str(exc))
        raise typer.Exit(code=1) from exc

    try:
        config = McpServerConfig(
            name=name,
            transport=transport_type,
            command=command,
            args=args or [],
            url=url,
            env=env_values,
            headers=header_values,
            enabled=not disabled,
            timeout_seconds=timeout,
            risk_level=risk_level,
        )
    except ValidationError as exc:
        _print_error(_format_validation_error(exc))
        raise typer.Exit(code=1) from exc

    try:
        store = _store()
        store.add(config)
    except McpConfigError as exc:
        _print_error(str(exc))
        raise typer.Exit(code=1) from exc

    typer.echo(
        f"Added MCP server '{config.name}' ({config.transport.value}) to {store.path}."
    )


def remove_server(
    name: str = typer.Argument(..., help="Server name to remove."),
) -> None:
    """Remove an MCP server configuration."""
    try:
        store = _store()
        removed = store.remove(name)
    except McpConfigError as exc:
        _print_error(str(exc))
        raise typer.Exit(code=1) from exc
    typer.echo(f"Removed MCP server '{removed.name}'.")


def test_server(
    name: str = typer.Argument(..., help="Server name to probe."),
) -> None:
    """Connect to one MCP server and list its tools."""
    try:
        config = _store().get(name)
    except McpConfigError as exc:
        _print_error(str(exc))
        raise typer.Exit(code=1) from exc

    settings = Settings()
    typer.echo(f"Connecting to '{config.name}' via {config.transport.value}...")
    try:
        tools = asyncio.run(
            _probe_server(
                config,
                startup_timeout=settings.mcp_startup_timeout_seconds,
                max_output_bytes=settings.mcp_max_output_bytes,
            )
        )
    except Exception as exc:
        _print_error(f"could not connect to '{config.name}': {exc}")
        raise typer.Exit(code=1) from exc

    if not tools:
        typer.echo("Connected; the server exposes no tools.")
        return
    typer.echo(f"Connected; {len(tools)} tool(s):")
    for definition in tools:
        typer.echo(f"- {sanitize_text(definition.name, limit=120)}")


async def _probe_server(
    config: McpServerConfig,
    *,
    startup_timeout: float,
    max_output_bytes: int,
) -> list[McpToolDefinition]:
    client = McpClient(
        startup_timeout_seconds=startup_timeout,
        max_output_bytes=max_output_bytes,
    )
    try:
        await client.connect(config)
        return await client.list_tools()
    finally:
        await client.disconnect()


__all__ = ["add_server", "list_servers", "remove_server", "test_server"]
