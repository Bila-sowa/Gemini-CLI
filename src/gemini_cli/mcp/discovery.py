"""Discover MCP tools and register them in the local tool registry."""

from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import Callable
from dataclasses import dataclass, field

from gemini_cli.config.defaults import (
    DEFAULT_MCP_MAX_OUTPUT_BYTES,
    DEFAULT_MCP_MAX_TOOLS_PER_SERVER,
    DEFAULT_MCP_STARTUP_TIMEOUT_SECONDS,
)
from gemini_cli.mcp.adapter import McpToolAdapter, fit_tool_name, sanitize_tool_name
from gemini_cli.mcp.client import McpClient
from gemini_cli.mcp.server_config import McpServerConfig
from gemini_cli.tools.registry import (
    DuplicateToolError,
    InvalidToolError,
    ToolNotFoundError,
    ToolRegistry,
)

logger = logging.getLogger(__name__)

MAX_ERROR_DETAIL_CHARS = 300
MAX_NAME_ATTEMPTS = 100
_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")


@dataclass(frozen=True)
class McpServerFailure:
    """A server that could not be fully connected or registered."""

    server: str
    error: str


@dataclass
class McpRuntime:
    """Connected MCP clients owned by one CLI runtime."""

    clients: list[McpClient] = field(default_factory=list)
    registered_tools: list[str] = field(default_factory=list)
    failures: list[McpServerFailure] = field(default_factory=list)

    async def close(self) -> None:
        """Disconnect every client, even if an earlier close fails."""
        for client in reversed(self.clients):
            try:
                await client.disconnect()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning(
                    "Could not close MCP server %s: %s",
                    client.server_name or "<unknown>",
                    exc,
                )
        self.clients.clear()


def _safe_detail(exc: BaseException) -> str:
    detail = _CONTROL_CHARS.sub("", str(exc)).strip() or type(exc).__name__
    if len(detail) > MAX_ERROR_DETAIL_CHARS:
        detail = f"{detail[: MAX_ERROR_DETAIL_CHARS - 3]}..."
    return detail


class McpDiscovery:
    """Connect configured servers and add their tools to a registry."""

    def __init__(
        self,
        *,
        startup_timeout_seconds: float = DEFAULT_MCP_STARTUP_TIMEOUT_SECONDS,
        max_output_bytes: int = DEFAULT_MCP_MAX_OUTPUT_BYTES,
        max_tools_per_server: int = DEFAULT_MCP_MAX_TOOLS_PER_SERVER,
        client_factory: Callable[[], McpClient] | None = None,
    ) -> None:
        self._startup_timeout = startup_timeout_seconds
        self._max_output_bytes = max_output_bytes
        self._max_tools = max_tools_per_server
        self._client_factory = client_factory

    def _new_client(self) -> McpClient:
        if self._client_factory is not None:
            return self._client_factory()
        return McpClient(
            startup_timeout_seconds=self._startup_timeout,
            max_output_bytes=self._max_output_bytes,
        )

    async def discover_and_register(
        self,
        configs: list[McpServerConfig],
        registry: ToolRegistry,
    ) -> McpRuntime:
        """Connect each enabled server and register its tools.

        A failure in one server never aborts startup. Successfully connected
        clients stay alive in the returned :class:`McpRuntime` and are closed by
        the CLI runtime.
        """
        runtime = McpRuntime()

        for config in configs:
            if not config.enabled:
                logger.debug("Skipping disabled MCP server %s", config.name)
                continue

            client = self._new_client()
            try:
                await client.connect(config)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                message = _safe_detail(exc)
                logger.warning(
                    "MCP server %s could not be started: %s",
                    config.name,
                    message,
                )
                runtime.failures.append(
                    McpServerFailure(server=config.name, error=message)
                )
                continue

            try:
                tools = await client.list_tools()
            except asyncio.CancelledError:
                await client.disconnect()
                raise
            except Exception as exc:
                message = _safe_detail(exc)
                logger.warning(
                    "MCP server %s could not list tools: %s",
                    config.name,
                    message,
                )
                runtime.failures.append(
                    McpServerFailure(server=config.name, error=message)
                )
                await client.disconnect()
                continue

            if len(tools) > self._max_tools:
                logger.warning(
                    "MCP server %s advertised %d tools; only the first %d are "
                    "registered.",
                    config.name,
                    len(tools),
                    self._max_tools,
                )
                tools = tools[: self._max_tools]

            registered_for_server = 0
            for definition in tools:
                adapter = McpToolAdapter(definition, client, config)
                name = self._choose_name(
                    registry,
                    preferred=adapter.name,
                    server_name=config.name,
                )
                if name is None:
                    message = (
                        f"Could not find a free tool name for '{definition.name}'."
                    )
                    runtime.failures.append(
                        McpServerFailure(server=config.name, error=message)
                    )
                    logger.warning("%s", message)
                    continue

                adapter = McpToolAdapter(
                    definition,
                    client,
                    config,
                    name=name,
                )
                try:
                    registry.register(adapter)
                except (DuplicateToolError, InvalidToolError) as exc:
                    message = _safe_detail(exc)
                    runtime.failures.append(
                        McpServerFailure(server=config.name, error=message)
                    )
                    logger.warning(
                        "Could not register MCP tool %s from %s: %s",
                        definition.name,
                        config.name,
                        message,
                    )
                    continue

                runtime.registered_tools.append(name)
                registered_for_server += 1

            if registered_for_server:
                runtime.clients.append(client)
            else:
                await client.disconnect()

        return runtime

    @staticmethod
    def _choose_name(
        registry: ToolRegistry,
        *,
        preferred: str,
        server_name: str,
    ) -> str | None:
        if _name_available(registry, preferred):
            return preferred

        prefix = f"{sanitize_tool_name(server_name)}_"
        prefixed = fit_tool_name(preferred, prefix=prefix)
        if _name_available(registry, prefixed):
            return prefixed

        for attempt in range(2, MAX_NAME_ATTEMPTS + 1):
            candidate = fit_tool_name(
                preferred,
                prefix=prefix,
                suffix=f"_{attempt}",
            )
            if _name_available(registry, candidate):
                return candidate
        return None


def _name_available(registry: ToolRegistry, name: str) -> bool:
    try:
        registry.get(name)
    except ToolNotFoundError:
        return True
    return False


__all__ = [
    "McpDiscovery",
    "McpRuntime",
    "McpServerFailure",
]
