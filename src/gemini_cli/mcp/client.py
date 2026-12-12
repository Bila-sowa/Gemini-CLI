"""MCP client lifecycle over stdio, SSE, and Streamable HTTP transports.

The client owns one connection to one configured server. It translates the
provider SDK's protocol objects into application-level domain types and maps
tool results into :class:`~gemini_cli.tools.base.ToolResult`, so the agent loop
never sees an MCP SDK type.

All calls are bounded: startup, tool discovery, and tool execution have
timeouts, and a timed-out call closes the connection because the server's state
is no longer known to be usable.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
from collections.abc import AsyncIterator, Callable
from contextlib import (
    AbstractAsyncContextManager,
    AsyncExitStack,
    asynccontextmanager,
    suppress,
)
from typing import Any, TextIO, cast

from mcp import ClientSession
from mcp.client.sse import sse_client
from mcp.client.stdio import StdioServerParameters, stdio_client
from mcp.client.streamable_http import streamable_http_client
from mcp.shared._httpx_utils import create_mcp_http_client
from mcp.shared.exceptions import MCPError
from mcp.types import (
    REQUEST_TIMEOUT,
    AudioContent,
    BlobResourceContents,
    CallToolResult,
    EmbeddedResource,
    ImageContent,
    Implementation,
    PaginatedRequestParams,
    ResourceLink,
    TextContent,
    TextResourceContents,
)

from gemini_cli import __version__
from gemini_cli.config.defaults import DEFAULT_MCP_MAX_OUTPUT_BYTES
from gemini_cli.mcp.server_config import (
    McpServerConfig,
    McpToolDefinition,
    TransportType,
)
from gemini_cli.tools.base import ToolResult

logger = logging.getLogger(__name__)

MAX_ERROR_DETAIL_CHARS = 300
MAX_STDERR_LINE_CHARS = 1_000
_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")
TransportStreams = tuple[Any, Any]
TransportFactory = Callable[
    [McpServerConfig],
    AbstractAsyncContextManager[TransportStreams],
]


class McpConnectionError(RuntimeError):
    """Raised when an MCP server cannot be started or is not connected."""


class McpProtocolError(RuntimeError):
    """Raised when an MCP server violates the expected protocol surface."""


class _StderrCapture:
    """Capture MCP server stderr through an OS pipe.

    Popen requires a real file descriptor for the child's stderr, so a plain
    logging handler cannot be passed directly. A pipe keeps the server's output
    out of the terminal UI while still forwarding it to the application logger.
    The server's stderr is untrusted; records pass through the normal redacting
    filter.
    """

    def __init__(self, server_name: str) -> None:
        self._server_name = server_name
        read_fd, write_fd = os.pipe()
        self._reader_fd = read_fd
        self._writer = os.fdopen(write_fd, "w", encoding="utf-8", errors="replace")
        self._task = asyncio.create_task(self._consume())

    def fileno(self) -> int:
        return self._writer.fileno()

    async def close(self) -> None:
        with suppress(OSError):
            self._writer.close()
        try:
            await asyncio.wait_for(self._task, timeout=1.0)
        except TimeoutError:
            self._task.cancel()
            with suppress(asyncio.CancelledError):
                await self._task
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.debug(
                "Could not finish reading stderr from MCP server %s: %s",
                self._server_name,
                exc,
            )

    async def _consume(self) -> None:
        loop = asyncio.get_running_loop()
        try:
            with os.fdopen(
                self._reader_fd,
                "r",
                encoding="utf-8",
                errors="replace",
            ) as reader:
                while True:
                    line = await loop.run_in_executor(None, reader.readline)
                    if not line:
                        return
                    self._emit(line)
        except (OSError, ValueError):
            return

    def _emit(self, line: str) -> None:
        stripped = line.rstrip()
        if not stripped:
            return
        if len(stripped) > MAX_STDERR_LINE_CHARS:
            stripped = f"{stripped[: MAX_STDERR_LINE_CHARS - 3]}..."
        logger.debug("MCP server %s stderr: %s", self._server_name, stripped)


def _safe_detail(exc: BaseException) -> str:
    detail = _CONTROL_CHARS.sub("", str(exc)).strip() or type(exc).__name__
    if len(detail) > MAX_ERROR_DETAIL_CHARS:
        return f"{detail[: MAX_ERROR_DETAIL_CHARS - 3]}..."
    return detail


def _truncate_output(text: str, max_bytes: int) -> tuple[str, bool]:
    """Return *text* limited to *max_bytes* of UTF-8 without splitting a code point."""
    encoded = text.encode("utf-8")
    if len(encoded) <= max_bytes:
        return text, False
    truncated = encoded[:max_bytes].decode("utf-8", errors="ignore")
    marker = f"\n\n[output truncated at {max_bytes} bytes]"
    return truncated + marker, True


def _content_to_text(content: Any) -> str:
    """Render one MCP content block without embedding binary payloads."""
    if isinstance(content, TextContent):
        return content.text
    if isinstance(content, ImageContent):
        return f"[image: {content.mime_type}, {len(content.data)} base64 characters]"
    if isinstance(content, AudioContent):
        return f"[audio: {content.mime_type}, {len(content.data)} base64 characters]"
    if isinstance(content, ResourceLink):
        return f"[resource link: {content.uri}]"
    if isinstance(content, EmbeddedResource):
        resource = content.resource
        if isinstance(resource, TextResourceContents):
            return resource.text
        if isinstance(resource, BlobResourceContents):
            mime = resource.mime_type or "application/octet-stream"
            return (
                f"[embedded resource: {resource.uri}, {mime}, "
                f"{len(resource.blob)} base64 characters]"
            )
    return f"[unsupported MCP content: {type(content).__name__}]"


class McpClient:
    """A single MCP server connection."""

    def __init__(
        self,
        *,
        startup_timeout_seconds: float = 10.0,
        max_output_bytes: int = DEFAULT_MCP_MAX_OUTPUT_BYTES,
        transport_factory: TransportFactory | None = None,
    ) -> None:
        self._startup_timeout = startup_timeout_seconds
        self._max_output_bytes = max_output_bytes
        self._transport_factory = transport_factory
        self._config: McpServerConfig | None = None
        self._stack: AsyncExitStack | None = None
        self._session: ClientSession | None = None

    @property
    def server_name(self) -> str:
        """Name of the connected server, or an empty string before connect."""
        return self._config.name if self._config is not None else ""

    @property
    def is_connected(self) -> bool:
        """Whether the client currently holds an initialized session."""
        return self._session is not None

    async def connect(self, config: McpServerConfig) -> None:
        """Start the configured server and complete the MCP handshake."""
        if self._session is not None:
            msg = f"MCP client for '{config.name}' is already connected."
            raise McpConnectionError(msg)

        self._config = config
        stack = AsyncExitStack()
        try:
            async with asyncio.timeout(self._startup_timeout):
                self._stack = stack
                streams = await stack.enter_async_context(
                    self._transport_context(config)
                )
                session = ClientSession(
                    streams[0],
                    streams[1],
                    read_timeout_seconds=config.timeout_seconds,
                    client_info=Implementation(
                        name="gemini-cli-py",
                        version=__version__,
                    ),
                )
                await stack.enter_async_context(session)
                await session.initialize()
                self._session = session
        except TimeoutError as exc:
            await self._close_stack(stack)
            self._stack = None
            self._config = None
            msg = (
                f"MCP server '{config.name}' did not start within "
                f"{self._startup_timeout:g} seconds."
            )
            raise McpConnectionError(msg) from exc
        except asyncio.CancelledError:
            await self._close_stack(stack)
            self._stack = None
            self._config = None
            raise
        except Exception as exc:
            await self._close_stack(stack)
            self._stack = None
            self._config = None
            msg = (
                f"Could not connect to MCP server '{config.name}': {_safe_detail(exc)}"
            )
            raise McpConnectionError(msg) from exc

    async def disconnect(self) -> None:
        """Close the session and the underlying transport, if open."""
        stack = self._stack
        self._stack = None
        self._session = None
        self._config = None
        if stack is not None:
            await self._close_stack(stack)

    async def list_tools(self) -> list[McpToolDefinition]:
        """Return every tool exposed by the server, following pagination."""
        session = self._require_session()
        tools: list[McpToolDefinition] = []
        cursor: str | None = None

        try:
            while True:
                params = PaginatedRequestParams(cursor=cursor) if cursor else None
                result = await session.list_tools(params=params)
                for tool in result.tools:
                    annotation = tool.annotations
                    tools.append(
                        McpToolDefinition(
                            name=tool.name,
                            description=tool.description or "",
                            input_schema=tool.input_schema,
                            read_only_hint=(
                                annotation.read_only_hint
                                if annotation is not None
                                else None
                            ),
                            destructive_hint=(
                                annotation.destructive_hint
                                if annotation is not None
                                else None
                            ),
                        )
                    )
                cursor = result.next_cursor
                if not cursor:
                    break
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            msg = (
                f"MCP server '{self.server_name}' could not list tools: "
                f"{_safe_detail(exc)}"
            )
            raise McpProtocolError(msg) from exc

        return tools

    async def call_tool(
        self,
        name: str,
        arguments: dict[str, Any],
    ) -> ToolResult:
        """Invoke one server tool and map its response to a ``ToolResult``."""
        session = self._require_session()
        config = self._config
        if config is None:
            msg = "MCP client is not connected."
            raise McpConnectionError(msg)

        try:
            result = await asyncio.wait_for(
                session.call_tool(name, arguments),
                timeout=config.timeout_seconds,
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            is_timeout = isinstance(exc, TimeoutError) or (
                isinstance(exc, MCPError) and exc.error.code == REQUEST_TIMEOUT
            )
            if is_timeout:
                logger.warning(
                    "MCP tool %s on server %s timed out after %ss; "
                    "closing the connection.",
                    name,
                    config.name,
                    config.timeout_seconds,
                )
                await self.disconnect()
                return ToolResult(
                    success=False,
                    output="",
                    error=(
                        f"MCP tool '{name}' timed out after "
                        f"{config.timeout_seconds:g} seconds."
                    ),
                    metadata={"server": config.name, "tool": name, "timeout": True},
                )
            logger.warning(
                "MCP tool %s on server %s failed (%s).",
                name,
                config.name,
                type(exc).__name__,
            )
            return ToolResult(
                success=False,
                output="",
                error=(f"MCP tool '{name}' failed: {_safe_detail(exc)}"),
                metadata={"server": config.name, "tool": name},
            )

        if not isinstance(result, CallToolResult):
            return ToolResult(
                success=False,
                output="",
                error=(
                    f"MCP tool '{name}' returned an unexpected result type "
                    f"({type(result).__name__})."
                ),
                metadata={"server": config.name, "tool": name},
            )

        parts = [_content_to_text(content) for content in result.content]
        text = "\n".join(part for part in parts if part)
        if not text and result.structured_content is not None:
            try:
                text = json.dumps(
                    result.structured_content,
                    ensure_ascii=False,
                    sort_keys=True,
                )
            except (TypeError, ValueError):
                text = str(result.structured_content)

        text, truncated = _truncate_output(text, self._max_output_bytes)
        metadata: dict[str, Any] = {
            "server": config.name,
            "tool": name,
            "content_types": [type(content).__name__ for content in result.content],
            "truncated": truncated,
        }
        if result.structured_content is not None:
            metadata["structured_content"] = True

        if result.is_error:
            error_text = text or f"MCP tool '{name}' returned an error."
            return ToolResult(
                success=False,
                output=text,
                error=error_text,
                metadata=metadata,
            )

        return ToolResult(success=True, output=text, metadata=metadata)

    def _require_session(self) -> ClientSession:
        if self._session is None:
            msg = "MCP client is not connected."
            raise McpConnectionError(msg)
        return self._session

    def _transport_context(
        self,
        config: McpServerConfig,
    ) -> AbstractAsyncContextManager[TransportStreams]:
        if self._transport_factory is not None:
            return self._transport_factory(config)
        return self._default_transport(config)

    @asynccontextmanager
    async def _default_transport(
        self,
        config: McpServerConfig,
    ) -> AsyncIterator[TransportStreams]:
        if config.transport is TransportType.STDIO:
            if not config.command:
                msg = f"MCP server '{config.name}' has no stdio command."
                raise McpConnectionError(msg)
            params = StdioServerParameters(
                command=config.command,
                args=config.args,
                env=config.env or None,
            )
            stderr = _StderrCapture(config.name)
            try:
                async with stdio_client(
                    params,
                    errlog=cast(TextIO, stderr),
                ) as streams:
                    yield streams
            finally:
                await stderr.close()
            return

        if not config.url:
            msg = f"MCP server '{config.name}' has no remote URL."
            raise McpConnectionError(msg)
        if config.transport is TransportType.SSE:
            async with sse_client(
                config.url,
                headers=config.headers or None,
                timeout=self._startup_timeout,
            ) as streams:
                yield streams
            return

        http_client = create_mcp_http_client(headers=config.headers or None)
        async with (
            http_client,
            streamable_http_client(
                config.url,
                http_client=http_client,
            ) as streams,
        ):
            yield streams

    @staticmethod
    async def _close_stack(stack: AsyncExitStack) -> None:
        try:
            await stack.aclose()
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning("Error while closing MCP connection: %s", exc)


__all__ = [
    "McpClient",
    "McpConnectionError",
    "McpProtocolError",
    "TransportFactory",
]
