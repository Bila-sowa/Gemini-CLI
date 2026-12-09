"""Model Context Protocol integration."""

from gemini_cli.mcp.adapter import McpToolAdapter, sanitize_tool_name
from gemini_cli.mcp.client import (
    McpClient,
    McpConnectionError,
    McpProtocolError,
)
from gemini_cli.mcp.discovery import (
    McpDiscovery,
    McpRuntime,
    McpServerFailure,
)
from gemini_cli.mcp.server_config import (
    McpConfigError,
    McpConfigStore,
    McpServerConfig,
    McpToolDefinition,
    TransportType,
    default_mcp_config_path,
    parse_transport,
)

__all__ = [
    "McpClient",
    "McpConfigError",
    "McpConfigStore",
    "McpConnectionError",
    "McpDiscovery",
    "McpProtocolError",
    "McpRuntime",
    "McpServerConfig",
    "McpServerFailure",
    "McpToolAdapter",
    "McpToolDefinition",
    "TransportType",
    "default_mcp_config_path",
    "parse_transport",
    "sanitize_tool_name",
]
