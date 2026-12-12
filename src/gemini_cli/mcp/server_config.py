"""MCP server configuration models and persistent storage.

MCP server declarations are deliberately stored outside project configuration.
A ``stdio`` server is an arbitrary command, so a project checkout must not be
able to add one silently. The default location is the user-owned
``~/.gemini-cli/mcp.toml``; tests and advanced callers can inject another path.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
import tomllib
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

from gemini_cli.config.defaults import (
    GLOBAL_CONFIG_DIR_NAME,
    GLOBAL_MCP_CONFIG_FILE_NAME,
)
from gemini_cli.tools.base import RiskLevel

SERVER_NAME_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,31}$")
ENV_KEY_PATTERN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
HEADER_NAME_PATTERN = re.compile(r"^[!#$%&'*+\-.^_`|~0-9A-Za-z]+$")
MAX_DESCRIPTION_CHARS = 2_000


class McpConfigError(RuntimeError):
    """Raised when MCP configuration cannot be loaded or persisted safely."""


class TransportType(StrEnum):
    """Transports supported by the MCP integration."""

    STDIO = "stdio"
    SSE = "sse"
    STREAMABLE_HTTP = "streamable-http"


_TRANSPORT_ALIASES = {
    "http": TransportType.STREAMABLE_HTTP,
    "streamable-http": TransportType.STREAMABLE_HTTP,
    "streamable_http": TransportType.STREAMABLE_HTTP,
    "streamablehttp": TransportType.STREAMABLE_HTTP,
}


def parse_transport(value: str) -> TransportType:
    """Parse a transport name, accepting common Streamable HTTP aliases."""
    normalized = value.strip().lower()
    alias = _TRANSPORT_ALIASES.get(normalized)
    if alias is not None:
        return alias
    return TransportType(normalized)


@dataclass(frozen=True)
class McpToolDefinition:
    """Provider-neutral description of one tool exposed by an MCP server.

    The adapter uses the hint values to classify the tool for the approval
    layer. Unknown or unannotated tools are conservatively treated as writes.
    """

    name: str
    description: str
    input_schema: dict[str, Any]
    read_only_hint: bool | None = None
    destructive_hint: bool | None = None


def _contains_control_characters(value: str) -> bool:
    """Return whether *value* contains C0 or DEL control characters."""
    return any(ord(character) < 0x20 or ord(character) == 0x7F for character in value)


def _format_validation_error(exc: ValidationError) -> str:
    """Describe validation failures without echoing rejected secret values."""
    parts: list[str] = []
    for error in exc.errors(include_url=False, include_input=False):
        location = ".".join(str(part) for part in error.get("loc", ()))
        message = error.get("msg", "invalid value")
        parts.append(f"{location}: {message}" if location else message)
    return "; ".join(parts) or "invalid configuration"


class McpServerConfig(BaseModel):
    """One validated MCP server declaration."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(description="Stable server name used for tool prefixes.")
    transport: TransportType
    command: str | None = Field(
        default=None,
        description="Executable for a stdio server. Never run through a shell.",
    )
    args: list[str] = Field(
        default_factory=list,
        description="Arguments passed directly to the stdio executable.",
    )
    url: str | None = Field(
        default=None,
        description="Remote MCP endpoint URL. HTTP(S) only.",
    )
    env: dict[str, str] = Field(
        default_factory=dict,
        description="Extra environment variables for a stdio server.",
    )
    headers: dict[str, str] = Field(
        default_factory=dict,
        description="Extra HTTP headers for a remote transport.",
    )
    enabled: bool = Field(default=True)
    timeout_seconds: float = Field(default=30.0, gt=0, le=600)
    risk_level: RiskLevel | None = Field(
        default=None,
        description="Optional approval override for every tool on this server.",
    )

    @field_validator("transport", mode="before")
    @classmethod
    def normalize_transport(cls, value: object) -> object:
        if isinstance(value, str):
            return parse_transport(value)
        return value

    @field_validator("name")
    @classmethod
    def validate_name(cls, value: str) -> str:
        normalized = value.strip()
        if SERVER_NAME_PATTERN.fullmatch(normalized) is None:
            msg = (
                "Server names must start with a letter or digit and contain "
                "only letters, digits, underscores, or dashes (maximum 32 "
                "characters)."
            )
            raise ValueError(msg)
        return normalized

    @field_validator("command")
    @classmethod
    def validate_command(cls, value: str | None) -> str | None:
        if value is None:
            return None
        normalized = value.strip()
        if not normalized:
            msg = "A stdio server command must not be empty."
            raise ValueError(msg)
        if _contains_control_characters(normalized):
            msg = "A stdio server command must not contain control characters."
            raise ValueError(msg)
        return normalized

    @field_validator("args")
    @classmethod
    def validate_args(cls, values: list[str]) -> list[str]:
        for value in values:
            if _contains_control_characters(value):
                msg = "Server arguments must not contain control characters."
                raise ValueError(msg)
        return values

    @field_validator("url")
    @classmethod
    def validate_url(cls, value: str | None) -> str | None:
        if value is None:
            return None
        normalized = value.strip()
        if not normalized:
            msg = "A remote MCP server URL must not be empty."
            raise ValueError(msg)
        if _contains_control_characters(normalized):
            msg = "MCP remote URLs must not contain control characters."
            raise ValueError(msg)

        parts = urlsplit(normalized)
        if parts.scheme not in {"http", "https"}:
            msg = "MCP remote URLs must start with http:// or https://."
            raise ValueError(msg)
        if not parts.hostname:
            msg = "MCP remote URLs must include a host."
            raise ValueError(msg)
        if parts.username or parts.password:
            msg = "MCP remote URLs must not contain embedded credentials."
            raise ValueError(msg)
        if parts.fragment:
            msg = "MCP remote URLs must not contain a fragment."
            raise ValueError(msg)
        return normalized

    @field_validator("env")
    @classmethod
    def validate_env(cls, values: dict[str, str]) -> dict[str, str]:
        for key, value in values.items():
            if ENV_KEY_PATTERN.fullmatch(key) is None:
                msg = (
                    f"Invalid environment variable name {key!r}. Names must "
                    "start with a letter or underscore and contain only "
                    "letters, digits, and underscores."
                )
                raise ValueError(msg)
            if _contains_control_characters(value):
                msg = f"Environment variable {key} must not contain control characters."
                raise ValueError(msg)
        return values

    @field_validator("headers")
    @classmethod
    def validate_headers(cls, values: dict[str, str]) -> dict[str, str]:
        for key, value in values.items():
            if HEADER_NAME_PATTERN.fullmatch(key) is None:
                msg = f"Invalid HTTP header name {key!r}."
                raise ValueError(msg)
            if _contains_control_characters(value):
                msg = f"HTTP header {key} must not contain control characters."
                raise ValueError(msg)
        return values

    @model_validator(mode="after")
    def validate_transport_fields(self) -> McpServerConfig:
        if self.transport is TransportType.STDIO:
            if not self.command:
                msg = "A stdio server requires a command."
                raise ValueError(msg)
            if self.url is not None:
                msg = "A stdio server must not define a URL."
                raise ValueError(msg)
            if self.headers:
                msg = "A stdio server must not define HTTP headers."
                raise ValueError(msg)
            return self

        label = (
            "Streamable HTTP"
            if self.transport is TransportType.STREAMABLE_HTTP
            else "SSE"
        )
        if self.url is None:
            msg = f"A {label} server requires a URL."
            raise ValueError(msg)
        if self.command is not None:
            msg = f"A {label} server must not define a command."
            raise ValueError(msg)
        if self.args:
            msg = f"A {label} server must not define command arguments."
            raise ValueError(msg)
        if self.env:
            msg = f"A {label} server must not define stdio environment variables."
            raise ValueError(msg)
        return self

    def tool_risk(self, definition: McpToolDefinition) -> RiskLevel:
        """Return the approval class for one tool on this server.

        A server-level override wins. Otherwise, MCP annotations are honored:
        ``readOnlyHint`` marks a read, ``destructiveHint`` marks a destructive
        action, and unannotated tools default to a write so approval is still
        required in interactive sessions.
        """
        if self.risk_level is not None:
            return self.risk_level
        if definition.destructive_hint:
            return RiskLevel.DESTRUCTIVE
        if definition.read_only_hint:
            return RiskLevel.READ
        return RiskLevel.WRITE


def default_mcp_config_path() -> Path:
    """Return the user-level MCP configuration path."""
    try:
        home = Path.home()
    except RuntimeError as exc:
        msg = "Cannot determine the home directory for MCP configuration."
        raise McpConfigError(msg) from exc
    return home / GLOBAL_CONFIG_DIR_NAME / GLOBAL_MCP_CONFIG_FILE_NAME


def _toml_string(value: str) -> str:
    return json.dumps(value, ensure_ascii=False)


def _toml_array(values: list[str]) -> str:
    return "[" + ", ".join(_toml_string(value) for value in values) + "]"


def _toml_inline_table(values: dict[str, str]) -> str:
    items = ", ".join(f"{key} = {_toml_string(value)}" for key, value in values.items())
    return "{ " + items + " }"


def _render_server(config: McpServerConfig) -> str:
    lines = [
        "[[servers]]",
        f"name = {_toml_string(config.name)}",
        f"transport = {_toml_string(config.transport.value)}",
    ]
    if config.command is not None:
        lines.append(f"command = {_toml_string(config.command)}")
    if config.args:
        lines.append(f"args = {_toml_array(config.args)}")
    if config.url is not None:
        lines.append(f"url = {_toml_string(config.url)}")
    if config.env:
        lines.append(f"env = {_toml_inline_table(config.env)}")
    if config.headers:
        lines.append(f"headers = {_toml_inline_table(config.headers)}")
    lines.append(f"enabled = {'true' if config.enabled else 'false'}")
    lines.append(f"timeout_seconds = {config.timeout_seconds!r}")
    if config.risk_level is not None:
        lines.append(f"risk_level = {_toml_string(config.risk_level.value)}")
    return "\n".join(lines)


class McpConfigStore:
    """Read and atomically update the user-level MCP configuration file."""

    def __init__(self, path: Path | None = None) -> None:
        self._path = Path(path) if path is not None else default_mcp_config_path()

    @property
    def path(self) -> Path:
        """The configuration file this store reads and writes."""
        return self._path

    def load(self) -> list[McpServerConfig]:
        """Load and validate every configured server.

        A missing file means no configured servers. Invalid TOML or validation
        errors raise :class:`McpConfigError` without echoing secret values.
        """
        if not self._path.exists():
            return []
        if self._path.is_symlink():
            msg = f"Refusing to read MCP configuration through symlink {self._path}."
            raise McpConfigError(msg)
        if not self._path.is_file():
            msg = f"MCP configuration path is not a file: {self._path}."
            raise McpConfigError(msg)

        try:
            content = self._path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            msg = f"Could not read MCP configuration at {self._path}: {exc}"
            raise McpConfigError(msg) from exc

        try:
            document = tomllib.loads(content)
        except tomllib.TOMLDecodeError as exc:
            msg = f"Could not parse MCP configuration at {self._path}: {exc}"
            raise McpConfigError(msg) from exc

        raw_servers = document.get("servers", [])
        if not isinstance(raw_servers, list):
            msg = "The MCP configuration must contain a 'servers' array."
            raise McpConfigError(msg)

        configs: list[McpServerConfig] = []
        for index, raw in enumerate(raw_servers):
            if not isinstance(raw, dict):
                msg = f"MCP server entry {index} must be a table."
                raise McpConfigError(msg)
            try:
                configs.append(McpServerConfig.model_validate(raw))
            except ValidationError as exc:
                detail = _format_validation_error(exc)
                msg = f"Invalid MCP server entry {index}: {detail}"
                raise McpConfigError(msg) from exc

        self._ensure_unique(configs)
        return configs

    def save(self, configs: list[McpServerConfig]) -> None:
        """Replace the configuration file atomically with *configs*."""
        self._ensure_unique(configs)
        payload = "\n\n".join(_render_server(config) for config in configs)
        if payload:
            payload += "\n"

        target = self._path
        if target.is_symlink():
            msg = f"Refusing to write MCP configuration through symlink {target}."
            raise McpConfigError(msg)
        if target.exists() and not target.is_file():
            msg = f"Refusing to replace non-file path {target}."
            raise McpConfigError(msg)

        try:
            target.parent.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            msg = f"Could not create MCP configuration directory: {exc}"
            raise McpConfigError(msg) from exc

        descriptor, raw_name = tempfile.mkstemp(
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
        )
        temporary = Path(raw_name)
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            os.chmod(temporary, 0o600)
            os.replace(temporary, target)
        except OSError as exc:
            temporary.unlink(missing_ok=True)
            msg = f"Could not write MCP configuration at {target}: {exc}"
            raise McpConfigError(msg) from exc

    def add(self, config: McpServerConfig) -> McpServerConfig:
        """Append *config*, rejecting duplicate server names."""
        configs = self.load()
        if any(existing.name == config.name for existing in configs):
            msg = f"An MCP server named '{config.name}' already exists."
            raise McpConfigError(msg)
        configs.append(config)
        self.save(configs)
        return config

    def remove(self, name: str) -> McpServerConfig:
        """Remove the server named *name*."""
        configs = self.load()
        remaining: list[McpServerConfig] = []
        removed: McpServerConfig | None = None
        for config in configs:
            if config.name == name:
                removed = config
            else:
                remaining.append(config)
        if removed is None:
            msg = f"No MCP server named '{name}' is configured."
            raise McpConfigError(msg)
        self.save(remaining)
        return removed

    def get(self, name: str) -> McpServerConfig:
        """Return one configured server or raise :class:`McpConfigError`."""
        for config in self.load():
            if config.name == name:
                return config
        msg = f"No MCP server named '{name}' is configured."
        raise McpConfigError(msg)

    def enabled(self) -> list[McpServerConfig]:
        """Return enabled servers in declaration order."""
        return [config for config in self.load() if config.enabled]

    @staticmethod
    def _ensure_unique(configs: list[McpServerConfig]) -> None:
        seen: set[str] = set()
        for config in configs:
            if config.name in seen:
                msg = f"Duplicate MCP server name '{config.name}'."
                raise McpConfigError(msg)
            seen.add(config.name)


__all__ = [
    "McpConfigError",
    "McpConfigStore",
    "McpServerConfig",
    "McpToolDefinition",
    "TransportType",
    "default_mcp_config_path",
    "parse_transport",
]
