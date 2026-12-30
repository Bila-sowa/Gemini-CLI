"""Tests for built-in configuration defaults."""

from __future__ import annotations

import pytest

from gemini_cli.config.defaults import (
    AUTO_THINKING_LEVEL,
    AVAILABLE_ROLES,
    AVAILABLE_THEMES,
    AVAILABLE_THINKING_LEVELS,
    DEFAULT_ALLOWED_EXTENSIONS,
    DEFAULT_MAX_AGENT_ITERATIONS,
    DEFAULT_MAX_FILE_SIZE_BYTES,
    DEFAULT_MAX_HISTORY_TURNS,
    DEFAULT_MAX_INPUT_CHARS,
    DEFAULT_MAX_OUTPUT_TOKENS,
    DEFAULT_MCP_CALL_TIMEOUT_SECONDS,
    DEFAULT_MCP_ENABLED,
    DEFAULT_MCP_MAX_OUTPUT_BYTES,
    DEFAULT_MCP_MAX_TOOLS_PER_SERVER,
    DEFAULT_MCP_STARTUP_TIMEOUT_SECONDS,
    DEFAULT_MODEL,
    DEFAULT_REQUEST_TIMEOUT_MS,
    DEFAULT_RETRY_ATTEMPTS,
    DEFAULT_ROLE,
    DEFAULT_SHELL_MAX_OUTPUT_BYTES,
    DEFAULT_SHELL_TIMEOUT_SECONDS,
    DEFAULT_STATS_ENABLED,
    DEFAULT_TELEMETRY_ENABLED,
    DEFAULT_THEME_NAME,
    DEFAULT_THINKING_LEVEL,
    GLOBAL_CONFIG_DIR_NAME,
    GLOBAL_CONFIG_FILE_NAME,
    GLOBAL_MCP_CONFIG_FILE_NAME,
    PROJECT_CONFIG_FILE_NAME,
    PROJECT_INSTRUCTION_FILES,
)


def test_default_model_is_non_empty() -> None:
    """The default model must be a non-empty string."""
    assert isinstance(DEFAULT_MODEL, str)
    assert DEFAULT_MODEL


@pytest.mark.parametrize(
    "value",
    [
        DEFAULT_REQUEST_TIMEOUT_MS,
        DEFAULT_MAX_HISTORY_TURNS,
        DEFAULT_MAX_INPUT_CHARS,
        DEFAULT_MAX_AGENT_ITERATIONS,
        DEFAULT_MAX_OUTPUT_TOKENS,
        DEFAULT_MAX_FILE_SIZE_BYTES,
        DEFAULT_MCP_CALL_TIMEOUT_SECONDS,
        DEFAULT_MCP_MAX_OUTPUT_BYTES,
        DEFAULT_MCP_MAX_TOOLS_PER_SERVER,
        DEFAULT_MCP_STARTUP_TIMEOUT_SECONDS,
        DEFAULT_SHELL_TIMEOUT_SECONDS,
        DEFAULT_SHELL_MAX_OUTPUT_BYTES,
    ],
)
def test_positive_numeric_defaults(value: int) -> None:
    """Limits and timeouts must be strictly positive."""
    assert value > 0


def test_retry_attempts_is_bounded() -> None:
    """Retry attempts must match the range accepted by the settings model."""
    assert 0 <= DEFAULT_RETRY_ATTEMPTS <= 10


def test_shell_timeout_allows_long_running_tests() -> None:
    """The default shell timeout gives coding and test commands five minutes."""
    assert DEFAULT_SHELL_TIMEOUT_SECONDS == 300


def test_allowed_extensions_are_normalized() -> None:
    """Extensions must be unique, lowercase, and dot-prefixed."""
    assert isinstance(DEFAULT_ALLOWED_EXTENSIONS, tuple)
    assert DEFAULT_ALLOWED_EXTENSIONS
    assert len(set(DEFAULT_ALLOWED_EXTENSIONS)) == len(DEFAULT_ALLOWED_EXTENSIONS)

    for extension in DEFAULT_ALLOWED_EXTENSIONS:
        assert extension == extension.lower()
        assert extension == extension.strip()
        assert extension.startswith(".")

    assert {".py", ".md", ".json"} <= set(DEFAULT_ALLOWED_EXTENSIONS)


def test_roles_are_valid() -> None:
    """Roles must be unique, lowercase, and include the default role."""
    assert isinstance(AVAILABLE_ROLES, tuple)
    assert AVAILABLE_ROLES
    assert len(set(AVAILABLE_ROLES)) == len(AVAILABLE_ROLES)
    assert all(role == role.lower() for role in AVAILABLE_ROLES)
    assert DEFAULT_ROLE in AVAILABLE_ROLES


def test_thinking_levels_are_valid() -> None:
    """Thinking levels are unique, lowercase, and include the default."""
    assert isinstance(AVAILABLE_THINKING_LEVELS, tuple)
    assert AVAILABLE_THINKING_LEVELS
    assert len(set(AVAILABLE_THINKING_LEVELS)) == len(AVAILABLE_THINKING_LEVELS)
    assert all(level == level.lower() for level in AVAILABLE_THINKING_LEVELS)
    assert AUTO_THINKING_LEVEL in AVAILABLE_THINKING_LEVELS
    assert DEFAULT_THINKING_LEVEL == AUTO_THINKING_LEVEL


def test_themes_are_valid() -> None:
    """Themes must be unique, lowercase, and include the default theme."""
    assert isinstance(AVAILABLE_THEMES, tuple)
    assert AVAILABLE_THEMES
    assert len(set(AVAILABLE_THEMES)) == len(AVAILABLE_THEMES)
    assert all(theme == theme.lower() for theme in AVAILABLE_THEMES)
    assert DEFAULT_THEME_NAME in AVAILABLE_THEMES


def test_instruction_files_are_declared() -> None:
    """Project instruction discovery must include the documented files."""
    assert isinstance(PROJECT_INSTRUCTION_FILES, tuple)
    assert "GEMINI.md" in PROJECT_INSTRUCTION_FILES
    assert "AGENTS.md" in PROJECT_INSTRUCTION_FILES
    assert "AGENT.md" in PROJECT_INSTRUCTION_FILES
    assert all(name.endswith(".md") for name in PROJECT_INSTRUCTION_FILES)


def test_statistics_are_enabled_by_default() -> None:
    """The status bar and statistics line stay visible until toggled off."""
    assert DEFAULT_STATS_ENABLED is True


def test_telemetry_is_disabled_by_default() -> None:
    """Telemetry must be opt-in."""
    assert DEFAULT_TELEMETRY_ENABLED is False


def test_mcp_is_enabled_by_default() -> None:
    """MCP starts automatically when the user has configured servers."""
    assert DEFAULT_MCP_ENABLED is True


def test_config_file_names() -> None:
    """Configuration locations must use the documented names."""
    assert GLOBAL_CONFIG_DIR_NAME == ".gemini-cli"
    assert GLOBAL_CONFIG_FILE_NAME == "config.toml"
    assert GLOBAL_MCP_CONFIG_FILE_NAME == "mcp.toml"
    assert PROJECT_CONFIG_FILE_NAME == ".gemini-cli.toml"


def test_collections_are_immutable() -> None:
    """Module-level collections must not be mutable."""
    assert isinstance(DEFAULT_ALLOWED_EXTENSIONS, tuple)
    assert isinstance(PROJECT_INSTRUCTION_FILES, tuple)
    assert isinstance(AVAILABLE_ROLES, tuple)
    assert isinstance(AVAILABLE_THEMES, tuple)
