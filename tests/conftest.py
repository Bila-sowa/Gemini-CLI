"""Root conftest — shared fixtures and environment overrides."""

from __future__ import annotations

from collections.abc import Iterator

import pytest

# A developer's local ``.env`` must never influence the test suite. Each value
# below mirrors the built-in defaults so explicit environment variables take
# precedence over the file for the whole session of a test.
_DEFAULT_ENV = {
    "GEMINI_API_KEY": "",
    "GEMINI_BASE_URL": "",
    "GEMINI_MODEL": "gemini-3.8-flash",
    "GEMINI_REQUEST_TIMEOUT_MS": "60000",
    "GEMINI_RETRY_ATTEMPTS": "3",
    "GEMINI_MAX_OUTPUT_TOKENS": "8192",
    "GEMINI_MAX_HISTORY_TURNS": "20",
    "GEMINI_MAX_INPUT_CHARS": "32000",
    "GEMINI_MCP_ENABLED": "true",
    "GEMINI_MCP_CALL_TIMEOUT_SECONDS": "30",
    "GEMINI_MCP_STARTUP_TIMEOUT_SECONDS": "10",
    "GEMINI_MCP_MAX_OUTPUT_BYTES": "524288",
    "GEMINI_MCP_MAX_TOOLS_PER_SERVER": "200",
    "GEMINI_ROLE": "basic",
    "GEMINI_STATS_ENABLED": "true",
    "GEMINI_THEME": "dark",
    "GEMINI_THINKING_LEVEL": "auto",
    "GEMINI_TELEMETRY_ENABLED": "false",
}


@pytest.fixture(autouse=True)
def _isolate_env(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    """Prevent tests from using real credentials or local config."""
    for name, value in _DEFAULT_ENV.items():
        monkeypatch.setenv(name, value)
    # A developer's global MCP configuration must never start real servers in
    # unit tests.
    mcp_dir = tmp_path_factory.mktemp("mcp-config")
    monkeypatch.setenv("GEMINI_MCP_CONFIG_PATH", str(mcp_dir / "mcp.toml"))


@pytest.fixture(autouse=True)
def _reset_endpoint_catalog() -> Iterator[None]:
    """Keep the endpoint catalog from leaking between tests."""
    from gemini_cli.llm.models import clear_endpoint_catalog

    clear_endpoint_catalog()
    yield
    clear_endpoint_catalog()
