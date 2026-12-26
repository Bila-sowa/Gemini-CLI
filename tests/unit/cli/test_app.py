"""Tests for the CLI application entry point."""

from __future__ import annotations

import subprocess
import sys
import tomllib
from pathlib import Path

import pytest
from typer.testing import CliRunner

from gemini_cli import __version__
from gemini_cli.auth import AuthenticationError, CredentialStoreError
from gemini_cli.auth.api_key import ResolvedApiKey
from gemini_cli.cli.app import app
from gemini_cli.cli.runtime import build_runtime
from gemini_cli.cli.tui.repl import ConsoleApprovalCallback
from gemini_cli.config import Settings
from gemini_cli.llm import LLMError, UnknownModelError

runner = CliRunner()


@pytest.fixture(autouse=True)
def _isolate_keyring(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Keep login/status tests away from the real OS keyring provider slot."""
    stored_providers: list[str] = []
    monkeypatch.setattr(
        "gemini_cli.cli.commands.auth.store_provider",
        stored_providers.append,
    )
    monkeypatch.setattr(
        "gemini_cli.auth.api_key.load_provider_id",
        lambda: None,
    )
    return stored_providers


BUILTIN_TOOLS = {
    "code_search",
    "edit_file",
    "fetch_url",
    "find_files",
    "grep",
    "read_file",
    "run_command",
    "write_file",
}


def test_version_flag_prints_version() -> None:
    """``--version`` prints the package version and exits successfully."""
    result = runner.invoke(app, ["--version"])

    assert result.exit_code == 0
    assert result.stdout.strip() == f"v{__version__}"


def test_module_entry_point_prints_version() -> None:
    """``python -m gemini_cli --version`` works without extra setup."""
    result = subprocess.run(
        [sys.executable, "-m", "gemini_cli", "--version"],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0
    assert result.stdout.strip() == f"v{__version__}"


def test_help_lists_top_level_commands() -> None:
    result = runner.invoke(app, ["--help"])

    assert result.exit_code == 0
    for command in (
        "chat",
        "run",
        "login",
        "logout",
        "auth",
        "config",
        "mcp",
        "providers",
    ):
        assert command in result.stdout


def test_auth_help_lists_status() -> None:
    result = runner.invoke(app, ["auth", "--help"])

    assert result.exit_code == 0
    assert "status" in result.stdout


def test_config_help_lists_show_and_set() -> None:
    result = runner.invoke(app, ["config", "--help"])

    assert result.exit_code == 0
    assert "show" in result.stdout
    assert "set" in result.stdout


def test_unknown_command_fails() -> None:
    result = runner.invoke(app, ["does-not-exist"])

    assert result.exit_code != 0


def test_help_does_not_resolve_credentials(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[Settings] = []

    def fake_resolve(settings: Settings) -> ResolvedApiKey:
        calls.append(settings)
        raise AssertionError("credentials must not be resolved for --help")

    monkeypatch.setattr("gemini_cli.cli.runtime.resolve_api_key", fake_resolve)

    result = runner.invoke(app, ["--help"])

    assert result.exit_code == 0
    assert calls == []


def test_config_show_does_not_resolve_credentials(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[Settings] = []

    def fake_resolve(settings: Settings) -> ResolvedApiKey:
        calls.append(settings)
        raise AssertionError("credentials must not be resolved for config show")

    monkeypatch.setattr("gemini_cli.cli.runtime.resolve_api_key", fake_resolve)
    monkeypatch.chdir(tmp_path)

    result = runner.invoke(app, ["config", "show"])

    assert result.exit_code == 0
    assert calls == []


async def test_build_runtime_registers_builtin_tools(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        "gemini_cli.cli.runtime.resolve_api_key",
        lambda settings: ResolvedApiKey(key="test-key", source="environment"),
    )

    settings = Settings(_env_file=None, allowed_roots=[])
    runtime = await build_runtime(settings)
    try:
        assert {tool.name for tool in runtime.registry.list_tools()} == BUILTIN_TOOLS
        assert runtime.settings.allowed_roots == [tmp_path]
        assert runtime.system_prompt
        assert runtime.agent is not None
    finally:
        await runtime.close()


async def test_build_runtime_applies_model_and_role_overrides(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        "gemini_cli.cli.runtime.resolve_api_key",
        lambda settings: ResolvedApiKey(key="test-key", source="environment"),
    )

    settings = Settings(_env_file=None, allowed_roots=[tmp_path])
    runtime = await build_runtime(
        settings,
        model="gemini-2.5-pro",
        role="code",
        thinking="high",
    )
    try:
        assert runtime.settings.model == "gemini-2.5-pro"
        assert runtime.settings.role == "code"
        assert runtime.settings.thinking_level == "high"
        assert runtime.settings.allowed_roots == [tmp_path]
    finally:
        await runtime.close()


async def test_build_runtime_accepts_custom_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        "gemini_cli.cli.runtime.resolve_api_key",
        lambda settings: ResolvedApiKey(key="test-key", source="environment"),
    )

    settings = Settings(_env_file=None, allowed_roots=[tmp_path])

    runtime = await build_runtime(settings, model="gemini-does-not-exist")
    try:
        assert runtime.settings.model == "gemini-does-not-exist"
        assert runtime.context.max_tokens == 1_040_384
        assert runtime.context_window.budget_tokens == 1_040_384
    finally:
        await runtime.close()


async def test_build_runtime_rejects_invalid_model_name(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        "gemini_cli.cli.runtime.resolve_api_key",
        lambda settings: ResolvedApiKey(key="test-key", source="environment"),
    )

    settings = Settings(_env_file=None, allowed_roots=[tmp_path])

    with pytest.raises(UnknownModelError):
        await build_runtime(settings, model="  ")


def test_chat_wires_runtime_and_repl(monkeypatch: pytest.MonkeyPatch) -> None:
    closed: list[bool] = []
    called: list[object] = []
    captured: dict[str, object] = {}

    class FakeRuntime:
        async def close(self) -> None:
            closed.append(True)

    async def fake_build(
        settings: Settings,
        *,
        model: str | None = None,
        role: str | None = None,
        thinking: str | None = None,
        approval_callback: object = None,
    ) -> FakeRuntime:
        del settings
        captured["model"] = model
        captured["role"] = role
        captured["thinking"] = thinking
        captured["approval"] = approval_callback
        return FakeRuntime()

    async def fake_repl(runtime: object, **kwargs: object) -> None:
        called.append(runtime)
        captured["repl_approval"] = kwargs.get("approval_callback")

    monkeypatch.setattr(
        "gemini_cli.cli.commands.chat.build_runtime",
        fake_build,
    )
    monkeypatch.setattr("gemini_cli.cli.commands.chat.run_repl", fake_repl)
    monkeypatch.setattr(
        "gemini_cli.cli.commands.chat._use_tui",
        lambda _no_tui: False,
    )
    monkeypatch.setattr(
        "gemini_cli.cli.commands.chat._interactive_terminal",
        lambda: True,
    )

    result = runner.invoke(
        app,
        [
            "chat",
            "--model",
            "gemini-2.5-pro",
            "--role",
            "code",
            "--thinking",
            "high",
        ],
    )

    assert result.exit_code == 0
    assert len(called) == 1
    assert closed == [True]
    assert captured["model"] == "gemini-2.5-pro"
    assert captured["role"] == "code"
    assert captured["thinking"] == "high"
    assert isinstance(captured["approval"], ConsoleApprovalCallback)
    assert captured["repl_approval"] is captured["approval"]


def test_chat_noninteractive_line_mode_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}

    class FakeRuntime:
        async def close(self) -> None:
            return None

    async def fake_build(
        settings: Settings,
        *,
        approval_callback: object = None,
        **_kwargs: object,
    ) -> FakeRuntime:
        del settings
        captured["approval"] = approval_callback
        return FakeRuntime()

    async def fake_repl(runtime: object, **kwargs: object) -> None:
        del runtime
        captured["repl_approval"] = kwargs.get("approval_callback")

    monkeypatch.setattr("gemini_cli.cli.commands.chat.build_runtime", fake_build)
    monkeypatch.setattr("gemini_cli.cli.commands.chat.run_repl", fake_repl)
    monkeypatch.setattr("gemini_cli.cli.commands.chat._use_tui", lambda _no_tui: False)
    monkeypatch.setattr(
        "gemini_cli.cli.commands.chat._interactive_terminal",
        lambda: False,
    )

    result = runner.invoke(app, ["chat"])

    assert result.exit_code == 0
    assert captured["approval"] is None
    assert captured["repl_approval"] is None


def test_chat_reports_authentication_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def failing_build(
        settings: Settings,
        **kwargs: object,
    ) -> None:
        del settings, kwargs
        raise AuthenticationError("no key configured")

    monkeypatch.setattr(
        "gemini_cli.cli.commands.chat.build_runtime",
        failing_build,
    )

    result = runner.invoke(app, ["chat"])

    assert result.exit_code == 1


def test_login_stores_key_without_verification(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stored: list[str] = []
    monkeypatch.setattr(
        "gemini_cli.cli.commands.auth.store_api_key",
        stored.append,
    )

    result = runner.invoke(
        app,
        ["login", "--api-key", "secret-key", "--no-verify"],
    )

    assert result.exit_code == 0
    assert stored == ["secret-key"]
    assert "secret-key" not in result.stdout


def test_login_prompts_for_key(monkeypatch: pytest.MonkeyPatch) -> None:
    stored: list[str] = []
    monkeypatch.setattr(
        "gemini_cli.cli.commands.auth.store_api_key",
        stored.append,
    )

    result = runner.invoke(
        app,
        ["login", "--no-verify"],
        input="prompted-key\n",
    )

    assert result.exit_code == 0
    assert stored == ["prompted-key"]


def test_login_verifies_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    verified: list[tuple[str, str]] = []
    stored: list[str] = []

    async def fake_verify(key: str, *, provider: object) -> None:
        verified.append((key, provider.base_url))

    monkeypatch.setattr("gemini_cli.cli.commands.auth._verify_key", fake_verify)
    monkeypatch.setattr(
        "gemini_cli.cli.commands.auth.store_api_key",
        stored.append,
    )

    result = runner.invoke(app, ["login", "--api-key", "checked-key"])

    assert result.exit_code == 0
    assert verified == [("checked-key", "https://generativelanguage.googleapis.com")]
    assert stored == ["checked-key"]


def test_login_rejects_failed_verification(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stored: list[str] = []

    async def failing_verify(key: str, *, provider: object) -> None:
        del key, provider
        raise LLMError("bad key")

    monkeypatch.setattr("gemini_cli.cli.commands.auth._verify_key", failing_verify)
    monkeypatch.setattr(
        "gemini_cli.cli.commands.auth.store_api_key",
        stored.append,
    )

    result = runner.invoke(app, ["login", "--api-key", "bad-key"])

    assert result.exit_code == 1
    assert stored == []


def test_login_rejects_empty_key(monkeypatch: pytest.MonkeyPatch) -> None:
    stored: list[str] = []
    monkeypatch.setattr(
        "gemini_cli.cli.commands.auth.store_api_key",
        stored.append,
    )

    result = runner.invoke(
        app,
        ["login", "--no-verify", "--api-key", " "],
        input="\n",
    )

    assert result.exit_code == 1
    assert stored == []


def test_logout_deletes_stored_key(monkeypatch: pytest.MonkeyPatch) -> None:
    deleted: list[bool] = []
    monkeypatch.setattr(
        "gemini_cli.cli.commands.auth.delete_api_key",
        lambda: deleted.append(True),
    )

    result = runner.invoke(app, ["logout"])

    assert result.exit_code == 0
    assert deleted == [True]


def test_status_reports_keyring_source(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "gemini_cli.auth.api_key.load_api_key",
        lambda: "stored-secret",
    )

    result = runner.invoke(app, ["auth", "status"])

    assert result.exit_code == 0
    assert "keyring" in result.stdout
    assert "stored-secret" not in result.stdout


def test_status_reports_environment_source(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "env-secret")

    result = runner.invoke(app, ["auth", "status"])

    assert result.exit_code == 0
    assert "environment" in result.stdout
    assert "env-secret" not in result.stdout


def test_status_reports_missing_credentials(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "gemini_cli.auth.api_key.load_api_key",
        lambda: None,
    )

    result = runner.invoke(app, ["auth", "status"])

    assert result.exit_code == 1
    assert "not configured" in result.stdout


def test_config_show_redacts_api_key(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GEMINI_API_KEY", "top-secret")

    result = runner.invoke(app, ["config", "show"])

    assert result.exit_code == 0
    assert "api_key: set" in result.stdout
    assert "top-secret" not in result.stdout
    assert "model: gemini-3.8-flash" in result.stdout
    assert "thinking_level: auto" in result.stdout
    assert "theme: dark" in result.stdout
    assert "stats_enabled: true" in result.stdout


def test_config_show_reports_missing_key(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)

    result = runner.invoke(app, ["config", "show"])

    assert result.exit_code == 0
    assert "api_key: not set" in result.stdout


def test_config_set_writes_project_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)

    result = runner.invoke(app, ["config", "set", "model", "gemini-2.5-pro"])

    assert result.exit_code == 0
    document = tomllib.loads((tmp_path / ".gemini-cli.toml").read_text())
    assert document["model"] == "gemini-2.5-pro"


def test_config_set_writes_theme(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)

    result = runner.invoke(app, ["config", "set", "theme", "light"])

    assert result.exit_code == 0
    document = tomllib.loads((tmp_path / ".gemini-cli.toml").read_text())
    assert document["theme"] == "light"


def test_config_set_rejects_invalid_theme(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)

    result = runner.invoke(app, ["config", "set", "theme", "solarized"])

    assert result.exit_code == 1


def test_config_set_preserves_existing_keys(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)

    runner.invoke(app, ["config", "set", "model", "gemini-2.5-pro"])
    result = runner.invoke(
        app,
        ["config", "set", "telemetry_enabled", "true"],
    )

    assert result.exit_code == 0
    document = tomllib.loads((tmp_path / ".gemini-cli.toml").read_text())
    assert document["model"] == "gemini-2.5-pro"
    assert document["telemetry_enabled"] is True


def test_config_set_writes_thinking_level(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)

    result = runner.invoke(app, ["config", "set", "thinking_level", "high"])

    assert result.exit_code == 0
    document = tomllib.loads((tmp_path / ".gemini-cli.toml").read_text())
    assert document["thinking_level"] == "high"


def test_config_set_writes_stats_toggle(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)

    result = runner.invoke(app, ["config", "set", "stats_enabled", "false"])

    assert result.exit_code == 0
    document = tomllib.loads((tmp_path / ".gemini-cli.toml").read_text())
    assert document["stats_enabled"] is False


def test_config_set_writes_global_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)

    result = runner.invoke(
        app,
        ["config", "set", "role", "code", "--global"],
    )

    assert result.exit_code == 0
    path = tmp_path / ".gemini-cli" / "config.toml"
    document = tomllib.loads(path.read_text())
    assert document["role"] == "code"


def test_config_set_rejects_blocked_key(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)

    result = runner.invoke(app, ["config", "set", "api_key", "secret"])

    assert result.exit_code == 1


def test_config_set_rejects_unknown_key(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)

    result = runner.invoke(app, ["config", "set", "not_a_setting", "x"])

    assert result.exit_code == 1


def test_config_set_rejects_invalid_integer(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)

    result = runner.invoke(app, ["config", "set", "retry_attempts", "many"])

    assert result.exit_code == 1


def test_config_set_rejects_invalid_role(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)

    result = runner.invoke(app, ["config", "set", "role", "wizard"])

    assert result.exit_code == 1


def test_config_set_rejects_invalid_boolean(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)

    result = runner.invoke(
        app,
        ["config", "set", "telemetry_enabled", "maybe"],
    )

    assert result.exit_code == 1


def test_login_reports_keyring_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def failing_store(key: str) -> None:
        del key
        raise CredentialStoreError("keyring unavailable")

    monkeypatch.setattr(
        "gemini_cli.cli.commands.auth.store_api_key",
        failing_store,
    )

    result = runner.invoke(
        app,
        ["login", "--api-key", "key", "--no-verify"],
    )

    assert result.exit_code == 1


def test_status_reports_keyring_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def failing_load() -> str | None:
        raise CredentialStoreError("keyring unavailable")

    monkeypatch.setattr(
        "gemini_cli.auth.api_key.load_api_key",
        failing_load,
    )

    result = runner.invoke(app, ["auth", "status"])

    assert result.exit_code == 1


def test_run_requires_a_prompt() -> None:
    result = runner.invoke(app, ["run"])

    assert result.exit_code != 0


def test_chat_uses_tui_when_terminal(monkeypatch: pytest.MonkeyPatch) -> None:
    closed: list[bool] = []
    tui_calls: list[object] = []
    repl_calls: list[object] = []

    class FakeRuntime:
        async def close(self) -> None:
            closed.append(True)

    async def fake_build(settings: Settings, **kwargs: object) -> FakeRuntime:
        del settings, kwargs
        return FakeRuntime()

    async def fake_tui(runtime: object, **kwargs: object) -> None:
        del kwargs
        tui_calls.append(runtime)

    async def fake_repl(runtime: object, **_kwargs: object) -> None:
        repl_calls.append(runtime)

    monkeypatch.setattr("gemini_cli.cli.commands.chat.build_runtime", fake_build)
    monkeypatch.setattr("gemini_cli.cli.commands.chat.run_tui", fake_tui)
    monkeypatch.setattr("gemini_cli.cli.commands.chat.run_repl", fake_repl)
    monkeypatch.setattr(
        "gemini_cli.cli.commands.chat._use_tui",
        lambda _no_tui: True,
    )

    result = runner.invoke(app, ["chat"])

    assert result.exit_code == 0
    assert len(tui_calls) == 1
    assert repl_calls == []
    assert closed == [True]


def test_chat_no_tui_flag_forces_line_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorded: list[bool] = []

    class FakeRuntime:
        async def close(self) -> None:
            pass

    async def fake_build(settings: Settings, **kwargs: object) -> FakeRuntime:
        del settings, kwargs
        return FakeRuntime()

    async def fake_repl(runtime: object, **_kwargs: object) -> None:
        del runtime

    def fake_use_tui(no_tui: bool) -> bool:
        recorded.append(no_tui)
        return False

    monkeypatch.setattr("gemini_cli.cli.commands.chat.build_runtime", fake_build)
    monkeypatch.setattr("gemini_cli.cli.commands.chat.run_repl", fake_repl)
    monkeypatch.setattr("gemini_cli.cli.commands.chat._use_tui", fake_use_tui)

    result = runner.invoke(app, ["chat", "--no-tui"])

    assert result.exit_code == 0
    assert recorded == [True]


def test_use_tui_requires_both_streams(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeStream:
        def __init__(self, tty: bool) -> None:
            self._tty = tty

        def isatty(self) -> bool:
            return self._tty

    from gemini_cli.cli.commands.chat import _use_tui

    monkeypatch.setattr("gemini_cli.cli.commands.chat.sys.stdin", FakeStream(True))
    monkeypatch.setattr("gemini_cli.cli.commands.chat.sys.stdout", FakeStream(True))
    assert _use_tui(False) is True
    assert _use_tui(True) is False

    monkeypatch.setattr("gemini_cli.cli.commands.chat.sys.stdout", FakeStream(False))
    assert _use_tui(False) is False

    monkeypatch.setattr("gemini_cli.cli.commands.chat.sys.stdout", FakeStream(True))
    monkeypatch.setattr("gemini_cli.cli.commands.chat.sys.stdin", FakeStream(False))
    assert _use_tui(False) is False


def test_chat_rejects_an_invalid_thinking_level() -> None:
    result = runner.invoke(app, ["chat", "--thinking", "maximum"])

    assert result.exit_code == 1
    assert "Unknown thinking level" in result.stderr
    assert "Did you mean 'medium'?" in result.stderr


def test_invalid_base_url_stops_with_a_clear_error(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import gemini_cli.cli.app as app_module

    monkeypatch.setenv("GEMINI_BASE_URL", "openrouter.ai/api")

    with pytest.raises(SystemExit) as excinfo:
        app_module.main()

    assert excinfo.value.code == 1
    assert "GEMINI_BASE_URL" in capsys.readouterr().err


def test_config_set_blocks_base_url_in_the_project_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("GEMINI_BASE_URL", raising=False)

    result = runner.invoke(
        app,
        ["config", "set", "base_url", "https://openrouter.ai/api/v1"],
    )

    assert result.exit_code == 1
    assert "GEMINI_BASE_URL" not in result.stdout
    assert not (tmp_path / ".gemini-cli.toml").exists()


def test_config_set_writes_base_url_to_the_global_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("GEMINI_BASE_URL", raising=False)

    result = runner.invoke(
        app,
        [
            "config",
            "set",
            "base_url",
            "https://openrouter.ai/api/v1",
            "--global",
        ],
    )

    assert result.exit_code == 0
    path = tmp_path / ".gemini-cli" / "config.toml"
    document = tomllib.loads(path.read_text())
    assert document["base_url"] == "https://openrouter.ai/api/v1"


def test_login_without_verification_uses_the_key_prefix(
    _isolate_keyring: list[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stored: list[str] = []
    monkeypatch.setattr(
        "gemini_cli.cli.commands.auth.store_api_key",
        stored.append,
    )

    result = runner.invoke(
        app,
        ["login", "--api-key", "sk-or-v1-example", "--no-verify"],
    )

    assert result.exit_code == 0
    assert stored == ["sk-or-v1-example"]
    assert _isolate_keyring == ["openrouter"]
    assert "OpenRouter" in result.stdout


def test_login_probes_google_first_for_an_unknown_key(
    _isolate_keyring: list[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []

    async def fake_verify(key: str, *, provider: object) -> None:
        del key
        calls.append(provider.base_url)
        if provider.base_url == "https://generativelanguage.googleapis.com":
            raise LLMError("not a Google key")

    monkeypatch.setattr("gemini_cli.cli.commands.auth._verify_key", fake_verify)
    monkeypatch.setattr(
        "gemini_cli.cli.commands.auth.store_api_key",
        lambda key: None,
    )

    result = runner.invoke(app, ["login", "--api-key", "unknown-key"])

    assert result.exit_code == 0
    assert calls == [
        "https://generativelanguage.googleapis.com",
        "https://openrouter.ai/api/v1",
    ]
    assert _isolate_keyring == ["openrouter"]


def test_login_reports_when_no_provider_accepts_the_key(
    _isolate_keyring: list[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stored: list[str] = []

    async def failing_verify(key: str, *, provider: object) -> None:
        del key, provider
        raise LLMError("rejected")

    monkeypatch.setattr("gemini_cli.cli.commands.auth._verify_key", failing_verify)
    monkeypatch.setattr(
        "gemini_cli.cli.commands.auth.store_api_key",
        stored.append,
    )

    result = runner.invoke(app, ["login", "--api-key", "bad-key"])

    assert result.exit_code == 1
    assert "every known provider" in result.stderr
    assert "--provider" in result.stderr
    assert stored == []
    assert _isolate_keyring == []


def test_login_provider_option_skips_detection(
    _isolate_keyring: list[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def unexpected_detection(key: str) -> object:
        del key
        raise AssertionError("detection must not run for an explicit provider")

    verified: list[str] = []

    async def fake_verify(key: str, *, provider: object) -> None:
        del key
        verified.append(provider.base_url)

    monkeypatch.setattr(
        "gemini_cli.cli.commands.auth._detect_provider",
        unexpected_detection,
    )
    monkeypatch.setattr("gemini_cli.cli.commands.auth._verify_key", fake_verify)
    monkeypatch.setattr(
        "gemini_cli.cli.commands.auth.store_api_key",
        lambda key: None,
    )

    result = runner.invoke(
        app,
        ["login", "--api-key", "k", "--provider", "openrouter"],
    )

    assert result.exit_code == 0
    assert verified == ["https://openrouter.ai/api/v1"]
    assert _isolate_keyring == ["openrouter"]


def test_login_rejects_an_unknown_provider(
    _isolate_keyring: list[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "gemini_cli.cli.commands.auth.store_api_key",
        lambda key: None,
    )

    result = runner.invoke(
        app,
        ["login", "--api-key", "k", "--provider", "azure"],
    )

    assert result.exit_code == 1
    assert "Unknown provider" in result.stderr
    assert _isolate_keyring == []


def test_status_reports_the_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "sk-or-v1-example")

    result = runner.invoke(app, ["auth", "status"])

    assert result.exit_code == 0
    assert "OpenRouter" in result.stdout
    assert "openai" in result.stdout
    assert "https://openrouter.ai/api/v1" in result.stdout


async def test_build_runtime_uses_the_resolved_endpoint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from gemini_cli.llm import OpenAIClient
    from gemini_cli.llm.providers import get_provider

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        "gemini_cli.cli.runtime.resolve_api_key",
        lambda settings: ResolvedApiKey(
            key="test-key",
            source="keyring",
            provider=get_provider("openrouter"),
        ),
    )

    runtime = await build_runtime(Settings(_env_file=None, allowed_roots=[]))
    try:
        assert runtime.settings.base_url == "https://openrouter.ai/api/v1"
        assert isinstance(runtime.client, OpenAIClient)
    finally:
        await runtime.close()


async def test_build_runtime_selects_the_gemini_client_for_google(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from gemini_cli.llm import GeminiClient
    from gemini_cli.llm.providers import get_provider

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        "gemini_cli.cli.runtime.resolve_api_key",
        lambda settings: ResolvedApiKey(
            key="test-key",
            source="keyring",
            provider=get_provider("google"),
        ),
    )

    runtime = await build_runtime(Settings(_env_file=None, allowed_roots=[]))
    try:
        assert isinstance(runtime.client, GeminiClient)
    finally:
        await runtime.close()
