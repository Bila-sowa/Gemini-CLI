"""Tests for slash command parsing and line-mode dispatch."""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable, Sequence

import pytest

from gemini_cli.cli.tui.repl import (
    SlashCommand,
    parse_slash_command,
    run_repl,
)
from gemini_cli.config import Settings
from gemini_cli.core.context_tracker import ContextWindowStatus
from gemini_cli.core.session import Session
from gemini_cli.core.streaming import AgentEvent


class FakeContext:
    def reset(self) -> None:
        pass

    def status(self) -> ContextWindowStatus:
        return ContextWindowStatus(
            used_tokens=130_000,
            window_tokens=1_048_576,
            budget_tokens=1_040_384,
            reserved_output_tokens=8_192,
            percentage=12.5,
            remaining_tokens=910_384,
        )


class FakeAgent:
    def __init__(self) -> None:
        self.calls: list[tuple[Session, str]] = []

    def refresh_context(self, session: Session) -> None:
        del session

    async def run(
        self,
        session: Session,
        user_message: str,
    ) -> AsyncIterator[AgentEvent]:
        self.calls.append((session, user_message))
        return
        yield  # pragma: no cover


class FakeClient:
    """Client stub for endpoint model discovery."""

    def __init__(self) -> None:
        self.discovered: list[str] = []
        self.error: Exception | None = None

    async def list_available_models(self) -> list[str]:
        if self.error is not None:
            raise self.error
        return list(self.discovered)


class FakeRuntime:
    def __init__(
        self,
        *,
        model: str = "gemini-3.8-flash",
        role: str = "basic",
        thinking: str = "auto",
    ) -> None:
        self.settings = Settings(
            _env_file=None,
            model=model,
            role=role,
            thinking_level=thinking,
        )
        self.client = FakeClient()
        self.agent = FakeAgent()
        self.context_window = FakeContext()
        self.closed = False

    async def close(self) -> None:
        self.closed = True


def scripted_input(lines: Sequence[str]) -> Callable[[str], str]:
    iterator = iter(lines)

    def read(_prompt: str) -> str:
        try:
            return next(iterator)
        except StopIteration:
            raise EOFError from None

    return read


def collector() -> tuple[Callable[[str], None], list[str]]:
    parts: list[str] = []

    def write(text: str) -> None:
        parts.append(text)

    return write, parts


async def run_commands(commands: Sequence[str]) -> tuple[str, FakeRuntime]:
    runtime = FakeRuntime()
    write, parts = collector()
    await run_repl(
        runtime,
        input_func=scripted_input([*commands, "/exit"]),
        output=write,
    )
    return "".join(parts), runtime


def test_parse_plain_text_is_not_a_command() -> None:
    assert parse_slash_command("hello world") is None


def test_parse_slash_command_without_argument() -> None:
    assert parse_slash_command("  /help ") == SlashCommand("/help")


def test_parse_slash_command_with_argument() -> None:
    assert parse_slash_command("/ROLE code") == SlashCommand("/role", "code")


def test_parse_unknown_slash_command_still_parses() -> None:
    assert parse_slash_command("/nope") == SlashCommand("/nope")


async def test_help_lists_commands() -> None:
    text, _runtime = await run_commands(["/help"])

    assert "Commands:" in text
    assert "/context" in text
    assert "/thinking" in text


async def test_line_banner_reports_the_thinking_level() -> None:
    text, _runtime = await run_commands([])

    assert "thinking: auto" in text


async def test_line_mode_warns_when_role_weights_are_inactive() -> None:
    runtime = FakeRuntime(model="gemini-3.8-flash", role="code")
    write, parts = collector()

    await run_repl(
        runtime,
        input_func=scripted_input(["/exit"]),
        output=write,
    )

    assert "Role weights are inactive" in "".join(parts)


async def test_line_mode_does_not_warn_for_legacy_weights() -> None:
    runtime = FakeRuntime(model="gemini-3.5-flash", role="code")
    write, parts = collector()

    await run_repl(
        runtime,
        input_func=scripted_input(["/exit"]),
        output=write,
    )

    assert "Role weights are inactive" not in "".join(parts)


async def test_line_mode_warns_when_thinking_is_unsupported() -> None:
    runtime = FakeRuntime(model="gemini-2.5-flash", thinking="high")
    write, parts = collector()

    await run_repl(
        runtime,
        input_func=scripted_input(["/exit"]),
        output=write,
    )

    assert "does not support thinking levels" in "".join(parts)


async def test_clear_resets_the_conversation() -> None:
    text, _runtime = await run_commands(["/clear"])

    assert "Conversation cleared" in text


async def test_unknown_command_is_reported() -> None:
    text, _runtime = await run_commands(["/nope"])

    assert "Unknown command /nope" in text


async def test_menu_commands_point_to_the_tui() -> None:
    text, _runtime = await run_commands(["/role", "/model", "/theme", "/thinking"])

    assert text.count("needs the full-screen UI") == 4


async def test_theme_argument_is_tui_only_in_line_mode() -> None:
    text, _runtime = await run_commands(["/theme light"])

    assert "needs the full-screen UI" in text


async def test_plural_and_short_aliases_use_the_same_dispatch() -> None:
    text, _runtime = await run_commands(
        ["/models", "/roles", "/themes", "/think", "/m"]
    )

    assert text.count("needs the full-screen UI") == 5


async def test_unique_prefix_uses_the_same_dispatch() -> None:
    text, _runtime = await run_commands(["/mod"])

    assert "/model needs the full-screen UI" in text


@pytest.mark.parametrize("command", ["/q", "/quit", "/bye"])
async def test_exit_aliases_do_not_contact_the_agent(command: str) -> None:
    _text, runtime = await run_commands([command])

    assert runtime.agent.calls == []


async def test_model_argument_rebuilds_and_persists(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    built: list[FakeRuntime] = []
    saved: list[tuple[str, str]] = []

    async def fake_build(
        settings: Settings,
        *,
        model: str | None = None,
        role: str | None = None,
        thinking: str | None = None,
        approval_callback: object = None,
    ) -> FakeRuntime:
        del approval_callback
        replacement = FakeRuntime(
            model=model or settings.model,
            role=role or settings.role,
            thinking=thinking or settings.thinking_level,
        )
        built.append(replacement)
        return replacement

    def fake_set_env(_path: object, key: str, value: str) -> None:
        saved.append((key, value))

    monkeypatch.setattr("gemini_cli.cli.tui.repl.build_runtime", fake_build)
    monkeypatch.setattr("gemini_cli.cli.tui.repl.set_env_value", fake_set_env)

    write, parts = collector()
    runtime = FakeRuntime()
    await run_repl(
        runtime,
        input_func=scripted_input(["/model gemini-4-argon", "hello", "/exit"]),
        output=write,
    )

    assert built
    assert built[0].settings.model == "gemini-4-argon"
    assert saved == [("GEMINI_MODEL", "gemini-4-argon")]
    assert built[0].agent.calls[0][0].model == "gemini-4-argon"
    assert "Model: gemini-4-argon" in "".join(parts)


async def test_role_argument_rebuilds_and_persists(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    built: list[FakeRuntime] = []
    saved: list[tuple[str, str]] = []

    async def fake_build(
        settings: Settings,
        *,
        model: str | None = None,
        role: str | None = None,
        thinking: str | None = None,
        approval_callback: object = None,
    ) -> FakeRuntime:
        del approval_callback
        replacement = FakeRuntime(
            model=model or settings.model,
            role=role or settings.role,
            thinking=thinking or settings.thinking_level,
        )
        built.append(replacement)
        return replacement

    def fake_set_env(_path: object, key: str, value: str) -> None:
        saved.append((key, value))

    monkeypatch.setattr("gemini_cli.cli.tui.repl.build_runtime", fake_build)
    monkeypatch.setattr("gemini_cli.cli.tui.repl.set_env_value", fake_set_env)

    write, parts = collector()
    runtime = FakeRuntime()
    await run_repl(
        runtime,
        input_func=scripted_input(["/role code", "hello", "/exit"]),
        output=write,
    )

    assert built
    assert built[0].settings.role == "code"
    assert saved == [("GEMINI_ROLE", "code")]
    assert built[0].agent.calls[0][0].role == "code"
    assert "Role: code" in "".join(parts)


async def test_thinking_argument_rebuilds_and_persists(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    built: list[FakeRuntime] = []
    saved: list[tuple[str, str]] = []

    async def fake_build(
        settings: Settings,
        *,
        model: str | None = None,
        role: str | None = None,
        thinking: str | None = None,
        approval_callback: object = None,
    ) -> FakeRuntime:
        del approval_callback
        replacement = FakeRuntime(
            model=model or settings.model,
            role=role or settings.role,
            thinking=thinking or settings.thinking_level,
        )
        built.append(replacement)
        return replacement

    def fake_set_env(_path: object, key: str, value: str) -> None:
        saved.append((key, value))

    monkeypatch.setattr("gemini_cli.cli.tui.repl.build_runtime", fake_build)
    monkeypatch.setattr("gemini_cli.cli.tui.repl.set_env_value", fake_set_env)

    write, parts = collector()
    runtime = FakeRuntime()
    await run_repl(
        runtime,
        input_func=scripted_input(["/thinking high", "hello", "/exit"]),
        output=write,
    )

    assert built
    assert built[0].settings.thinking_level == "high"
    assert saved == [("GEMINI_THINKING_LEVEL", "high")]
    assert "Thinking: high" in "".join(parts)


async def test_invalid_model_argument_suggests_a_close_match() -> None:
    text, _runtime = await run_commands(["/model gemini-3.5-flash-lit"])

    assert "Error: Unknown model" in text
    assert "Did you mean 'gemini-3.5-flash-lite'?" in text


async def test_help_command_shows_argument_details() -> None:
    text, _runtime = await run_commands(["/help model"])

    assert "/model [name]" in text
    assert "Aliases: /models, /m" in text


async def test_command_without_arguments_rejects_extra_text() -> None:
    text, _runtime = await run_commands(["/clear extra"])

    assert "/clear does not take arguments." in text
    assert "Conversation cleared" not in text


async def test_unknown_command_suggests_a_close_match() -> None:
    text, _runtime = await run_commands(["/modl"])

    assert "Did you mean /model?" in text


async def test_ambiguous_prefix_is_reported() -> None:
    text, _runtime = await run_commands(["/c"])

    assert "ambiguous" in text
    assert "/clear" in text
    assert "/context" in text


async def test_help_lists_command_aliases() -> None:
    text, _runtime = await run_commands(["/help"])

    assert "/models" in text
    assert "/quit" in text
    assert "/ctx" in text


async def test_reset_removes_the_stored_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    removed: list[bool] = []
    monkeypatch.setattr(
        "gemini_cli.cli.tui.repl.delete_api_key",
        lambda: removed.append(True),
    )

    text, _runtime = await run_commands(["/reset"])

    assert removed == [True]
    assert "Stored API key removed" in text


async def test_exit_does_not_contact_the_agent() -> None:
    _text, runtime = await run_commands([])

    assert runtime.agent.calls == []


async def test_line_mode_model_menu_lists_discovered_models() -> None:
    runtime = FakeRuntime()
    runtime.client.discovered = ["gemini-9-flash-preview"]
    write, parts = collector()

    await run_repl(
        runtime,
        input_func=scripted_input(["/model", "/exit"]),
        output=write,
    )

    text = "".join(parts)
    assert "Models: gemini-9-flash-preview" in text
    assert "1 supported model(s)" in text


async def test_line_mode_model_menu_reports_discovery_failure() -> None:
    from gemini_cli.llm import LLMError

    runtime = FakeRuntime()
    runtime.client.error = LLMError("endpoint unavailable")
    write, parts = collector()

    await run_repl(
        runtime,
        input_func=scripted_input(["/model", "/exit"]),
        output=write,
    )

    assert "Could not discover models" in "".join(parts)
