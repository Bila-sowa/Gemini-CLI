"""Tests for the /stats command in the TUI and line interfaces."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path

import pytest

from gemini_cli.cli.session_options import render_stats_summary
from gemini_cli.cli.slash_commands import (
    CommandAction,
    ResolvedCommand,
    complete_slash,
    parse_slash_command,
    render_help,
    resolve_command,
)
from gemini_cli.cli.tui.composer import TuiComposer
from gemini_cli.cli.tui.repl import run_repl
from gemini_cli.cli.tui.widgets import StatusBar
from gemini_cli.config import Settings
from gemini_cli.core.context_tracker import ContextWindowStatus
from tests.unit.cli.test_repl import FakeRuntime


@pytest.fixture(autouse=True)
def _isolate_project_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Never modify the checkout's real ``.env`` from presentation tests."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("GEMINI_STATS_ENABLED", raising=False)


def _scripted_input(lines: Sequence[str]) -> Callable[[str], str]:
    iterator = iter(lines)

    def read(_prompt: str) -> str:
        try:
            return next(iterator)
        except StopIteration:
            raise EOFError from None

    return read


def _collector() -> tuple[Callable[[str], None], list[str]]:
    parts: list[str] = []

    def write(text: str) -> None:
        parts.append(text)

    return write, parts


def test_stats_renderer_includes_context_tokens_and_message_count() -> None:
    context = ContextWindowStatus(
        used_tokens=130_000,
        window_tokens=1_048_576,
        budget_tokens=1_040_384,
        reserved_output_tokens=8_192,
        percentage=12.5,
        remaining_tokens=910_384,
    )

    line = render_stats_summary(
        version="9.9.9",
        model="gemini-3.8-flash",
        role="code",
        thinking="high",
        context=context,
        input_tokens=2_000_000,
        output_tokens=500_000,
        message_count=7,
    )

    assert line == (
        "GEMINI CLI v9.9.9 • model: gemini-3.8-flash • role: code • "
        "thinking: high • context: 130k/1.0M (12.5%) • tokens: 2.5M "
        "(2.0M in / 500k out) • messages: 7"
    )


def test_stats_command_is_available_in_both_interfaces_and_autocomplete() -> None:
    command = parse_slash_command("/stats")
    assert command is not None

    fullscreen = resolve_command(command, fullscreen=True)
    line_mode = resolve_command(command, fullscreen=False)
    assert isinstance(fullscreen, ResolvedCommand)
    assert isinstance(line_mode, ResolvedCommand)
    assert fullscreen.spec.action is CommandAction.STATS
    assert line_mode.spec.action is CommandAction.STATS

    assert any(item.label == "/stats" for item in complete_slash("/sta"))
    assert "/stats" in render_help(fullscreen=True)
    assert "/stats" in render_help(fullscreen=False)


async def test_tui_stats_toggles_bar_and_persists_choice(
    tmp_path: Path,
) -> None:
    from gemini_cli.cli.tui.app import GeminiApp

    runtime = FakeRuntime()
    app = GeminiApp(runtime)

    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        status = app.query_one(StatusBar)
        spacer = app.query_one("#status-spacer")
        assert status.display is True
        assert spacer.display is True

        composer = app.query_one("#prompt", TuiComposer)
        composer.load_text("/stats")
        composer.move_cursor((0, len("/stats")))
        composer.focus()
        await pilot.pause()
        await pilot.press("enter")
        await app.workers.wait_for_complete()
        await pilot.pause()

        assert runtime.settings.stats_enabled is False
        assert "hide-stats" in app.screen.classes
        assert status.display is False
        assert spacer.display is False
        assert "Stats: off" in app.transcript
        assert (tmp_path / ".env").read_text(encoding="utf-8").strip() == (
            "GEMINI_STATS_ENABLED=false"
        )

        composer.load_text("/stats")
        composer.move_cursor((0, len("/stats")))
        composer.focus()
        await pilot.pause()
        await pilot.press("enter")
        await app.workers.wait_for_complete()
        await pilot.pause()

        assert runtime.settings.stats_enabled is True
        assert "hide-stats" not in app.screen.classes
        assert status.display is True
        assert spacer.display is True
        assert "Stats: on" in app.transcript
        assert (tmp_path / ".env").read_text(encoding="utf-8").strip() == (
            "GEMINI_STATS_ENABLED=true"
        )

        persisted = Settings(_env_file=tmp_path / ".env")
        assert persisted.stats_enabled is True


async def test_tui_respects_persisted_disabled_stats_at_startup(
    tmp_path: Path,
) -> None:
    from gemini_cli.cli.tui.app import GeminiApp

    (tmp_path / ".env").write_text("GEMINI_STATS_ENABLED=false\n", encoding="utf-8")
    settings = Settings(_env_file=tmp_path / ".env")
    assert settings.stats_enabled is False

    runtime = FakeRuntime()
    runtime.settings.stats_enabled = settings.stats_enabled
    app = GeminiApp(runtime)

    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        assert "hide-stats" in app.screen.classes
        assert app.query_one(StatusBar).display is False
        assert app.query_one("#status-spacer").display is False

        composer = app.query_one("#prompt", TuiComposer)
        composer.load_text("/stats")
        composer.move_cursor((0, len("/stats")))
        composer.focus()
        await pilot.pause()
        await pilot.press("enter")
        await app.workers.wait_for_complete()
        await pilot.pause()

        assert "hide-stats" not in app.screen.classes
        assert app.query_one(StatusBar).display is True
        assert app.query_one("#status-spacer").display is True


async def test_line_mode_duplicates_updated_stats_and_persists(
    tmp_path: Path,
) -> None:
    runtime = FakeRuntime()
    runtime.settings.role = "code"
    runtime.settings.thinking_level = "high"
    write, parts = _collector()
    responses = iter(["/stats", "/stats", "/exit"])
    calls = 0

    def read(_prompt: str) -> str:
        nonlocal calls
        try:
            response = next(responses)
        except StopIteration:
            raise EOFError from None
        if calls == 1:
            runtime.settings.role = "poet"
            runtime.settings.thinking_level = "low"
        calls += 1
        return response

    await run_repl(runtime, input_func=read, output=write)
    text = "".join(parts)

    assert text.count("GEMINI CLI v") == 3
    assert "role: code • thinking: high" in text
    assert "role: poet • thinking: low" in text
    assert "context: 130k/1.0M (12.5%)" in text
    assert "tokens: 0 (0 in / 0 out) • messages: 0" in text
    assert "Stats: off" in text
    assert "Stats: on" in text
    assert runtime.settings.stats_enabled is True
    assert (tmp_path / ".env").read_text(encoding="utf-8").strip() == (
        "GEMINI_STATS_ENABLED=true"
    )


async def test_line_startup_stats_can_be_disabled_and_restored_with_command(
    tmp_path: Path,
) -> None:
    runtime = FakeRuntime()
    runtime.settings.stats_enabled = False
    write, parts = _collector()

    await run_repl(
        runtime,
        input_func=_scripted_input(["/exit"]),
        output=write,
    )
    assert "GEMINI CLI" not in "".join(parts)

    runtime = FakeRuntime()
    runtime.settings.stats_enabled = False
    write, parts = _collector()
    await run_repl(
        runtime,
        input_func=_scripted_input(["/stats", "/exit"]),
        output=write,
    )
    text = "".join(parts)
    assert "Stats: on" in text
    assert text.count("GEMINI CLI v") == 1
    assert "tokens: 0 (0 in / 0 out)" in text
    assert runtime.settings.stats_enabled is True
    assert (tmp_path / ".env").read_text(encoding="utf-8").strip() == (
        "GEMINI_STATS_ENABLED=true"
    )
