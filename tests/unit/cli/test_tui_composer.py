"""Tests for the auto-growing multiline TUI composer."""

from __future__ import annotations

from pathlib import Path

import pytest

from gemini_cli.cli.tui.composer import TuiComposer
from gemini_cli.core.streaming import AgentEvent, AgentEventType
from tests.unit.cli.test_repl import FakeRuntime


@pytest.fixture(autouse=True)
def _isolate_project_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Never modify the checkout's real ``.env`` from presentation tests."""
    monkeypatch.chdir(tmp_path)


async def test_composer_starts_as_single_line_and_focused() -> None:
    from gemini_cli.cli.tui.app import GeminiApp

    app = GeminiApp(FakeRuntime())

    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        composer = app.query_one("#prompt", TuiComposer)
        assert app.focused is composer
        assert composer.region.height == 3
        assert composer.placeholder == "Take your task"


async def test_enter_submits_and_resets_composer() -> None:
    runtime = FakeRuntime([AgentEvent(AgentEventType.DONE)])
    from gemini_cli.cli.tui.app import GeminiApp

    app = GeminiApp(runtime)

    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.press("h", "i", "enter")
        await app.workers.wait_for_complete()
        await pilot.pause()

        composer = app.query_one("#prompt", TuiComposer)
        assert composer.text == ""
        assert composer.region.height == 3
        assert runtime.agent.calls[-1][1] == "hi"


async def test_ctrl_j_inserts_newline_and_enter_submits_whole_message() -> None:
    runtime = FakeRuntime([AgentEvent(AgentEventType.DONE)])
    from gemini_cli.cli.tui.app import GeminiApp

    app = GeminiApp(runtime)

    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.press("o", "n", "e", "ctrl+j", "t", "w", "o")
        await pilot.pause()
        composer = app.query_one("#prompt", TuiComposer)
        assert composer.text == "one\ntwo"
        assert composer.region.height == 4

        await pilot.press("enter")
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert runtime.agent.calls[-1][1] == "one\ntwo"
        assert composer.text == ""
        assert composer.region.height == 3


async def test_shift_enter_inserts_newline_where_supported() -> None:
    from gemini_cli.cli.tui.app import GeminiApp

    app = GeminiApp(FakeRuntime())

    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.press("a", "shift+enter", "b")
        await pilot.pause()
        composer = app.query_one("#prompt", TuiComposer)
        assert composer.text == "a\nb"


async def test_composer_grows_to_cap_and_scrolls() -> None:
    from gemini_cli.cli.tui.app import GeminiApp

    app = GeminiApp(FakeRuntime())

    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        composer = app.query_one("#prompt", TuiComposer)
        composer.load_text("\n".join(f"line {index}" for index in range(20)))
        await pilot.pause()
        assert composer.region.height == 9
        assert composer.virtual_size.height > 7


async def test_compact_composer_has_lower_cap() -> None:
    from gemini_cli.cli.tui.app import GeminiApp

    app = GeminiApp(FakeRuntime())

    async with app.run_test(size=(60, 20)) as pilot:
        await pilot.pause()
        composer = app.query_one("#prompt", TuiComposer)
        composer.load_text("\n".join(f"line {index}" for index in range(12)))
        await pilot.pause()
        assert composer.region.height == 5


async def test_whitespace_submission_is_ignored_and_cleared() -> None:
    runtime = FakeRuntime([AgentEvent(AgentEventType.DONE)])
    from gemini_cli.cli.tui.app import GeminiApp

    app = GeminiApp(runtime)

    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        composer = app.query_one("#prompt", TuiComposer)
        composer.load_text("   ")
        await pilot.press("enter")
        await pilot.pause()
        assert composer.text == ""
        assert runtime.agent.calls == []
        assert not any("User:" in line for line in app.transcript)
