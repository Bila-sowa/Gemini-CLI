"""Conversation-first workspace layout tests for the Textual TUI."""

from __future__ import annotations

from pathlib import Path

import pytest

from gemini_cli.cli.tui.widgets import (
    ContextPanel,
    Logo,
    PanelScreen,
    RoleBar,
    StatusBar,
)
from tests.unit.cli.test_repl import FakeRuntime


@pytest.fixture(autouse=True)
def _isolate_project_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Never modify the checkout's real ``.env`` from presentation tests."""
    monkeypatch.chdir(tmp_path)


async def test_default_shell_is_conversation_first() -> None:
    from gemini_cli.cli.tui.app import GeminiApp

    app = GeminiApp(FakeRuntime())

    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        assert list(app.query(Logo)) == []
        assert list(app.query(RoleBar)) == []
        assert list(app.query(ContextPanel)) == []
        assert app.query_one(StatusBar).region.height == 1
        assert app.query_one("#conversation").region.height >= 34


async def test_focus_mode_hides_status_and_expands_conversation() -> None:
    from gemini_cli.cli.tui.app import GeminiApp

    app = GeminiApp(FakeRuntime())

    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        status = app.query_one(StatusBar)
        conversation = app.query_one("#conversation")
        normal_height = conversation.region.height

        await pilot.press("f2")
        await pilot.pause()
        assert "focus-mode" in app.screen.classes
        assert status.display is False
        assert conversation.region.height == normal_height + 1

        await pilot.press("f2")
        await pilot.pause()
        assert "focus-mode" not in app.screen.classes
        assert status.display is True


async def test_focus_mode_survives_resize() -> None:
    from gemini_cli.cli.tui.app import GeminiApp

    app = GeminiApp(FakeRuntime())

    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        await pilot.press("f2")
        await pilot.pause()

        await pilot.resize_terminal(80, 24)
        await pilot.pause()
        assert "focus-mode" in app.screen.classes
        assert app.query_one(StatusBar).display is False


async def test_workspace_panel_shows_session_details_and_restores_focus() -> None:
    from gemini_cli.cli.tui.app import GeminiApp

    app = GeminiApp(FakeRuntime())

    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        await pilot.press("f3")
        await pilot.pause()
        assert isinstance(app.screen, PanelScreen)
        body = app.screen.query_one("#panel-content").render().plain
        assert "CONTEXT" in body
        assert "Gemini Basic" in body
        assert "Thinking  auto" in body
        assert "Theme     dark" in body
        assert "F2" in body

        await pilot.press("escape")
        await pilot.pause()
        assert len(app.screen_stack) == 1
        assert app.focused is app.query_one("#prompt")


async def test_help_panel_lists_commands_and_shortcuts() -> None:
    from gemini_cli.cli.tui.app import GeminiApp

    app = GeminiApp(FakeRuntime())

    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        await pilot.press("f1")
        await pilot.pause()
        assert isinstance(app.screen, PanelScreen)
        body = app.screen.query_one("#panel-content").render().plain
        assert "Commands:" in body
        assert "/model" in body
        assert "Shortcuts" in body
        assert "Focus mode" in body

        await pilot.press("escape")
        await pilot.pause()
        assert len(app.screen_stack) == 1


async def test_workspace_panel_fits_compact_terminal() -> None:
    from gemini_cli.cli.tui.app import GeminiApp

    app = GeminiApp(FakeRuntime())

    async with app.run_test(size=(60, 20)) as pilot:
        await pilot.pause()
        await pilot.press("f3")
        await pilot.pause()
        panel = app.screen.query_one("#panel")
        assert panel.region.width <= app.size.width
        assert panel.region.height <= app.size.height
        assert panel.region.right <= app.size.width
        assert panel.region.bottom <= app.size.height
        assert app.screen.query_one("#panel-body").region.height <= 10
        await pilot.press("escape")
