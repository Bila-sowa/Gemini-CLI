"""Tests for the curated Ctrl+P command palette."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
from textual.command import CommandPalette

from gemini_cli.cli.session_options import MenuOption
from gemini_cli.cli.tui.composer import TuiComposer
from gemini_cli.cli.tui.palette import build_palette_actions
from gemini_cli.cli.tui.widgets import MenuScreen, PanelScreen
from gemini_cli.core.streaming import AgentEvent, AgentEventType
from tests.unit.cli.test_repl import FakeRuntime, GatedAgent


@pytest.fixture(autouse=True)
def _isolate_project_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Never modify the checkout's real ``.env`` from presentation tests."""
    monkeypatch.chdir(tmp_path)


def test_palette_actions_are_curated_and_marked_safe() -> None:
    calls: list[str] = []
    actions = build_palette_actions(
        toggle_stats=lambda: calls.append("stats"),
        show_workspace=lambda: calls.append("workspace"),
        show_help=lambda: calls.append("help"),
        run_slash=lambda message: calls.append(message),
    )
    titles = [action.title for action in actions]
    assert "Toggle statistics bar" in titles
    assert "Change model" in titles
    forbidden = {"Clear conversation", "Reset", "Quit", "Screenshot", "Maximize"}
    assert forbidden.isdisjoint(titles)
    assert all(action.title not in forbidden for action in actions)

    by_title = {action.title: action for action in actions}
    assert by_title["Toggle statistics bar"].safe_during_turn is True
    assert by_title["Change model"].safe_during_turn is False

    for action in actions:
        action.callback()
    assert calls[:3] == ["stats", "workspace", "help"]
    assert calls[3:] == ["/model", "/role", "/thinking", "/theme", "/auth"]


async def test_ctrl_p_opens_palette_and_escape_restores_prompt_focus() -> None:
    from gemini_cli.cli.tui.app import GeminiApp

    app = GeminiApp(FakeRuntime())

    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        await pilot.press("ctrl+p")
        await pilot.pause()
        assert isinstance(app.screen, CommandPalette)

        await pilot.press("escape")
        await pilot.pause()
        assert not isinstance(app.screen, CommandPalette)
        assert app.focused is app.query_one("#prompt", TuiComposer)


async def test_palette_runs_ui_action() -> None:
    from gemini_cli.cli.tui.app import GeminiApp

    app = GeminiApp(FakeRuntime())

    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        await pilot.press("ctrl+p")
        await pilot.pause()
        await pilot.press("s", "t", "a", "t")
        await pilot.pause(0.2)
        await pilot.press("enter")
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert "hide-stats" in app.screen.classes
        assert app.focused is app.query_one("#prompt", TuiComposer)


async def test_palette_reuses_session_command_flow() -> None:
    from gemini_cli.cli.tui.app import GeminiApp

    app = GeminiApp(FakeRuntime())

    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        await pilot.press("ctrl+p")
        await pilot.pause()
        await pilot.press("m", "o", "d", "e", "l")
        await pilot.pause(0.2)
        await pilot.press("enter")
        await pilot.pause(0.2)
        assert isinstance(app.screen, MenuScreen)

        await pilot.press("escape")
        await pilot.pause(0.2)
        assert not isinstance(app.screen, MenuScreen)
        assert app.focused is app.query_one("#prompt", TuiComposer)


async def test_palette_is_blocked_while_modal_is_open() -> None:
    from gemini_cli.cli.tui.app import GeminiApp

    app = GeminiApp(FakeRuntime())

    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        await pilot.press("f3")
        await pilot.pause()
        assert isinstance(app.screen, PanelScreen)

        await pilot.press("ctrl+p")
        await pilot.pause()
        assert isinstance(app.screen, PanelScreen)


async def test_palette_exposes_only_safe_actions_during_active_turn() -> None:
    from gemini_cli.cli.tui.app import GeminiApp

    gate = asyncio.Event()
    runtime = FakeRuntime()
    runtime.agent = GatedAgent(  # type: ignore[assignment]
        [gate, AgentEvent(AgentEventType.DONE)]
    )
    app = GeminiApp(runtime, waiting_delay=0)

    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.press("h", "i", "enter")
        await pilot.pause(0.1)
        titles = {command[0] for command in app.get_system_commands(app.screen)}
        assert "Toggle statistics bar" in titles
        assert "Show workspace details" in titles
        assert "Show command help" in titles
        assert "Change model" not in titles
        assert "Change role" not in titles
        assert "Set thinking level" not in titles
        assert "Switch theme" not in titles
        assert "Show authentication methods" not in titles

        gate.set()
        await app.workers.wait_for_complete()
        await pilot.pause()


async def test_palette_command_list_excludes_textual_system_actions() -> None:
    from gemini_cli.cli.tui.app import GeminiApp

    app = GeminiApp(FakeRuntime())

    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        titles = {command[0] for command in app.get_system_commands(app.screen)}
        assert {
            "Toggle statistics bar",
            "Show workspace details",
            "Show command help",
            "Change model",
            "Change role",
            "Set thinking level",
            "Switch theme",
            "Show authentication methods",
        } <= titles
        assert {
            "Screenshot",
            "Maximize",
            "Keys",
            "Quit",
            "Clear conversation",
        }.isdisjoint(titles)


@pytest.mark.parametrize("size", [(120, 40), (60, 20)])
async def test_palette_width_matches_menu_width(
    size: tuple[int, int],
) -> None:
    from gemini_cli.cli.tui.app import GeminiApp

    app = GeminiApp(FakeRuntime())

    async with app.run_test(size=size) as pilot:
        await pilot.pause()
        await pilot.press("ctrl+p")
        await pilot.pause()
        assert isinstance(app.screen, CommandPalette)
        palette_input = app.screen.query_one("#--input")
        palette_width = palette_input.region.width
        palette_left = palette_input.region.x
        palette_right = palette_input.region.right

        await pilot.press("escape")
        await pilot.pause()
        app.push_screen(
            MenuScreen(
                [MenuOption("one", "First", "one")],
                "Models:",
                app._theme,
            )
        )
        await pilot.pause()
        menu = app.screen.query_one("#menu")
        assert palette_width == menu.region.width
        assert palette_left == menu.region.x
        assert palette_right == menu.region.right
        assert palette_width < app.size.width
        assert palette_left > 0
        assert palette_right < app.size.width


async def test_palette_fits_compact_viewport() -> None:
    from gemini_cli.cli.tui.app import GeminiApp

    app = GeminiApp(FakeRuntime())

    async with app.run_test(size=(60, 20)) as pilot:
        await pilot.pause()
        await pilot.press("ctrl+p")
        await pilot.pause()
        assert isinstance(app.screen, CommandPalette)
        assert app.screen.region.width <= app.size.width
        assert app.screen.region.height <= app.size.height
        widgets = [app.screen, *app.screen.query("*")]
        assert all(widget.styles.scrollbar_visibility == "hidden" for widget in widgets)
        assert all(widget.styles.scrollbar_size_vertical == 0 for widget in widgets)
        assert all(widget.styles.scrollbar_size_horizontal == 0 for widget in widgets)
        await pilot.press("escape")
        await pilot.pause()
