"""Responsive layout tests for the Textual terminal UI."""

from __future__ import annotations

from pathlib import Path

import pytest

from gemini_cli.cli.session_options import MenuOption
from gemini_cli.cli.tui.layout import (
    COMPACT_MAX_HEIGHT,
    COMPACT_MAX_WIDTH,
    LOGO_MIN_WIDTH,
    viewport_layout,
)
from gemini_cli.cli.tui.widgets import (
    ApprovalScreen,
    Logo,
    MenuScreen,
    PanelScreen,
    StatusBar,
)
from tests.unit.cli.test_repl import FakeRuntime


@pytest.fixture(autouse=True)
def _isolate_project_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Never modify the checkout's real ``.env`` from presentation tests."""
    monkeypatch.chdir(tmp_path)


def test_viewport_layout_breakpoints() -> None:
    roomy = viewport_layout(120, 40)
    assert roomy.compact is False
    assert roomy.show_logo is True

    boundary = viewport_layout(COMPACT_MAX_WIDTH, COMPACT_MAX_HEIGHT)
    assert boundary.compact is False
    assert boundary.show_logo is True

    narrow = viewport_layout(COMPACT_MAX_WIDTH - 1, 40)
    assert narrow.compact is True
    assert narrow.show_logo is True

    too_narrow = viewport_layout(LOGO_MIN_WIDTH - 1, 40)
    assert too_narrow.compact is True
    assert too_narrow.show_logo is False

    short = viewport_layout(120, COMPACT_MAX_HEIGHT - 1)
    assert short.compact is True
    assert short.show_logo is True


async def test_roomy_terminal_keeps_framed_status_line() -> None:
    from gemini_cli.cli.tui.app import GeminiApp

    app = GeminiApp(FakeRuntime())

    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        status = app.query_one(StatusBar)
        logo = app.query_one(Logo)
        conversation = app.query_one("#conversation")
        assert status.display is True
        assert status.compact is False
        assert status.region.height == 3
        assert status.styles.border_top[0] == "round"
        assert status.styles.padding.top == 0
        assert status.styles.padding.left == 1
        assert logo.parent is conversation
        assert logo.display is True
        assert conversation.region.height >= 32


async def test_small_terminal_uses_compact_layout() -> None:
    from gemini_cli.cli.tui.app import GeminiApp

    app = GeminiApp(FakeRuntime())

    async with app.run_test(size=(60, 20)) as pilot:
        await pilot.pause()
        status = app.query_one(StatusBar)
        assert status.compact is True
        assert "context: 12.5%" in status.plain
        assert status.region.height == 3
        assert status.styles.border_top[0] == "round"
        assert app.query_one(Logo).display is False
        assert app.query_one("#conversation").region.height >= 13


async def test_resize_updates_compact_layout() -> None:
    from gemini_cli.cli.tui.app import GeminiApp

    app = GeminiApp(FakeRuntime())

    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        status = app.query_one(StatusBar)
        logo = app.query_one(Logo)
        assert status.compact is False
        assert logo.display is True

        await pilot.resize_terminal(80, 24)
        await pilot.pause()
        assert status.compact is True
        assert logo.display is True

        await pilot.resize_terminal(60, 20)
        await pilot.pause()
        assert logo.display is False

        await pilot.resize_terminal(120, 40)
        await pilot.pause()
        assert status.compact is False
        assert logo.display is True


async def test_resize_while_modal_is_open_updates_base_layout() -> None:
    from gemini_cli.cli.tui.app import GeminiApp

    app = GeminiApp(FakeRuntime())

    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        await pilot.press("f3")
        await pilot.pause()
        assert isinstance(app.screen, PanelScreen)
        assert "compact" not in app.screen.classes

        await pilot.resize_terminal(60, 20)
        await pilot.pause()
        assert isinstance(app.screen, PanelScreen)
        assert "compact" in app.screen.classes

        await pilot.press("escape")
        await pilot.pause()
        assert len(app.screen_stack) == 1
        assert "compact" in app.screen.classes
        assert "hide-logo" in app.screen.classes
        assert app.query_one(StatusBar).compact is True
        assert app.query_one(Logo).display is False


async def test_compact_workspace_panel_stays_within_viewport() -> None:
    from gemini_cli.cli.tui.app import GeminiApp
    from gemini_cli.cli.tui.composer import TuiComposer

    app = GeminiApp(FakeRuntime())

    async with app.run_test(size=(60, 20)) as pilot:
        await pilot.pause()
        prompt = app.query_one("#prompt", TuiComposer)
        prompt.value = "/context"
        await pilot.press("enter")
        await app.workers.wait_for_complete()
        await pilot.pause()

        assert isinstance(app.screen, PanelScreen)
        panel = app.screen.query_one("#panel")
        assert panel.region.height <= app.size.height
        assert panel.region.bottom <= app.size.height
        assert panel.region.width <= app.size.width
        assert "CONTEXT" in app.screen.query_one("#panel-content").render().plain


async def test_menu_modal_fits_small_terminal() -> None:
    from gemini_cli.cli.tui.app import GeminiApp

    app = GeminiApp(FakeRuntime())
    options = [
        MenuOption(f"item-{index}", f"Description {index}", f"value-{index}")
        for index in range(20)
    ]

    async with app.run_test(size=(60, 20)) as pilot:
        await pilot.pause()
        app.push_screen(MenuScreen(options, "Models:", app._theme))
        await pilot.pause()

        menu = app.screen.query_one("#menu")
        assert menu.region.width <= app.size.width
        assert menu.region.height <= app.size.height
        assert menu.region.right <= app.size.width
        assert menu.region.bottom <= app.size.height


async def test_approval_modal_fits_small_terminal() -> None:
    from gemini_cli.cli.tui.app import GeminiApp

    app = GeminiApp(FakeRuntime())

    async with app.run_test(size=(60, 20)) as pilot:
        await pilot.pause()
        app.push_screen(
            ApprovalScreen(
                "Run a shell command",
                "high",
                "\n".join(f"detail line {index}" for index in range(30)),
            )
        )
        await pilot.pause()

        approval = app.screen.query_one("#approval")
        assert approval.region.width <= app.size.width
        assert approval.region.height <= app.size.height
        assert approval.region.right <= app.size.width
        assert approval.region.bottom <= app.size.height
