"""Tests for slash-command autocomplete in the Textual TUI."""

from __future__ import annotations

from pathlib import Path

import pytest

from gemini_cli.cli.slash_commands import complete_slash
from gemini_cli.cli.tui.completion import SlashCompletionMenu
from gemini_cli.cli.tui.composer import TuiComposer
from gemini_cli.cli.tui.widgets import PanelScreen
from tests.unit.cli.test_repl import FakeRuntime


@pytest.fixture(autouse=True)
def _isolate_project_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Never modify the checkout's real ``.env`` from presentation tests."""
    monkeypatch.chdir(tmp_path)


def _set_text(composer: TuiComposer, text: str) -> None:
    composer.load_text(text)
    composer.move_cursor((text.count("\n"), len(text.rsplit("\n", maxsplit=1)[-1])))


def test_complete_slash_lists_commands_and_honors_limit() -> None:
    all_commands = complete_slash("/", limit=20)
    assert [item.label for item in all_commands][:4] == [
        "/help",
        "/model",
        "/role",
        "/thinking",
    ]
    assert complete_slash("/", limit=3) == all_commands[:3]


def test_complete_slash_matches_prefixes_and_aliases() -> None:
    model = complete_slash("/mo")
    assert len(model) == 1
    assert model[0].label == "/model"
    assert model[0].replacement == "/model "

    ambiguous = complete_slash("/t")
    assert [item.label for item in ambiguous] == ["/thinking", "/theme"]

    alias = complete_slash("/?")
    assert len(alias) == 1
    assert alias[0].label == "/help"
    assert alias[0].replacement == "/help "

    no_argument = complete_slash("/ex")
    assert len(no_argument) == 1
    assert no_argument[0].label == "/exit"
    assert no_argument[0].replacement == "/exit"


def test_complete_slash_suggests_static_argument_choices() -> None:
    levels = {item.label for item in complete_slash("/thinking ")}
    assert {"auto", "minimal", "low", "medium", "high"} <= levels
    assert [item.label for item in complete_slash("/thinking h")] == ["high"]
    assert [item.label for item in complete_slash("/theme d")] == ["dark"]

    dark = complete_slash("/theme d")[0]
    assert dark.start == len("/theme ")
    assert dark.end == len("/theme d")
    assert dark.replacement == "dark"


def test_complete_slash_ignores_non_commands_and_extra_arguments() -> None:
    assert complete_slash("hello /mo") == ()
    assert complete_slash("/model ") == ()
    assert complete_slash("/theme dark extra") == ()
    assert complete_slash("/model\nfoo") == ()
    assert complete_slash("/the", fullscreen=False) == ()


async def test_typing_slash_opens_popup_above_composer() -> None:
    from gemini_cli.cli.tui.app import GeminiApp

    app = GeminiApp(FakeRuntime())

    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        composer = app.query_one("#prompt", TuiComposer)
        menu = app.query_one(SlashCompletionMenu)
        conversation = app.query_one("#conversation")
        normal_height = conversation.region.height

        await pilot.press("slash", "m")
        await pilot.pause()
        assert menu.display is True
        assert [item.label for item in menu.candidates] == ["/model"]
        assert menu.region.bottom <= composer.region.y
        assert menu.region.x == composer.region.x
        assert conversation.region.height == normal_height


async def test_arrow_navigation_tab_accepts_and_escape_dismisses() -> None:
    from gemini_cli.cli.tui.app import GeminiApp

    app = GeminiApp(FakeRuntime())

    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        composer = app.query_one("#prompt", TuiComposer)
        menu = app.query_one(SlashCompletionMenu)

        await pilot.press("slash", "t", "h")
        await pilot.pause()
        assert [item.label for item in menu.candidates] == ["/thinking", "/theme"]

        await pilot.press("down")
        await pilot.pause()
        assert menu.selected_index == 1

        await pilot.press("tab")
        await pilot.pause()
        assert composer.text == "/theme "
        assert composer.cursor_at_end_of_text is True
        assert menu.display is False

        _set_text(composer, "/th")
        await pilot.pause()
        assert menu.display is True
        await pilot.press("escape")
        await pilot.pause()
        assert composer.text == "/th"
        assert menu.display is False
        assert len(app.screen_stack) == 1


async def test_enter_still_executes_the_typed_command() -> None:
    from gemini_cli.cli.tui.app import GeminiApp

    app = GeminiApp(FakeRuntime())

    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        composer = app.query_one("#prompt", TuiComposer)
        menu = app.query_one(SlashCompletionMenu)

        _set_text(composer, "/context")
        await pilot.pause()
        assert menu.display is True

        await pilot.press("enter")
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert menu.display is False
        assert isinstance(app.screen, PanelScreen)
        assert composer.text == ""


async def test_argument_completion_and_typing_after_accept() -> None:
    from gemini_cli.cli.tui.app import GeminiApp

    app = GeminiApp(FakeRuntime())

    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        composer = app.query_one("#prompt", TuiComposer)
        menu = app.query_one(SlashCompletionMenu)

        _set_text(composer, "/thinking h")
        await pilot.pause()
        assert [item.label for item in menu.candidates] == ["high"]

        await pilot.press("tab")
        await pilot.pause()
        assert composer.text == "/thinking high"
        assert composer.cursor_at_end_of_text is True
        assert menu.display is False


async def test_moving_caret_away_from_end_dismisses_suggestions() -> None:
    from gemini_cli.cli.tui.app import GeminiApp

    app = GeminiApp(FakeRuntime())

    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        composer = app.query_one("#prompt", TuiComposer)
        menu = app.query_one(SlashCompletionMenu)

        _set_text(composer, "/model")
        await pilot.pause()
        assert menu.display is True

        composer.move_cursor((0, 2))
        await pilot.pause()
        assert menu.display is False
        assert composer.text == "/model"


async def test_suggestions_hide_for_plain_or_multiline_input() -> None:
    from gemini_cli.cli.tui.app import GeminiApp

    app = GeminiApp(FakeRuntime())

    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        composer = app.query_one("#prompt", TuiComposer)
        menu = app.query_one(SlashCompletionMenu)

        _set_text(composer, "hello /m")
        await pilot.pause()
        assert menu.display is False

        _set_text(composer, "/model\nmore")
        await pilot.pause()
        assert menu.display is False


async def test_compact_popup_is_limited_and_stays_on_screen() -> None:
    from gemini_cli.cli.tui.app import GeminiApp

    app = GeminiApp(FakeRuntime())

    async with app.run_test(size=(60, 20)) as pilot:
        await pilot.pause()
        composer = app.query_one("#prompt", TuiComposer)
        menu = app.query_one(SlashCompletionMenu)
        conversation = app.query_one("#conversation")
        normal_height = conversation.region.height

        _set_text(composer, "/")
        await pilot.pause()
        assert menu.display is True
        assert len(menu.candidates) == 3
        assert menu.region.width <= app.size.width
        assert menu.region.x >= 0
        assert menu.region.x + menu.region.width <= app.size.width
        assert menu.region.y >= 0
        assert menu.region.bottom <= composer.region.y
        assert conversation.region.height == normal_height
