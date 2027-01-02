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
        conversation = app.query_one("#conversation")
        logo = app.query_one(Logo)
        status = app.query_one(StatusBar)
        spacer = app.query_one("#status-spacer")
        assert logo.parent is conversation
        assert next(iter(conversation.children)) is logo
        assert list(app.query(RoleBar)) == []
        assert list(app.query(ContextPanel)) == []
        assert status.region.height == 3
        assert status.styles.border_top[0] == "round"
        assert status.region.y == spacer.region.y
        assert status.region.y >= logo.region.bottom
        assert conversation.region.height >= 32


async def test_f2_toggles_statistics_bar(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from gemini_cli.cli.tui.app import GeminiApp

    monkeypatch.delenv("GEMINI_STATS_ENABLED", raising=False)
    runtime = FakeRuntime()
    app = GeminiApp(runtime)

    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        status = app.query_one(StatusBar)
        spacer = app.query_one("#status-spacer")
        conversation = app.query_one("#conversation")
        normal_height = conversation.region.height

        await pilot.press("f2")
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert "hide-stats" in app.screen.classes
        assert status.display is False
        assert spacer.display is False
        assert conversation.region.height == normal_height
        assert runtime.settings.stats_enabled is False

        await pilot.press("f2")
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert "hide-stats" not in app.screen.classes
        assert status.display is True
        assert spacer.display is True
        assert status.region.y == spacer.region.y
        assert runtime.settings.stats_enabled is True


async def test_hidden_statistics_survive_resize() -> None:
    from gemini_cli.cli.tui.app import GeminiApp

    app = GeminiApp(FakeRuntime())

    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        await pilot.press("f2")
        await app.workers.wait_for_complete()
        await pilot.pause()

        await pilot.resize_terminal(80, 24)
        await pilot.pause()
        assert "hide-stats" in app.screen.classes
        assert app.query_one(StatusBar).display is False


async def test_f2_reenables_statistics_disabled_by_command() -> None:
    from gemini_cli.cli.tui.app import GeminiApp

    runtime = FakeRuntime()
    app = GeminiApp(runtime)

    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        composer = app.query_one("#prompt")
        composer.value = "/stats"
        await pilot.pause()
        await pilot.press("enter")
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert runtime.settings.stats_enabled is False
        assert app.query_one(StatusBar).display is False

        await pilot.press("f2")
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert runtime.settings.stats_enabled is True
        assert app.query_one(StatusBar).display is True
        assert app.query_one("#status-spacer").display is True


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
        assert "Toggle statistics bar" in body

        await pilot.press("escape")
        await pilot.pause()
        assert len(app.screen_stack) == 1


async def test_logo_scrolls_with_conversation_history() -> None:
    from gemini_cli.cli.tui.app import GeminiApp

    app = GeminiApp(FakeRuntime())

    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        conversation = app.query_one("#conversation")
        logo = app.query_one(Logo)
        assert logo.display is True
        assert logo.region.y >= conversation.region.y

        for index in range(30):
            app._write_info(f"history entry {index} " + "text " * 20)
        await pilot.pause()
        conversation.scroll_end(animate=False)
        await pilot.pause()
        assert conversation.scroll_y > 0
        assert logo.region.bottom <= conversation.region.y


async def test_status_bar_sticks_to_top_while_scrolling() -> None:
    from gemini_cli.cli.tui.app import GeminiApp

    app = GeminiApp(FakeRuntime())

    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        conversation = app.query_one("#conversation")
        logo = app.query_one(Logo)
        status = app.query_one(StatusBar)
        spacer = app.query_one("#status-spacer")
        assert status.region.y == spacer.region.y
        assert status.region.y >= logo.region.bottom

        for index in range(60):
            app._write_info(f"history entry {index} " + "text " * 20)
        await pilot.pause()
        await pilot.pause()
        conversation.scroll_end(animate=False)
        await pilot.pause()
        await pilot.pause()

        assert conversation.scroll_y > 8
        assert logo.region.bottom <= conversation.region.y
        assert status.display is True
        assert status.styles.border_top[0] == "round"
        assert status.region.y == conversation.region.y
        assert status.region.x == conversation.region.x
        assert status.region.width == conversation.region.width

        for _ in range(3):
            conversation.scroll_to(y=0, animate=False)
            await pilot.pause()
            await pilot.pause()
        assert not app._detached_messages
        conversation.scroll_to(y=0, animate=False)
        await pilot.pause()
        assert status.region.y == spacer.region.y
        assert status.region.y >= logo.region.bottom


async def test_history_is_bounded_and_restored_at_the_top() -> None:
    from gemini_cli.cli.tui.app import GeminiApp

    app = GeminiApp(FakeRuntime())
    app._mounted_message_limit = 4
    app._history_restore_batch = 2

    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        for index in range(6):
            details = "\n\n".join(f"detail {line}" for line in range(20))
            app._write_user(f"message {index}\n\n{details}")
        await pilot.pause()
        transcript = list(app.transcript)
        conversation = app.query_one("#conversation")

        assert len(app._message_views) == 4
        assert len(app._detached_messages) == 3
        assert len(transcript) == 7

        for expected_detached in (1, 0):
            conversation.scroll_to(y=0, animate=False)
            await pilot.pause()
            await pilot.pause()
            await pilot.pause()
            await app.workers.wait_for_complete()
            assert len(app._detached_messages) == expected_detached
            assert conversation.scroll_y > 0

        conversation.scroll_to(y=0, animate=False)
        await pilot.pause()
        restored_text = [getattr(view, "plain", "") for view in app._message_views]
        assert len(app._message_views) == 7
        assert any("Can I help you today?" in text for text in restored_text)
        assert [
            text.split("\n", 1)[0] for text in restored_text if text.startswith("User:")
        ] == [f"User: message {index}" for index in range(6)]
        assert app.transcript == transcript


async def test_returning_to_tail_trims_restored_history() -> None:
    from gemini_cli.cli.tui.app import GeminiApp

    app = GeminiApp(FakeRuntime())
    app._mounted_message_limit = 4
    app._history_restore_batch = 2

    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        for index in range(6):
            details = "\n\n".join(f"detail {line}" for line in range(20))
            app._write_user(f"message {index}\n\n{details}")
        await pilot.pause()
        transcript = list(app.transcript)
        conversation = app.query_one("#conversation")

        for _ in range(3):
            conversation.scroll_to(y=0, animate=False)
            await pilot.pause()
            await app.workers.wait_for_complete()
            await pilot.pause()
        assert len(app._message_views) == 7
        assert not app._detached_messages

        conversation.scroll_end(animate=False)
        await pilot.pause()
        await pilot.pause()

        assert len(app._message_views) == 4
        assert len(app._detached_messages) == 3
        assert app.transcript == transcript


async def test_new_message_after_restore_reapplies_mounted_limit() -> None:
    from gemini_cli.cli.tui.app import GeminiApp

    app = GeminiApp(FakeRuntime())
    app._mounted_message_limit = 4
    app._history_restore_batch = 2

    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        for index in range(6):
            details = "\n\n".join(f"detail {line}" for line in range(20))
            app._write_user(f"message {index}\n\n{details}")
        await pilot.pause()
        conversation = app.query_one("#conversation")

        for _ in range(3):
            conversation.scroll_to(y=0, animate=False)
            await pilot.pause()
            await app.workers.wait_for_complete()
            await pilot.pause()
        assert len(app._message_views) == 7

        app._write_user("fresh message")
        await pilot.pause()

        assert len(app._message_views) == 4
        assert len(app._detached_messages) == 4


async def test_scroll_to_end_is_coalesced_and_respects_manual_scrolling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from gemini_cli.cli.tui.app import GeminiApp

    app = GeminiApp(FakeRuntime())

    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        conversation = app.query_one("#conversation")
        calls = 0

        def scroll_end(*, animate: bool = False) -> None:
            nonlocal calls
            calls += 1

        monkeypatch.setattr(conversation, "scroll_end", scroll_end)
        for _ in range(20):
            app._scroll_to_end()
        await pilot.pause()
        assert calls == 1

        app._follow_tail = False
        app._scroll_to_end()
        await pilot.pause()
        assert calls == 1


async def test_all_scrollbars_are_hidden_without_disabling_scrolling() -> None:
    from gemini_cli.cli.tui.app import GeminiApp

    app = GeminiApp(FakeRuntime())

    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        for index in range(30):
            app._write_info(f"history {index}")
        await pilot.pause()
        conversation = app.query_one("#conversation")

        widgets = [app.screen, *app.screen.query("*")]
        assert all(widget.styles.scrollbar_visibility == "hidden" for widget in widgets)
        assert all(widget.styles.scrollbar_size_vertical == 0 for widget in widgets)
        assert all(widget.styles.scrollbar_size_horizontal == 0 for widget in widgets)
        assert conversation.show_vertical_scrollbar is True

        conversation.scroll_to(y=10, animate=False)
        await pilot.pause()
        assert conversation.scroll_y > 0


async def test_clear_remounts_logo_and_status_spacer_at_top() -> None:
    from gemini_cli.cli.tui.app import GeminiApp

    app = GeminiApp(FakeRuntime())

    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        conversation = app.query_one("#conversation")
        app._write_info("old conversation entry")
        await pilot.pause()

        await pilot.press("slash", "c", "l", "e", "a", "r", "enter")
        await app.workers.wait_for_complete()
        await pilot.pause()
        await pilot.pause()
        logos = list(app.query(Logo))
        children = list(conversation.children)
        assert len(logos) == 1
        assert logos[0].parent is conversation
        assert children[0] is logos[0]
        assert children[1].id == "status-spacer"
        assert logos[0].display is True
        assert not app._message_views
        assert not app._detached_messages
        status = app.query_one(StatusBar)
        spacer = app.query_one("#status-spacer")
        assert status.region.y == spacer.region.y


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
