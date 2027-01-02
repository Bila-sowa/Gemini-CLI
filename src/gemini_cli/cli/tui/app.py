"""Full-screen Textual terminal UI for the Gemini CLI.

The app owns the screen layout — logo, status bar, conversation, prompt, and
role footer — while the agent runtime stays in :mod:`gemini_cli.cli.runtime`.
Assistant turns stream into a scrollable conversation, and sensitive tool
calls open a modal confirmation screen.
"""

from __future__ import annotations

import asyncio
from collections.abc import Iterable
from typing import Any, ClassVar, Literal

from rich.text import Text
from textual import events
from textual.app import App, ComposeResult, SystemCommand
from textual.binding import BindingType
from textual.containers import VerticalScroll
from textual.screen import ModalScreen, Screen
from textual.widget import Widget
from textual.widgets import Static, TextArea

from gemini_cli.cli.command_arguments import (
    CommandArgumentError,
    parse_theme_argument,
)
from gemini_cli.cli.notices import thinking_unavailable_notice
from gemini_cli.cli.runtime import CliRuntime
from gemini_cli.cli.session_controller import (
    ChoicePrompt,
    ChoiceProvider,
    SessionController,
    persist_env_choice,
)
from gemini_cli.cli.session_options import (
    MenuOption,
    theme_options,
)
from gemini_cli.cli.slash_commands import (
    CommandAction,
    CommandProblem,
    SlashCompletion,
    complete_slash,
    format_command_problem,
    format_unexpected_argument,
    parse_slash_command,
    render_help,
    resolve_command,
)
from gemini_cli.cli.tui.activity import AgentMessageView
from gemini_cli.cli.tui.clipboard import (
    SELECTION_FALLBACK_FILE_NAME,
    copy_with_feedback,
)
from gemini_cli.cli.tui.completion import SlashCompletionMenu
from gemini_cli.cli.tui.composer import TuiComposer
from gemini_cli.cli.tui.layout import viewport_layout
from gemini_cli.cli.tui.markdown import MarkdownMessageView
from gemini_cli.cli.tui.palette import build_palette_actions
from gemini_cli.cli.tui.themes import (
    DEFAULT_THEME,
    THEMES,
    Theme,
    get_theme,
    to_textual_theme,
)
from gemini_cli.cli.tui.widgets import (
    ApprovalScreen,
    ConversationView,
    Logo,
    MenuScreen,
    MessageView,
    PanelScreen,
    StatusBar,
    WaitingIndicator,
    render_shortcuts_text,
    render_workspace_text,
)
from gemini_cli.cli.turn import TurnRunner
from gemini_cli.cli.waiting import WAITING_SHOW_DELAY
from gemini_cli.core.context_tracker import ContextWindowStatus
from gemini_cli.core.session import Session
from gemini_cli.core.streaming import AgentEventType
from gemini_cli.llm import ToolCallRequest, thinking_display
from gemini_cli.sandbox.approval import ApprovalDecision

DEFAULT_PROMPT_PLACEHOLDER = "Take your task"
STOP_PROMPT_PLACEHOLDER = "Gemini is responding — press Esc to stop"
TOOLS_PROMPT_PLACEHOLDER = "Running tools — press Esc to stop after they finish"
STOPPING_PROMPT_PLACEHOLDER = "Stopping…"
STOPPING_TOOLS_PROMPT_PLACEHOLDER = "Stopping after the current tool finishes…"
_MOUNTED_MESSAGE_LIMIT = 40
_HISTORY_RESTORE_BATCH = 10
_TAIL_THRESHOLD_ROWS = 2
_ROUTINE_COMMAND_MESSAGES = frozenset(
    {
        "Conversation cleared.",
        "Model unchanged.",
        "Role unchanged.",
        "Thinking level unchanged.",
    }
)
_ROUTINE_COMMAND_PREFIXES = (
    "Model:",
    "Role:",
    "Thinking:",
    "Stats:",
    "Theme:",
    "Saved GEMINI_",
)


def _is_routine_command_message(message: str) -> bool:
    """Return whether a command notice duplicates visible successful state."""
    return (
        message in _ROUTINE_COMMAND_MESSAGES
        or message.startswith(_ROUTINE_COMMAND_PREFIXES)
        or "supported model(s)" in message
    )


class _TuiChoiceProvider(ChoiceProvider):
    """Route shared selection requests into a Textual modal screen."""

    def __init__(self, app: GeminiApp) -> None:
        self._app = app

    async def choose(self, prompt: ChoicePrompt) -> MenuOption | None:
        screen = MenuScreen(prompt.options, prompt.title, self._app._theme)
        self._app._prepare_modal(screen)
        return await self._app.push_screen_wait(screen)


class GeminiApp(App[None]):
    """Terminal application matching the Gemini CLI mockups."""

    CSS = """
    Screen {
        background: $background;
        color: $text;
    }
    * {
        scrollbar-size: 0 0 !important;
        scrollbar-visibility: hidden !important;
    }
    #logo {
        width: 100%;
        height: 6;
        margin: 1 0 1 0;
    }
    Screen.hide-logo #logo {
        display: none;
    }
    #status {
        position: absolute;
        layer: overlay;
        height: 3;
        border: round $primary 30%;
        padding: 0 1;
        margin: 0 1;
        background: $background;
    }
    #status-spacer {
        height: 3;
    }
    Screen.hide-stats #status, Screen.hide-stats #status-spacer {
        display: none;
    }
    #conversation {
        height: 1fr;
        margin: 0 1;
        padding: 0;
        background: $background;
        scrollbar-size: 0 0;
    }
    #waiting {
        height: 1;
        margin: 0 1;
    }
    .message {
        width: 100%;
        height: auto;
        margin: 0 0 0 0;
    }
    #prompt {
        height: auto;
        min-height: 3;
        max-height: 9;
        border: round $primary 30%;
        margin: 0 1;
        padding: 0 1;
        background: $background;
        color: $text;
    }
    #prompt:focus {
        border: round $primary;
    }
    Screen.compact #prompt {
        max-height: 5;
    }
    #prompt:disabled {
        opacity: 60%;
    }
    #completions {
        display: none;
        position: absolute;
        layer: overlay;
        height: auto;
        border: round $primary 30%;
        background: $surface;
        padding: 0 1;
        text-wrap: nowrap;
        text-overflow: ellipsis;
        overflow: hidden;
    }
    ApprovalScreen {
        align: center middle;
        background: $background;
    }
    #approval {
        width: 90%;
        max-width: 72;
        height: auto;
        max-height: 85%;
        border: round $primary 30%;
        background: $surface;
        padding: 1 2;
    }
    Screen.compact #approval {
        padding: 0 1;
    }
    Screen.compact #approval-details {
        max-height: 5;
        overflow-y: auto;
    }
    #approval-title {
        height: auto;
        margin-bottom: 1;
    }
    #approval-action {
        height: auto;
    }
    #approval-details {
        height: auto;
        max-height: 8;
        overflow-y: auto;
        margin-bottom: 1;
    }
    #approval-buttons {
        height: auto;
        align: right middle;
    }
    #approval-buttons Button {
        margin-left: 2;
    }
    PanelScreen {
        align: center middle;
        background: $background;
    }
    #panel {
        width: 90%;
        max-width: 92;
        height: auto;
        max-height: 85%;
        border: round $primary 30%;
        background: $surface;
        padding: 1 2;
    }
    Screen.compact #panel {
        padding: 0 1;
    }
    #panel-title {
        height: auto;
        margin-bottom: 1;
    }
    #panel-body {
        height: auto;
        max-height: 28;
        background: $surface;
    }
    Screen.compact #panel-body {
        max-height: 10;
    }
    MenuScreen {
        align: center middle;
        background: $background;
    }
    #menu {
        width: 90%;
        max-width: 84;
        height: auto;
        max-height: 85%;
        border: round $primary 30%;
        background: $surface;
        padding: 1 2;
    }
    Screen.compact #menu {
        padding: 0 1;
    }
    #menu-title {
        height: auto;
        margin-bottom: 1;
    }
    #menu-list {
        height: auto;
        max-height: 18;
        background: $surface;
    }
    Screen.compact #menu-list {
        max-height: 10;
    }
    CommandPalette > Vertical {
        width: 90%;
        max-width: 84;
    }
    """

    BINDINGS: ClassVar[list[BindingType]] = [
        ("f1", "show_help", "Help"),
        ("f2", "toggle_stats", "Statistics"),
        ("f3", "show_workspace", "Workspace"),
        ("ctrl+q", "quit", "Quit"),
        ("escape", "stop_generation", "Stop"),
    ]

    def __init__(
        self,
        runtime: CliRuntime,
        *,
        bridge: TuiApprovalBridge | None = None,
        theme: Theme = DEFAULT_THEME,
        waiting_delay: float = WAITING_SHOW_DELAY,
    ) -> None:
        super().__init__()
        self._controller = SessionController(
            runtime,
            approval_callback=bridge,
        )
        self._bridge = bridge
        self._theme = theme
        self._waiting_delay = waiting_delay
        self._turn_active = False
        self._turn_runner: TurnRunner | None = None
        self._compact = False
        self._sticky_ready = False
        self._completion_candidates: tuple[SlashCompletion, ...] = ()
        self._completion_index = 0
        self._suppressed_completion_text: str | None = None
        self.transcript: list[str] = []
        self._message_views: list[Widget] = []
        self._detached_messages: list[Widget] = []
        self._mounted_message_limit = _MOUNTED_MESSAGE_LIMIT
        self._history_restore_batch = _HISTORY_RESTORE_BATCH
        self._restoring_history = False
        self._follow_tail = True
        self._scroll_pending = False
        self._chooser = _TuiChoiceProvider(self)

    @property
    def runtime(self) -> CliRuntime:
        """Return the active runtime, including after a rebuild."""
        return self._controller.runtime

    @property
    def session(self) -> Session:
        """Return the active conversation owned by the controller."""
        return self._controller.session

    def compose(self) -> ComposeResult:
        with ConversationView(
            id="conversation",
            on_scroll=self._on_conversation_scroll,
        ):
            yield Logo()
            yield Static(id="status-spacer")
        yield StatusBar()
        yield TuiComposer(
            placeholder=DEFAULT_PROMPT_PLACEHOLDER,
            id="prompt",
            key_interceptor=self._handle_completion_key,
        )
        yield SlashCompletionMenu()

    def on_mount(self) -> None:
        for theme in THEMES.values():
            self.register_theme(to_textual_theme(theme))
        self._apply_theme()
        self._apply_viewport_layout(self.size.width, self.size.height)
        self._refresh_status()
        self._warn_if_thinking_unavailable()
        self._write_assistant("Can I help you today?")
        self._sticky_ready = True
        self.call_after_refresh(self._position_sticky_status)
        self.query_one("#prompt", TuiComposer).focus()

    def on_resize(self, event: events.Resize) -> None:
        """Recompute compact layout classes when the terminal is resized."""
        if not self.screen.is_mounted:
            return
        self._apply_viewport_layout(event.size.width, event.size.height)

    def _apply_viewport_layout(self, width: int, height: int) -> None:
        layout = viewport_layout(width, height)
        self._compact = layout.compact
        base = self.default_screen
        base.set_class(layout.compact, "compact")
        base.set_class(not layout.show_logo, "hide-logo")
        base.set_class(
            not self.runtime.settings.stats_enabled,
            "hide-stats",
        )
        for screen in self.screen_stack:
            if screen is not base:
                screen.set_class(layout.compact, "compact")
        self.query_one(StatusBar).set_compact(layout.compact)
        if self._completion_candidates:
            self._refresh_completions()
            self.call_after_refresh(self._position_completion_menu)
        if self._sticky_ready:
            self.call_after_refresh(self._position_sticky_status)

    def _on_conversation_scroll(self) -> None:
        """Track tail following and restore older messages at the top edge."""
        conversation = self.query_one("#conversation", VerticalScroll)
        self._follow_tail = (
            conversation.scroll_y >= conversation.max_scroll_y - _TAIL_THRESHOLD_ROWS
        )
        trimmed = False
        if (
            self._follow_tail
            and len(self._message_views) > self._mounted_message_limit
            and not self._restoring_history
        ):
            trimmed = self._trim_mounted_history() > 0
            if trimmed:
                self._scroll_to_end()
        self._queue_sticky_status_update()
        if (
            not trimmed
            and conversation.scroll_y <= 0
            and self._detached_messages
            and not self._restoring_history
        ):
            self.run_worker(
                self._restore_older_messages(),
                group="history-restore",
                exclusive=True,
            )

    def _trim_mounted_history(self) -> int:
        """Detach the oldest mounted messages back down to the limit."""
        removed = 0
        while len(self._message_views) > self._mounted_message_limit:
            oldest = self._message_views.pop(0)
            self._detached_messages.append(oldest)
            oldest.remove()
            removed += 1
        return removed

    def _track_message(self, view: Widget) -> None:
        """Keep the mounted transcript bounded without discarding history."""
        self._message_views.append(view)
        self._trim_mounted_history()

    def _apply_history_theme(self, view: Widget) -> None:
        """Bring a detached message up to date before restoring it."""
        if isinstance(view, AgentMessageView | MarkdownMessageView):
            view.apply_theme(self._theme)
        elif isinstance(view, MessageView):
            view.apply_theme(self._theme.muted)

    async def _restore_older_messages(self) -> None:
        """Mount one older batch while preserving the user's scroll anchor."""
        if self._restoring_history or not self._detached_messages:
            return
        self._restoring_history = True
        try:
            conversation = self.query_one("#conversation", VerticalScroll)
            first = self._message_views[0] if self._message_views else None
            old_content_height = conversation.virtual_size.height
            old_scroll_y = conversation.scroll_y
            batch = self._detached_messages[-self._history_restore_batch :]
            for view in batch:
                self._apply_history_theme(view)
            await conversation.mount_all(batch, before=first)
            del self._detached_messages[-len(batch) :]
            self._message_views[:0] = batch
            # Restored Markdown views finish layout over more than one refresh.
            # Wait for the content height to settle before measuring it so the
            # scroll correction is deterministic across Python/Textual timings.
            previous_height = conversation.virtual_size.height
            stable_checks = 0
            for _ in range(12):
                await conversation.wait_for_refresh()
                height = conversation.virtual_size.height
                if height == previous_height:
                    stable_checks += 1
                    if stable_checks >= 3:
                        break
                else:
                    previous_height = height
                    stable_checks = 0
            if first is not None and conversation.scroll_y == old_scroll_y:
                added_height = conversation.virtual_size.height - old_content_height
                conversation.scroll_to(
                    y=old_scroll_y + max(0, added_height),
                    animate=False,
                )
            self._queue_sticky_status_update()
        finally:
            self._restoring_history = False

    def _queue_sticky_status_update(self) -> None:
        if self._sticky_ready:
            self.call_after_refresh(self._position_sticky_status)

    def _position_sticky_status(self) -> None:
        if not self._sticky_ready:
            return
        conversation = self.query_one("#conversation", VerticalScroll)
        if conversation.region.width <= 0:
            return
        spacer = self.query_one("#status-spacer", Static)
        status = self.query_one(StatusBar)
        natural_y = spacer.region.y if spacer.display else conversation.region.y
        max_y = max(conversation.region.y, conversation.region.bottom - 3)
        y = min(max(conversation.region.y, natural_y), max_y)
        status.styles.width = conversation.region.width
        status.styles.offset = (conversation.region.x, y)

    def on_text_area_changed(self, event: TextArea.Changed) -> None:
        """Update slash-command suggestions as the composer changes."""
        composer = self.query_one("#prompt", TuiComposer)
        if event.text_area is not composer:
            return
        if self._suppressed_completion_text is not None:
            suppressed = self._suppressed_completion_text
            self._suppressed_completion_text = None
            if composer.text == suppressed:
                self._hide_completions()
                return
        self._refresh_completions()

    def on_text_area_selection_changed(
        self,
        event: TextArea.SelectionChanged,
    ) -> None:
        """Dismiss stale suggestions when the caret leaves the command end."""
        composer = self.query_one("#prompt", TuiComposer)
        if event.text_area is not composer:
            return
        if self._completion_candidates:
            self._refresh_completions()

    def _refresh_completions(self) -> None:
        composer = self.query_one("#prompt", TuiComposer)
        if (
            self._turn_active
            or composer.disabled
            or not composer.cursor_at_end_of_text
            or composer.selected_text
        ):
            self._hide_completions()
            return
        limit = 3 if self._compact else 6
        candidates = complete_slash(composer.text, fullscreen=True, limit=limit)
        if not candidates:
            self._hide_completions()
            return
        self._completion_candidates = candidates
        self._completion_index = 0
        self.query_one(SlashCompletionMenu).show_candidates(candidates, 0)
        self._position_completion_menu()
        self.call_after_refresh(self._position_completion_menu)

    def _position_completion_menu(self) -> None:
        if not self._completion_candidates:
            return
        composer = self.query_one("#prompt", TuiComposer)
        width = composer.region.width
        if width <= 0:
            return
        height = len(self._completion_candidates) + 2
        menu = self.query_one(SlashCompletionMenu)
        menu.styles.width = min(64, width)
        menu.styles.height = height
        menu.styles.offset = (
            composer.region.x,
            max(0, composer.region.y - height),
        )

    def _hide_completions(self) -> None:
        self._completion_candidates = ()
        self._completion_index = 0
        if self.screen.is_mounted:
            self.query_one(SlashCompletionMenu).hide_menu()

    def _handle_completion_key(self, key: str) -> bool:
        if not self._completion_candidates:
            return False
        if key == "down":
            self._move_completion(1)
            return True
        if key == "up":
            self._move_completion(-1)
            return True
        if key == "tab":
            self._accept_completion()
            return True
        if key == "escape":
            self._hide_completions()
            return True
        return False

    def _move_completion(self, delta: int) -> None:
        count = len(self._completion_candidates)
        if not count:
            return
        self._completion_index = (self._completion_index + delta) % count
        self.query_one(SlashCompletionMenu).set_selected(self._completion_index)

    def _accept_completion(self) -> None:
        if not self._completion_candidates:
            return
        candidate = self._completion_candidates[self._completion_index]
        composer = self.query_one("#prompt", TuiComposer)
        updated = (
            composer.text[: candidate.start]
            + candidate.replacement
            + composer.text[candidate.end :]
        )
        self._hide_completions()
        self._suppressed_completion_text = updated
        composer.focus()
        composer.load_text(updated)
        composer.move_cursor(
            (updated.count("\n"), len(updated.rsplit("\n", maxsplit=1)[-1]))
        )

    def on_tui_composer_submitted(self, event: TuiComposer.Submitted) -> None:
        self._hide_completions()
        self._suppressed_completion_text = None
        message = event.value.strip()
        event.composer.value = ""
        if not message:
            return
        self._write_user(message)
        if message.startswith("/"):
            self.run_worker(
                self._handle_slash(message),
                group="ui",
                exclusive=True,
            )
            return
        self.run_worker(
            self._run_turn(message),
            group="agent",
            exclusive=True,
        )

    def on_text_selected(self, event: events.TextSelected) -> None:
        """Copy a finished mouse selection and confirm it with a toast.

        Textual posts ``TextSelected`` on mouse release, including for a plain
        click that cleared the previous selection, so empty selections are
        ignored. Copying runs in a worker because a native helper can take up
        to its timeout and must not stall the message pump.
        """
        text = self.screen.get_selected_text()
        if not text or not text.strip():
            return
        self.run_worker(
            copy_with_feedback(
                self,
                text,
                label="Selection",
                fallback_file_name=SELECTION_FALLBACK_FILE_NAME,
            ),
            group="clipboard",
        )

    async def close_runtime(self) -> None:
        """Release the runtime currently owned by the application."""
        await self._controller.close()

    async def request_approval(
        self,
        action_description: str,
        risk_level: str,
        details: str,
    ) -> bool:
        """Show the approval modal and return the user's decision."""
        screen = ApprovalScreen(
            action_description,
            risk_level,
            details,
            theme=self._theme,
            stop_callback=self._request_stop,
        )
        self._prepare_modal(screen)
        return await self.push_screen_wait(screen)

    def _write_command_notices(self, messages: Iterable[str]) -> None:
        """Keep actionable notices without logging routine success chatter."""
        for message in messages:
            if not _is_routine_command_message(message):
                self._write_info(message)

    async def _handle_slash(self, message: str) -> None:
        command = parse_slash_command(message)
        if command is None:
            return
        resolution = resolve_command(command)
        if isinstance(resolution, CommandProblem):
            self._write_info(format_command_problem(resolution))
            return

        spec = resolution.spec
        unexpected = format_unexpected_argument(spec, resolution.argument)
        if unexpected is not None:
            self._write_info(unexpected)
            return

        if spec.action is CommandAction.THEME:
            await self._handle_theme(resolution.argument)
            return

        result = await self._controller.execute(
            resolution,
            chooser=self._chooser,
            fullscreen=True,
        )
        if result.session_cleared:
            self.workers.cancel_group(self, "history-restore")
            self._message_views.clear()
            self._detached_messages.clear()
            self._restoring_history = False
            self._follow_tail = True
            conversation = self.query_one("#conversation", VerticalScroll)
            await conversation.remove_children()
            logo = Logo()
            logo.apply_theme(self._theme)
            await conversation.mount(logo)
            await conversation.mount(Static(id="status-spacer"))
            self._queue_sticky_status_update()
        self._write_command_notices(result.messages)
        if result.stats_enabled is not None:
            self.screen.set_class(not result.stats_enabled, "hide-stats")
            self._refresh_status()
            self._queue_sticky_status_update()
        if result.context_status is not None:
            self.action_show_workspace(result.context_status)
        if result.session_cleared or result.runtime_changed:
            self._refresh_status()
        if result.exit_requested:
            self.exit()

    async def _handle_theme(self, argument: str) -> None:
        if argument:
            await self._apply_theme_argument(argument)
            return
        screen = MenuScreen(theme_options(), "Themes:", self._theme)
        self._prepare_modal(screen)
        selected = await self.push_screen_wait(screen)
        if selected is not None:
            await self._set_theme(selected.value)

    def _warn_if_thinking_unavailable(self) -> None:
        """Explain why the active thinking level has no effect."""
        notice = thinking_unavailable_notice(
            self.runtime.settings.model,
            self.runtime.settings.thinking_level,
        )
        if notice is not None:
            self._write_info(notice)

    async def _apply_theme_argument(self, raw: str) -> None:
        """Apply a theme supplied directly on the command line."""
        try:
            value = parse_theme_argument(raw)
        except CommandArgumentError as exc:
            self._write_info(f"Error: {exc}")
            return
        await self._set_theme(value)

    async def _run_turn(self, message: str) -> None:
        self._hide_completions()
        prompt = self.query_one("#prompt", TuiComposer)
        prompt.disabled = True
        self._turn_active = True
        prompt.placeholder = STOP_PROMPT_PLACEHOLDER
        conversation = self.query_one("#conversation", VerticalScroll)
        view = AgentMessageView(
            "✦: ",
            self._theme.assistant_color,
            theme=self._theme,
        )
        indicator = WaitingIndicator(self._theme, show_delay=self._waiting_delay)

        def cancel_turn() -> None:
            self.workers.cancel_group(self, "agent")

        runner = TurnRunner(
            self.runtime.agent,
            self.session,
            message,
            cancel=cancel_turn,
        )
        self._turn_runner = runner
        stopped = False
        try:
            await conversation.mount(view)
            self._track_message(view)
            await conversation.mount(indicator)
            indicator.show()
            async for event in runner.events():
                # Clear the spinner before rendering anything so streamed text
                # is never interleaved with terminal animation.
                indicator.hide()
                if event.event_type is AgentEventType.TEXT_CHUNK:
                    await view.append_text(str(event.data))
                    self._scroll_to_end()
                elif event.event_type is AgentEventType.THINKING:
                    await view.append_thought(str(event.data))
                    self._scroll_to_end()
                elif event.event_type is AgentEventType.ERROR:
                    await view.add_error(str(event.data))
                    self._scroll_to_end()
                elif event.event_type is AgentEventType.DONE:
                    await view.finish()
                    break

                if event.event_type is AgentEventType.TOOL_CALL_START:
                    call = (
                        event.data if isinstance(event.data, ToolCallRequest) else None
                    )
                    await view.start_tool(call, event.metadata)
                    self._scroll_to_end()
                    if not runner.stop_requested:
                        prompt.placeholder = TOOLS_PROMPT_PLACEHOLDER
                elif event.event_type is AgentEventType.TOOL_CALL_END:
                    view.finish_tool(event.data, event.metadata)
                    self._scroll_to_end()

                if runner.waiting:
                    prompt.placeholder = STOP_PROMPT_PLACEHOLDER
                    indicator.show()
        except asyncio.CancelledError:
            stopped = runner.stopped or runner.stop_requested
            raise
        finally:
            if stopped:
                view.mark_stopped()
            await view.finish()
            indicator.hide()
            if indicator.is_mounted:
                await indicator.remove()
            self._turn_active = False
            self._turn_runner = None
            prompt.placeholder = DEFAULT_PROMPT_PLACEHOLDER
            prompt.disabled = False
            prompt.focus()
            self.transcript.append(view.plain)
            if stopped:
                self._write_info("Generation stopped.")
            self._refresh_status()

    async def _set_theme(self, name: str) -> None:
        """Apply and persist a theme selected from the menu."""
        self._theme = get_theme(name)
        self._apply_theme()
        await self._refresh_messages()
        notices = (
            *persist_env_choice("GEMINI_THEME", self._theme.name),
            f"Theme: {self._theme.name}",
        )
        self._write_command_notices(notices)

    def _apply_theme(self) -> None:
        self.theme = f"gemini-{self._theme.name}"
        for logo in self.query(Logo):
            logo.apply_theme(self._theme)
        self.query_one(SlashCompletionMenu).apply_theme(self._theme)
        self._refresh_status()

    def _refresh_status(self) -> None:
        self.runtime.agent.refresh_context(self.session)
        context = self.runtime.context_window.status()
        self.query_one(StatusBar).update_status(
            model=self.runtime.settings.model,
            thinking=thinking_display(
                self.runtime.settings.model,
                self.runtime.settings.thinking_level,
            ),
            used_tokens=context.used_tokens,
            budget_tokens=context.budget_tokens,
            percentage=context.percentage,
            theme=self._theme,
        )

    def _new_message(self, prefix: str, prefix_style: str) -> MessageView:
        view = MessageView(prefix, prefix_style)
        self.query_one("#conversation", VerticalScroll).mount(view)
        self._track_message(view)
        return view

    def _new_markdown_message(
        self,
        prefix: str,
        prefix_style: str,
        *,
        initial: str = "",
        streaming: bool = False,
        role: Literal["user", "assistant"] = "assistant",
    ) -> MarkdownMessageView:
        view = MarkdownMessageView(
            prefix,
            prefix_style,
            initial=initial,
            error_style=self._theme.error_color,
            streaming=streaming,
            role=role,
        )
        self.query_one("#conversation", VerticalScroll).mount(view)
        self._track_message(view)
        return view

    def _write_user(self, message: str) -> None:
        view = self._new_markdown_message(
            "User: ",
            f"bold {self._theme.user_color}",
            initial=message,
            role="user",
        )
        self.transcript.append(view.plain)
        self._scroll_to_end()

    def _write_assistant(self, message: str) -> None:
        view = self._new_markdown_message(
            "✦: ",
            self._theme.assistant_color,
            initial=message,
        )
        self.transcript.append(view.plain)
        self._scroll_to_end()

    def _write_info(self, message: str) -> None:
        self.transcript.append(message)
        style = self._theme.muted
        view = self._new_message("", style)
        view.append(message, style=style)
        self._scroll_to_end()

    def _scroll_to_end(self) -> None:
        """Coalesce tail updates and leave manual history reading undisturbed."""
        if not self._follow_tail or self._scroll_pending:
            return
        self._scroll_pending = True

        def scroll() -> None:
            self._scroll_pending = False
            if self._follow_tail:
                conversation = self.query_one("#conversation", VerticalScroll)
                conversation.scroll_end(animate=False)

        self.call_after_refresh(scroll)

    async def _refresh_messages(self) -> None:
        """Re-style existing messages so they follow the active theme."""
        conversation = self.query_one("#conversation", VerticalScroll)
        for agent_view in self.query(AgentMessageView):
            agent_view.apply_theme(self._theme)
            await agent_view.rerender()

        for view in self.query(MarkdownMessageView):
            # Markdown segments inside an agent turn are handled above.
            if view.parent is not conversation:
                continue
            view.apply_theme(self._theme)
            await view.rerender()

        for info_view in self.query(MessageView):
            info_view.apply_theme(self._theme.muted)

    def _has_open_panel(self) -> bool:
        return len(self.screen_stack) > 1

    def _prepare_modal(self, screen: ModalScreen[Any]) -> None:
        """Copy the active viewport classes onto a modal before mounting it."""
        screen.set_class(self._compact, "compact")

    def _show_modal(self, screen: ModalScreen[Any]) -> None:
        self._hide_completions()
        self._prepare_modal(screen)
        self.push_screen(screen)

    def _workspace_screen(
        self,
        status: ContextWindowStatus | None = None,
    ) -> PanelScreen:
        context = status or self.runtime.context_window.status()
        body = render_workspace_text(
            context,
            model=self.runtime.settings.model,
            thinking=thinking_display(
                self.runtime.settings.model,
                self.runtime.settings.thinking_level,
            ),
            role=self.runtime.settings.role,
            theme=self._theme,
        )
        return PanelScreen("Workspace", body, self._theme)

    def action_show_workspace(
        self,
        status: ContextWindowStatus | None = None,
    ) -> None:
        """Open context, role, model, and shortcut details in an overlay."""
        if self._has_open_panel():
            return
        self._show_modal(self._workspace_screen(status))

    def action_show_help(self) -> None:
        """Open the command reference and keyboard shortcuts in an overlay."""
        if self._has_open_panel():
            return
        body = Text(render_help(fullscreen=True))
        body.append("\nShortcuts\n", style=f"bold {self._theme.muted}")
        body.append_text(render_shortcuts_text(self._theme))
        self._show_modal(PanelScreen("Help", body, self._theme))

    def action_toggle_stats(self) -> None:
        """Toggle the statistics bar through the shared /stats command."""
        self._hide_completions()
        self.run_worker(
            self._handle_slash("/stats"),
            group="stats",
            exclusive=True,
        )

    def action_command_palette(self) -> None:
        """Open the curated palette from the main workspace only."""
        if self._has_open_panel():
            return
        self._hide_completions()
        super().action_command_palette()

    def get_system_commands(self, screen: Screen[Any]) -> Iterable[SystemCommand]:
        """Yield curated palette actions and guard session changes mid-turn."""
        del screen
        actions = build_palette_actions(
            toggle_stats=self.action_toggle_stats,
            show_workspace=lambda: self.action_show_workspace(),
            show_help=self.action_show_help,
            run_slash=self._run_slash_from_palette,
        )
        for action in actions:
            if self._turn_active and not action.safe_during_turn:
                continue
            yield SystemCommand(action.title, action.help, action.callback)

    def _run_slash_from_palette(self, message: str) -> None:
        if self._turn_active:
            return
        self.run_worker(self._handle_slash(message), group="ui", exclusive=True)

    def action_stop_generation(self) -> None:
        """Stop the active turn when Escape is pressed outside a modal."""
        if self._turn_active:
            self._request_stop()

    def _request_stop(self) -> None:
        runner = self._turn_runner
        if runner is None or runner.stop_requested:
            return
        prompt = self.query_one("#prompt", TuiComposer)
        if runner.tools_active:
            prompt.placeholder = STOPPING_TOOLS_PROMPT_PLACEHOLDER
        else:
            prompt.placeholder = STOPPING_PROMPT_PLACEHOLDER
        runner.request_stop()


class TuiApprovalBridge:
    """Approval callback that routes confirmations into the running app."""

    def __init__(self) -> None:
        self._app: GeminiApp | None = None

    def attach(self, app: GeminiApp) -> None:
        """Bind the bridge to the app after both objects exist."""
        self._app = app

    async def request_approval(
        self,
        action_description: str,
        risk_level: str,
        details: str,
    ) -> ApprovalDecision:
        if self._app is None:
            return ApprovalDecision.DENIED
        approved = await self._app.request_approval(
            action_description,
            risk_level,
            details,
        )
        return ApprovalDecision.APPROVED if approved else ApprovalDecision.DENIED


async def run_tui(
    runtime: CliRuntime,
    *,
    bridge: TuiApprovalBridge | None = None,
    theme: Theme | None = None,
) -> None:
    """Run the full-screen terminal application."""
    selected_theme = theme if theme is not None else get_theme(runtime.settings.theme)
    app = GeminiApp(runtime, bridge=bridge, theme=selected_theme)
    if bridge is not None:
        bridge.attach(app)
    try:
        await app.run_async()
    finally:
        await app.close_runtime()


__all__ = ["GeminiApp", "TuiApprovalBridge", "run_tui"]
