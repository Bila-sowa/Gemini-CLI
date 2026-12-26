"""Widgets and palette for the Gemini CLI terminal UI."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import ClassVar

from rich.text import Text
from textual.app import ComposeResult
from textual.binding import BindingType
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.timer import Timer
from textual.widgets import Button, OptionList, Static
from textual.widgets.option_list import Option

from gemini_cli import __version__
from gemini_cli.cli.session_options import MenuOption, compact_tokens
from gemini_cli.cli.tui.themes import DEFAULT_THEME, Theme
from gemini_cli.cli.waiting import WAITING_SHOW_DELAY, WAITING_TEXT
from gemini_cli.core.context_tracker import ContextWindowStatus

GEMINI_BLUE = DEFAULT_THEME.accent
GEMINI_ORANGE = DEFAULT_THEME.warning
GEMINI_GREEN = DEFAULT_THEME.success
GEMINI_RED = DEFAULT_THEME.error_color
GEMINI_MUTED = DEFAULT_THEME.muted
GEMINI_BORDER = DEFAULT_THEME.border

GEMINI_LOGO = r"""
 ██████╗ ███████╗███╗   ███╗██╗███╗   ██╗██╗     ██████╗██╗     ██╗
██╔════╝ ██╔════╝████╗ ████║██║████╗  ██║██║    ██╔════╝██║     ██║
██║  ███╗█████╗  ██╔████╔██║██║██╔██╗ ██║██║    ██║     ██║     ██║
██║   ██║██╔══╝  ██║╚██╔╝██║██║██║╚██╗██║██║    ██║     ██║     ██║
╚██████╔╝███████╗██║ ╚═╝ ██║██║██║ ╚████║██║     ╚██████╗███████╗██║
 ╚═════╝ ╚══════╝╚═╝     ╚═╝╚═╝╚═╝  ╚═══╝╚ ╝     ╚═════╝╚══════╝╚═╝
"""


class Logo(Static):
    """The blue ASCII wordmark shown at the top of the app."""

    def __init__(self) -> None:
        super().__init__(id="logo")
        self.apply_theme(DEFAULT_THEME)

    def apply_theme(self, theme: Theme) -> None:
        self.update(Text(GEMINI_LOGO, style=f"bold {theme.accent}"))


class StatusBar(Static):
    """Version, model, thinking level, and context line in a bordered box."""

    def __init__(self) -> None:
        super().__init__(id="status")
        self._plain = ""
        self._compact = False
        self._model = ""
        self._thinking = "auto"
        self._used_tokens = 0
        self._budget_tokens = 0
        self._percentage = 0.0
        self._theme = DEFAULT_THEME
        self.update_status(
            model="",
            thinking="auto",
            used_tokens=0,
            budget_tokens=0,
            percentage=0.0,
        )

    @property
    def plain(self) -> str:
        """Plain-text form used by tests and logs."""
        return self._plain

    @property
    def compact(self) -> bool:
        """Whether the status is rendered as a single compact line."""
        return self._compact

    def set_compact(self, compact: bool) -> None:
        """Switch between the full and compact status line."""
        if compact == self._compact:
            return
        self._compact = compact
        self._render_status()

    def update_status(
        self,
        *,
        model: str,
        thinking: str,
        used_tokens: int,
        budget_tokens: int,
        percentage: float,
        theme: Theme = DEFAULT_THEME,
    ) -> None:
        self._model = model
        self._thinking = thinking
        self._used_tokens = used_tokens
        self._budget_tokens = budget_tokens
        self._percentage = percentage
        self._theme = theme
        self._render_status()

    def _render_status(self) -> None:
        theme = self._theme
        thinking_style = theme.muted if self._thinking == "n/a" else theme.accent
        if self._compact:
            self._plain = (
                f"{self._model} • {self._thinking}    context: {self._percentage:.1f}%"
            )
            text = Text()
            text.append(f"{self._model} • ", style=theme.accent)
            text.append(self._thinking, style=thinking_style)
            text.append("    context: ", style=theme.muted)
            text.append(f"{self._percentage:.1f}%", style=theme.warning)
            self.update(text)
            return

        context = (
            f"{compact_tokens(self._used_tokens)}/"
            f"{compact_tokens(self._budget_tokens)} "
            f"({self._percentage:.1f}%)"
        )
        self._plain = (
            f">_  version: v{__version__}    model: {self._model} • "
            f"{self._thinking}    context: {context}"
        )
        text = Text()
        text.append(">_  ", style=theme.accent)
        text.append("version: ", style=theme.muted)
        text.append(f"v{__version__}    ", style=theme.foreground)
        text.append("model: ", style=theme.muted)
        text.append(f"{self._model} • ", style=theme.accent)
        text.append(f"{self._thinking}    ", style=thinking_style)
        text.append("context: ", style=theme.muted)
        text.append(context, style=theme.warning)
        self.update(text)


class RoleBar(Static):
    """Footer showing the active role and how to change it."""

    def __init__(self) -> None:
        super().__init__(id="footer")
        self._plain = ""
        self.update_role("basic")

    @property
    def plain(self) -> str:
        """Plain-text form used by tests and logs."""
        return self._plain

    def update_role(
        self,
        role: str,
        theme: Theme = DEFAULT_THEME,
    ) -> None:
        label = role.capitalize()
        self._plain = f"role: Gemini {label} (change role: /role)"
        text = Text()
        text.append("role: ", style=theme.muted)
        text.append(f"Gemini {label}", style=theme.accent)
        text.append(" (change role: /role)", style=theme.muted)
        self.update(text)


class MessageView(Static):
    """One user or assistant message that can grow while streaming."""

    def __init__(self, prefix: str, prefix_style: str) -> None:
        super().__init__(classes="message")
        self._text = Text(prefix, style=prefix_style)
        self.update(self._text)

    @property
    def plain(self) -> str:
        """Plain text of the whole message."""
        return self._text.plain

    def append(self, chunk: str, style: str | None = None) -> None:
        """Append streamed text and refresh the widget."""
        self._text.append(chunk, style=style)
        self.update(self._text)

    def apply_theme(self, style: str) -> None:
        """Re-style the whole message after a theme change."""
        self._text = Text(self._text.plain, style=style)
        self.update(self._text)


WAITING_FRAMES: tuple[str, ...] = ("⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏")


class ConversationView(VerticalScroll):
    """Scrollable transcript that notifies the app after vertical scrolling."""

    def __init__(
        self,
        *,
        id: str | None = None,
        on_scroll: Callable[[], None] | None = None,
    ) -> None:
        super().__init__(id=id)
        self._on_scroll = on_scroll

    def watch_scroll_y(self, old_value: float, new_value: float) -> None:
        super().watch_scroll_y(old_value, new_value)
        if self._on_scroll is not None:
            self._on_scroll()


class WaitingIndicator(Static):
    """Animated line shown only while a model response is pending."""

    def __init__(
        self,
        theme: Theme = DEFAULT_THEME,
        *,
        show_delay: float = WAITING_SHOW_DELAY,
    ) -> None:
        super().__init__(id="waiting")
        self._theme = theme
        self._show_delay = max(0.0, show_delay)
        self._frame = 0
        self._timer: Timer | None = None
        self._show_timer: Timer | None = None
        self._active = False
        self.display = False

    @property
    def plain(self) -> str:
        """Plain text of the current frame."""
        frame = WAITING_FRAMES[self._frame % len(WAITING_FRAMES)]
        return f"{frame} {WAITING_TEXT}"

    def show(self) -> None:
        """Start waiting; the first frame appears after a short delay."""
        if self._active:
            return
        self._active = True
        if self._show_delay <= 0:
            self._reveal()
            return
        self._show_timer = self.set_timer(self._show_delay, self._reveal)

    def hide(self) -> None:
        """Stop waiting and remove the line from the layout."""
        self._active = False
        if self._show_timer is not None:
            self._show_timer.stop()
            self._show_timer = None
        if self._timer is not None:
            self._timer.pause()
        self.display = False

    def _reveal(self) -> None:
        self._show_timer = None
        if not self._active:
            return
        self._frame = 0
        # Render before becoming visible: Static has no visual until its first
        # update, and Textual may paint the widget as soon as display flips.
        self._render_frame()
        self.display = True
        if self._timer is None:
            self._timer = self.set_interval(0.1, self._advance)
        else:
            self._timer.resume()
        self.scroll_visible(animate=False)

    def _advance(self) -> None:
        self._frame += 1
        self._render_frame()

    def _render_frame(self) -> None:
        text = Text("  ")
        text.append(
            WAITING_FRAMES[self._frame % len(WAITING_FRAMES)],
            style=self._theme.assistant_color,
        )
        text.append(f" {WAITING_TEXT}", style=self._theme.muted)
        self.update(text, layout=False)

    def on_unmount(self) -> None:
        if self._show_timer is not None:
            self._show_timer.stop()
            self._show_timer = None
        if self._timer is not None:
            self._timer.stop()
            self._timer = None


def _bar_text(
    percentage: float,
    color: str,
    empty_color: str,
    width: int = 15,
) -> Text:
    clamped = max(0.0, min(100.0, percentage))
    filled = round(clamped / 100 * width)
    text = Text()
    text.append("█" * filled, style=color)
    text.append("░" * (width - filled), style=empty_color)
    return text


def render_context_text(
    status: ContextWindowStatus,
    model: str,
    theme: Theme = DEFAULT_THEME,
) -> Text:
    """Render the context-window panel as styled Rich text."""
    text = Text()
    text.append("─ CONTEXT ", style=f"bold {theme.muted}")
    text.append("─" * 42, style=theme.border)
    text.append("\n")
    text.append("  Model      ", style=theme.muted)
    text.append(model, style=theme.accent)
    text.append("\n")
    text.append("  Window     ", style=theme.muted)
    text.append(
        f"{compact_tokens(status.window_tokens)} tokens",
        style=theme.foreground,
    )
    text.append("\n")
    text.append("  Used       ", style=theme.muted)
    text.append(
        f"{compact_tokens(status.used_tokens)} / "
        f"{compact_tokens(status.budget_tokens)}",
        style=theme.foreground,
    )
    text.append(f"  {status.percentage:>5.1f}%", style=theme.warning)
    text.append("\n")
    text.append("  ")
    text.append_text(_bar_text(status.percentage, theme.success, theme.border))
    text.append("\n")
    text.append("  Remaining  ", style=theme.muted)
    text.append(
        f"{compact_tokens(status.remaining_tokens)} tokens",
        style=theme.foreground,
    )
    return text


class ContextPanel(Static):
    """Inline context-window panel toggled with /context."""

    def __init__(self) -> None:
        super().__init__(id="context")
        self._plain = ""
        self.display = False

    @property
    def plain(self) -> str:
        return self._plain

    def update_context(
        self,
        status: ContextWindowStatus,
        model: str,
        theme: Theme = DEFAULT_THEME,
    ) -> None:
        rendered = render_context_text(status, model, theme)
        self._plain = rendered.plain
        self.update(rendered)


SHORTCUTS: tuple[tuple[str, str], ...] = (
    ("F1", "Help"),
    ("F2", "Toggle statistics bar (focus mode)"),
    ("F3", "Workspace details"),
    ("Ctrl+J", "New line in prompt"),
    ("Tab", "Accept slash-command suggestion"),
    ("Ctrl+P", "Command palette"),
    ("Esc", "Stop generation / close panel / dismiss suggestions"),
    ("Ctrl+Q", "Quit"),
)


def render_shortcuts_text(theme: Theme = DEFAULT_THEME) -> Text:
    """Render the TUI keyboard shortcuts shown in overlays."""
    text = Text()
    for index, (key, description) in enumerate(SHORTCUTS):
        if index:
            text.append("\n")
        text.append(f"  {key:<6} ", style=f"bold {theme.accent}")
        text.append(description, style=theme.foreground)
    return text


def render_workspace_text(
    status: ContextWindowStatus,
    *,
    model: str,
    thinking: str,
    role: str,
    theme: Theme = DEFAULT_THEME,
) -> Text:
    """Render context, current session details, and shortcuts for the panel."""
    text = render_context_text(status, model, theme)
    text.append("\n\n")
    text.append("Role      ", style=theme.muted)
    text.append(f"Gemini {role.capitalize()}", style=theme.accent)
    text.append("\n")
    text.append("Thinking  ", style=theme.muted)
    text.append(thinking, style=theme.accent)
    text.append("\n")
    text.append("Theme     ", style=theme.muted)
    text.append(theme.name, style=theme.accent)
    text.append("\n\n")
    text.append("Shortcuts\n", style=f"bold {theme.muted}")
    text.append_text(render_shortcuts_text(theme))
    return text


class PanelScreen(ModalScreen[None]):
    """Scrollable information overlay for help and workspace details."""

    BINDINGS: ClassVar[list[BindingType]] = [
        ("escape", "close", "Close"),
    ]

    def __init__(
        self,
        title: str,
        body: Text,
        theme: Theme = DEFAULT_THEME,
    ) -> None:
        super().__init__()
        self._title = title
        self._body = body
        self._theme = theme

    def compose(self) -> ComposeResult:
        with Vertical(id="panel"):
            yield Static(
                Text(self._title, style=f"bold {self._theme.accent}"),
                id="panel-title",
            )
            with VerticalScroll(id="panel-body"):
                yield Static(self._body, id="panel-content")

    def on_mount(self) -> None:
        self.query_one("#panel-body", VerticalScroll).focus()

    def action_close(self) -> None:
        self.dismiss(None)


class MenuScreen(ModalScreen[MenuOption | None]):
    """Modal list used for role, model, and authentication selection."""

    BINDINGS: ClassVar[list[BindingType]] = [
        ("escape", "cancel", "Cancel"),
    ]

    def __init__(
        self,
        options: Sequence[MenuOption],
        title: str,
        theme: Theme = DEFAULT_THEME,
    ) -> None:
        super().__init__()
        self._options = tuple(options)
        self._title = title
        self._theme = theme

    def compose(self) -> ComposeResult:
        with Vertical(id="menu"):
            yield Static(
                Text(self._title, style=f"bold {self._theme.accent}"),
                id="menu-title",
            )
            yield OptionList(
                *[
                    Option(
                        Text.assemble(
                            (option.label, f"bold {self._theme.foreground}"),
                            (f" - {option.description}", self._theme.muted),
                        )
                    )
                    for option in self._options
                ],
                id="menu-list",
            )

    def on_mount(self) -> None:
        self.query_one("#menu-list", OptionList).focus()

    def on_option_list_option_selected(
        self,
        event: OptionList.OptionSelected,
    ) -> None:
        self.dismiss(self._options[event.option_index])

    def action_cancel(self) -> None:
        self.dismiss(None)


class ApprovalScreen(ModalScreen[bool]):
    """Modal confirmation for a sensitive tool call."""

    BINDINGS: ClassVar[list[BindingType]] = [
        ("y", "approve", "Approve"),
        ("n", "deny", "Deny"),
        ("escape", "stop", "Stop"),
    ]

    def __init__(
        self,
        action_description: str,
        risk_level: str,
        details: str,
        theme: Theme = DEFAULT_THEME,
        stop_callback: Callable[[], None] | None = None,
    ) -> None:
        super().__init__()
        self._action = action_description
        self._risk = risk_level
        self._details = details
        self._theme = theme
        self._stop_callback = stop_callback

    def compose(self) -> ComposeResult:
        title = Text()
        title.append("Approval required", style=f"bold {self._theme.warning}")
        title.append(f"  ({self._risk})", style=self._theme.muted)

        with Vertical(id="approval"):
            yield Static(title, id="approval-title")
            yield Static(
                Text(self._action, style=f"bold {self._theme.foreground}"),
                id="approval-action",
            )
            yield Static(
                Text(self._details, style=self._theme.muted),
                id="approval-details",
            )
            with Horizontal(id="approval-buttons"):
                yield Button("Approve", id="approve", variant="success")
                yield Button("Deny", id="deny", variant="error")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        self.dismiss(event.button.id == "approve")

    def action_approve(self) -> None:
        self.dismiss(True)

    def action_deny(self) -> None:
        self.dismiss(False)

    def action_stop(self) -> None:
        if self._stop_callback is not None:
            self._stop_callback()
        self.dismiss(False)


__all__ = [
    "GEMINI_BLUE",
    "GEMINI_BORDER",
    "GEMINI_GREEN",
    "GEMINI_LOGO",
    "GEMINI_MUTED",
    "GEMINI_ORANGE",
    "GEMINI_RED",
    "SHORTCUTS",
    "ApprovalScreen",
    "ContextPanel",
    "ConversationView",
    "Logo",
    "MenuScreen",
    "MessageView",
    "PanelScreen",
    "RoleBar",
    "StatusBar",
    "WaitingIndicator",
    "compact_tokens",
    "render_context_text",
    "render_shortcuts_text",
    "render_workspace_text",
]
