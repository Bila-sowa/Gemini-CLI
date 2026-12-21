"""Overlay menu for slash-command autocomplete in the Textual TUI."""

from __future__ import annotations

from collections.abc import Sequence

from rich.text import Text
from textual.widgets import Static

from gemini_cli.cli.slash_commands import SlashCompletion
from gemini_cli.cli.tui.themes import DEFAULT_THEME, Theme


class SlashCompletionMenu(Static):
    """Non-focusable popup positioned above the composer."""

    def __init__(self, theme: Theme = DEFAULT_THEME) -> None:
        super().__init__(id="completions")
        self._theme = theme
        self._candidates: tuple[SlashCompletion, ...] = ()
        self._selected = 0
        self.display = False

    @property
    def candidates(self) -> tuple[SlashCompletion, ...]:
        """Candidates currently shown in the menu."""
        return self._candidates

    @property
    def selected_index(self) -> int:
        """Index of the highlighted candidate."""
        return self._selected

    def apply_theme(self, theme: Theme) -> None:
        """Re-render using a new palette."""
        self._theme = theme
        self._render_candidates()

    def show_candidates(
        self,
        candidates: Sequence[SlashCompletion],
        selected: int = 0,
    ) -> None:
        """Show candidates with one highlighted row."""
        self._candidates = tuple(candidates)
        self._selected = selected
        self._render_candidates()
        self.display = bool(self._candidates)

    def set_selected(self, selected: int) -> None:
        """Highlight another candidate without changing the list."""
        if not self._candidates:
            return
        self._selected = selected % len(self._candidates)
        self._render_candidates()

    def hide_menu(self) -> None:
        """Clear and hide the menu."""
        self._candidates = ()
        self._selected = 0
        self.display = False
        self.update("")

    def _render_candidates(self) -> None:
        theme = self._theme
        text = Text()
        for index, candidate in enumerate(self._candidates):
            if index:
                text.append("\n")
            selected = index == self._selected
            marker_style = f"bold {theme.accent}" if selected else theme.muted
            label_style = f"bold {theme.accent}" if selected else theme.foreground
            text.append("▸ " if selected else "  ", style=marker_style)
            text.append(candidate.label, style=label_style)
            if candidate.description:
                text.append("  ", style=theme.muted)
                text.append(candidate.description, style=theme.muted)
        self.update(text)


__all__ = ["SlashCompletionMenu"]
