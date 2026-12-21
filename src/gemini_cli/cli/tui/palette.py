"""Curated command-palette actions for the Textual TUI."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class PaletteAction:
    """One user-facing action exposed through Textual's command palette."""

    title: str
    help: str
    callback: Callable[[], None]
    safe_during_turn: bool = True


def build_palette_actions(
    *,
    toggle_focus_mode: Callable[[], None],
    show_workspace: Callable[[], None],
    show_help: Callable[[], None],
    run_slash: Callable[[str], None],
) -> tuple[PaletteAction, ...]:
    """Build the curated palette without exposing destructive operations."""
    return (
        PaletteAction(
            "Toggle focus mode",
            "Hide or restore the status line and keep the conversation primary.",
            toggle_focus_mode,
        ),
        PaletteAction(
            "Show workspace details",
            "Show context usage, role, model, theme, and keyboard shortcuts.",
            show_workspace,
        ),
        PaletteAction(
            "Show command help",
            "List slash commands and keyboard shortcuts.",
            show_help,
        ),
        PaletteAction(
            "Change model",
            "Choose the active model (/model).",
            lambda: run_slash("/model"),
            safe_during_turn=False,
        ),
        PaletteAction(
            "Change role",
            "Choose the assistant role (/role).",
            lambda: run_slash("/role"),
            safe_during_turn=False,
        ),
        PaletteAction(
            "Set thinking level",
            "Choose the model reasoning depth (/thinking).",
            lambda: run_slash("/thinking"),
            safe_during_turn=False,
        ),
        PaletteAction(
            "Switch theme",
            "Choose the dark or light terminal palette (/theme).",
            lambda: run_slash("/theme"),
            safe_during_turn=False,
        ),
        PaletteAction(
            "Show authentication methods",
            "Describe the available authentication methods (/auth).",
            lambda: run_slash("/auth"),
            safe_during_turn=False,
        ),
    )


__all__ = ["PaletteAction", "build_palette_actions"]
