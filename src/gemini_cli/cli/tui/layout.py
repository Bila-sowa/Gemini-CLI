"""Viewport breakpoints for the Textual terminal UI.

The compact status layout keeps the conversation usable on narrow or short
terminals, while the wordmark only needs to be hidden when the terminal is too
narrow to fit its artwork. Keeping the calculation pure makes the thresholds
easy to test without starting an application.
"""

from __future__ import annotations

from dataclasses import dataclass

COMPACT_MAX_WIDTH = 90
COMPACT_MAX_HEIGHT = 28
LOGO_MIN_WIDTH = 70


@dataclass(frozen=True, slots=True)
class ViewportLayout:
    """Layout modes derived from one terminal size."""

    compact: bool
    show_logo: bool


def viewport_layout(width: int, height: int) -> ViewportLayout:
    """Return the layout classes for a terminal of ``width`` x ``height``."""
    compact = width < COMPACT_MAX_WIDTH or height < COMPACT_MAX_HEIGHT
    return ViewportLayout(compact=compact, show_logo=width >= LOGO_MIN_WIDTH)


__all__ = [
    "COMPACT_MAX_HEIGHT",
    "COMPACT_MAX_WIDTH",
    "LOGO_MIN_WIDTH",
    "ViewportLayout",
    "viewport_layout",
]
