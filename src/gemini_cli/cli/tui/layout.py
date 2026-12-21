"""Viewport breakpoints for the Textual terminal UI.

The full TUI looks best when its wordmark, bordered status bar, and role
footer have room to breathe. Narrow or short terminals drop that chrome so the
conversation keeps the available height. Keeping the calculation pure makes
the thresholds easy to test without starting an application.
"""

from __future__ import annotations

from dataclasses import dataclass

COMPACT_MAX_WIDTH = 90
COMPACT_MAX_HEIGHT = 28


@dataclass(frozen=True, slots=True)
class ViewportLayout:
    """Layout modes derived from one terminal size."""

    compact: bool
    show_logo: bool


def viewport_layout(width: int, height: int) -> ViewportLayout:
    """Return the layout classes for a terminal of ``width`` x ``height``."""
    compact = width < COMPACT_MAX_WIDTH or height < COMPACT_MAX_HEIGHT
    return ViewportLayout(compact=compact, show_logo=not compact)


__all__ = [
    "COMPACT_MAX_HEIGHT",
    "COMPACT_MAX_WIDTH",
    "ViewportLayout",
    "viewport_layout",
]
