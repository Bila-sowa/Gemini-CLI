"""User-facing notices shared by the TUI, line mode, and one-shot command."""

from __future__ import annotations

from gemini_cli.config.defaults import AUTO_THINKING_LEVEL
from gemini_cli.llm import supports_thinking_level


def thinking_unavailable_notice(model: str, level: str) -> str | None:
    """Explain why a saved thinking level has no effect on *model*."""
    if level == AUTO_THINKING_LEVEL or supports_thinking_level(model, level):
        return None
    if not supports_thinking_level(model):
        return (
            f"Model {model} does not support thinking levels; "
            "the setting is saved but has no effect."
        )
    return (
        f"Thinking level '{level}' is not supported by model {model}; "
        "the setting is saved but has no effect."
    )


__all__ = ["thinking_unavailable_notice"]
