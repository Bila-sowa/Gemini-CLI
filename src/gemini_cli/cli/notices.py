"""User-facing notices shared by the TUI, line mode, and one-shot command."""

from __future__ import annotations

from gemini_cli.config.defaults import AUTO_THINKING_LEVEL
from gemini_cli.llm import (
    role_has_weights,
    sampling_warning_for,
    supports_sampling_params,
    supports_thinking_level,
)


def role_weights_notice(role: str, model: str) -> str | None:
    """Explain why role weights are inactive or discouraged for *model*.

    ``Basic`` has no weights, so it never produces a notice. Models that ignore
    sampling parameters report that the role is prompt-only; models that accept
    but discourage sampling return their provider warning.
    """
    if not role_has_weights(role):
        return None
    if not supports_sampling_params(model):
        return (
            f"Role weights are inactive on {model}; the role changes only the "
            "system prompt. Legacy models also tune temperature, top-p, and top-k."
        )
    return sampling_warning_for(model)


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


__all__ = ["role_weights_notice", "thinking_unavailable_notice"]
