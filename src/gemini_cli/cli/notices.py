"""User-facing notices shared by the TUI, line mode, and one-shot command."""

from __future__ import annotations

from gemini_cli.llm import (
    role_has_weights,
    sampling_warning_for,
    supports_sampling_params,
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


__all__ = ["role_weights_notice"]
