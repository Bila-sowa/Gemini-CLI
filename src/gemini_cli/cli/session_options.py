"""Shared choices, descriptions, and plain-text summaries for session commands."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from gemini_cli.config.defaults import (
    AVAILABLE_ROLES,
    AVAILABLE_THEMES,
    AVAILABLE_THINKING_LEVELS,
)
from gemini_cli.config.settings import Settings
from gemini_cli.core.context_tracker import ContextWindowStatus
from gemini_cli.llm import (
    MODEL_REGISTRY,
    endpoint_catalog_summary,
    supported_models,
)
from gemini_cli.llm.providers import provider_for_url


@dataclass(frozen=True)
class MenuOption:
    """One selectable entry or explained authentication method."""

    value: str
    label: str
    description: str = ""


class RuntimeWithSettings(Protocol):
    """Minimal runtime surface needed for provider summaries."""

    @property
    def settings(self) -> Settings: ...


ROLE_DESCRIPTIONS: dict[str, str] = {
    "basic": "Fast, reliable help for everyday tasks.",
    "code": "Built for coding and technical problem-solving.",
    "creator": "Built for ideas, concepts, and creative direction.",
    "analyser": "Built for analysis and clear insights.",
    "poet": "For poetry, prose, and expressive writing.",
}

THEME_DESCRIPTIONS: dict[str, str] = {
    "dark": "Dark palette for low-light terminals.",
    "light": "Light palette for bright environments.",
}

THINKING_DESCRIPTIONS: dict[str, str] = {
    "auto": "Use the model's default thinking depth.",
    "minimal": "Very little thinking; lowest latency.",
    "low": "Faster, cheaper reasoning for simple tasks.",
    "medium": "Balanced reasoning for everyday work.",
    "high": "Deeper reasoning for complex tasks.",
}

AUTH_OPTIONS: tuple[MenuOption, ...] = (
    MenuOption(
        value="google",
        label="Authentication with google",
        description="Google OAuth is not available yet.",
    ),
    MenuOption(
        value="api_key",
        label="Authentication with api key",
        description="Store a key in the OS keyring.",
    ),
)

AUTH_DETAILS: dict[str, str] = {
    "google": "Google OAuth is not available yet.",
    "api_key": "Run 'gemini-cli-py login' to store an API key.",
}


def role_options() -> tuple[MenuOption, ...]:
    """Selection entries for every configured role."""
    return tuple(
        MenuOption(
            value=role,
            label=f"Gemini {role.capitalize()}",
            description=ROLE_DESCRIPTIONS.get(role, ""),
        )
        for role in AVAILABLE_ROLES
    )


def theme_options() -> tuple[MenuOption, ...]:
    """Selection entries for every available terminal theme."""
    return tuple(
        MenuOption(
            value=theme,
            label=theme.capitalize(),
            description=THEME_DESCRIPTIONS.get(theme, ""),
        )
        for theme in AVAILABLE_THEMES
    )


def thinking_options() -> tuple[MenuOption, ...]:
    """Selection entries for every available thinking level."""
    return tuple(
        MenuOption(
            value=level,
            label=level.capitalize(),
            description=THINKING_DESCRIPTIONS.get(level, ""),
        )
        for level in AVAILABLE_THINKING_LEVELS
    )


def provider_label(runtime: RuntimeWithSettings) -> str:
    """Return a friendly provider name for the active endpoint."""
    provider = provider_for_url(runtime.settings.base_url)
    if provider is not None:
        return provider.display_name
    return runtime.settings.base_url or "the endpoint"


def discovery_summary(runtime: RuntimeWithSettings, discovered: int) -> str:
    """Describe what the last discovery reported and how much was usable."""
    label = provider_label(runtime)
    summary = endpoint_catalog_summary()
    if summary is None:
        return f"{label}: {discovered} supported model(s)."

    detail = f"{label}: {summary.supported} supported model(s)"
    if summary.scanned:
        detail += f" of {summary.scanned} reported"
    if summary.provider_only:
        detail += f" ({summary.provider_only} provider-only hidden)"
    return f"{detail}."


def model_options(current: str | None = None) -> tuple[MenuOption, ...]:
    """Selection entries for the models the active endpoint offers.

    Models the endpoint did not report are hidden. The configured model is
    always kept so the menu can show the current selection and its status even
    when the endpoint no longer offers it.
    """
    options = []
    for model in supported_models():
        description = model.description
        if model.context_window:
            description = f"{description} ({model.context_window:,} context)"
        options.append(
            MenuOption(
                value=model.name,
                label=model.display_name,
                description=description,
            )
        )
    if current and current not in {option.value for option in options}:
        if current in MODEL_REGISTRY:
            label = f"{current} (current model)"
            description = "Configured model; the endpoint did not report it."
        else:
            label = f"{current} (current custom model)"
            description = "Configured custom model."
        options.append(MenuOption(value=current, label=label, description=description))
    return tuple(options)


def auth_overview() -> tuple[str, ...]:
    """Plain-text description of every authentication method."""
    lines = ["Authentication methods:"]
    lines.extend(
        f"  {option.label}: {option.description}" for option in AUTH_OPTIONS
    )
    lines.append("Run 'gemini-cli-py login' to store an API key.")
    return tuple(lines)


def compact_tokens(value: int) -> str:
    """Render a token count as ``100k`` or ``1.2M``."""
    if value >= 1_000_000:
        return f"{value / 1_000_000:.1f}M"
    if value >= 1_000:
        return f"{value / 1_000:.0f}k"
    return str(value)


def render_context_summary(
    status: ContextWindowStatus,
    model: str,
) -> str:
    """Plain-text context-window overview used by the line interface."""
    return "\n".join(
        (
            "Context:",
            f"  Model: {model}",
            f"  Window: {compact_tokens(status.window_tokens)} tokens",
            f"  Used: {compact_tokens(status.used_tokens)} / "
            f"{compact_tokens(status.budget_tokens)} ({status.percentage:.1f}%)",
            f"  Remaining: {compact_tokens(status.remaining_tokens)} tokens",
        )
    )


__all__ = [
    "AUTH_DETAILS",
    "AUTH_OPTIONS",
    "ROLE_DESCRIPTIONS",
    "THEME_DESCRIPTIONS",
    "THINKING_DESCRIPTIONS",
    "MenuOption",
    "RuntimeWithSettings",
    "auth_overview",
    "compact_tokens",
    "discovery_summary",
    "model_options",
    "provider_label",
    "render_context_summary",
    "role_options",
    "theme_options",
    "thinking_options",
]
