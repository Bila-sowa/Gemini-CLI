"""Known API providers, their wire protocols, and API-key hints.

The provider registry is the single source of truth for the endpoints the CLI
can talk to. A key is mapped to a provider by a cheap prefix hint; when the
hint is unknown, the login flow probes the registered endpoints in order.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from urllib.parse import urlsplit

from gemini_cli.config.defaults import DEFAULT_BASE_URL


class ApiStyle(StrEnum):
    """Wire protocol a provider speaks."""

    GEMINI = "gemini"
    OPENAI = "openai"


@dataclass(frozen=True)
class ProviderInfo:
    """One API provider and the protocol used to talk to it."""

    id: str
    display_name: str
    base_url: str
    api_style: ApiStyle = ApiStyle.GEMINI
    key_prefixes: tuple[str, ...] = ()
    model_namespace: str = ""


PROVIDERS: dict[str, ProviderInfo] = {
    "google": ProviderInfo(
        id="google",
        display_name="Google Gemini",
        base_url=DEFAULT_BASE_URL,
        key_prefixes=("AIza",),
    ),
    "openrouter": ProviderInfo(
        id="openrouter",
        display_name="OpenRouter",
        base_url="https://openrouter.ai/api/v1",
        api_style=ApiStyle.OPENAI,
        key_prefixes=("sk-or-",),
        model_namespace="google",
    ),
}

DEFAULT_PROVIDER_ID = "google"


class UnknownProviderError(ValueError):
    """Raised when a provider id is not registered."""

    def __init__(self, provider_id: str) -> None:
        available = ", ".join(PROVIDERS)
        super().__init__(f"Unknown provider '{provider_id}'. Available: {available}")
        self.provider_id = provider_id


def list_providers() -> list[ProviderInfo]:
    """Return every registered provider, Google first."""
    return list(PROVIDERS.values())


def get_provider(provider_id: str) -> ProviderInfo:
    """Look up a provider by its identifier.

    Raises:
        UnknownProviderError: if the identifier is not registered.
    """
    normalized = provider_id.strip().lower()
    try:
        return PROVIDERS[normalized]
    except KeyError:
        raise UnknownProviderError(provider_id) from None


def default_provider() -> ProviderInfo:
    """Return the provider used when nothing else matches."""
    return PROVIDERS[DEFAULT_PROVIDER_ID]


def provider_for_key(api_key: str) -> ProviderInfo | None:
    """Return the provider suggested by the key prefix, if any."""
    key = api_key.strip()
    if not key:
        return None
    for provider in PROVIDERS.values():
        if any(key.startswith(prefix) for prefix in provider.key_prefixes):
            return provider
    return None


def provider_for_url(url: str) -> ProviderInfo | None:
    """Return the registered provider whose endpoint is *url*."""
    normalized = url.strip().rstrip("/")
    for provider in PROVIDERS.values():
        if provider.base_url.rstrip("/") == normalized:
            return provider
    return None


def custom_provider(url: str) -> ProviderInfo:
    """Describe an endpoint that is not in the registry.

    A custom ``GEMINI_BASE_URL`` is always treated as a Gemini-native gateway;
    OpenAI-compatible endpoints are selected through a registered provider.
    """
    normalized = url.strip().rstrip("/")
    host = urlsplit(normalized).hostname or normalized
    return ProviderInfo(
        id="custom",
        display_name=f"Custom ({host})",
        base_url=normalized,
        api_style=ApiStyle.GEMINI,
    )


__all__ = [
    "DEFAULT_PROVIDER_ID",
    "PROVIDERS",
    "ApiStyle",
    "ProviderInfo",
    "UnknownProviderError",
    "custom_provider",
    "default_provider",
    "get_provider",
    "list_providers",
    "provider_for_key",
    "provider_for_url",
]
