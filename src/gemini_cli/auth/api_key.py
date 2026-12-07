"""API key resolution from settings and the OS keyring."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from gemini_cli.auth import AuthenticationError
from gemini_cli.auth.credentials_store import load_api_key, load_provider_id
from gemini_cli.config import Settings
from gemini_cli.llm.providers import (
    ProviderInfo,
    UnknownProviderError,
    custom_provider,
    default_provider,
    get_provider,
    provider_for_key,
    provider_for_url,
)

NO_API_KEY_MESSAGE = (
    "No Gemini API key found. Set GEMINI_API_KEY or store one with the login command."
)


@dataclass(frozen=True)
class ResolvedApiKey:
    """A resolved API key, its source, and the provider it belongs to."""

    key: str = field(repr=False)
    source: Literal["environment", "keyring"]
    provider: ProviderInfo = field(default_factory=default_provider)

    @property
    def endpoint(self) -> str:
        """The base URL the client should use."""
        return self.provider.base_url


def _resolve_provider(
    settings: Settings,
    key: str,
    stored_provider_id: str | None,
) -> ProviderInfo:
    """Choose the endpoint for *key*.

    Precedence: explicit ``GEMINI_BASE_URL``, the provider stored with a
    keyring key, the key prefix, then Google. No network request is made here;
    the login flow performs the probe when the prefix is unknown.
    """
    explicit = settings.base_url.strip()
    if explicit:
        return provider_for_url(explicit) or custom_provider(explicit)

    if stored_provider_id:
        try:
            return get_provider(stored_provider_id)
        except UnknownProviderError:
            pass

    return provider_for_key(key) or default_provider()


def resolve_api_key(settings: Settings) -> ResolvedApiKey:
    """Resolve a Gemini API key from settings or the OS keyring.

    Settings win because they include explicit configuration and environment
    variables. Interactive prompting is handled by the CLI login flow, not here.

    The key is never logged and never included in an error message.

    Raises:
        AuthenticationError: if neither settings nor the keyring provide a key.
        CredentialStoreError: if the keyring backend itself fails.
    """
    configured_key = settings.api_key.strip()
    if configured_key:
        return ResolvedApiKey(
            key=configured_key,
            source="environment",
            provider=_resolve_provider(settings, configured_key, None),
        )

    stored_key = load_api_key()
    if stored_key:
        provider = _resolve_provider(settings, stored_key, load_provider_id())
        return ResolvedApiKey(key=stored_key, source="keyring", provider=provider)

    raise AuthenticationError(NO_API_KEY_MESSAGE)


__all__ = ["NO_API_KEY_MESSAGE", "ResolvedApiKey", "resolve_api_key"]
