"""Provider detection and protocol-aware API-key verification.

These helpers are shared by the ``login`` and ``providers detect`` commands so
both paths verify a key the same way without storing anything.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable

import httpx

from gemini_cli.auth import ProviderDetectionError
from gemini_cli.config import Settings
from gemini_cli.config.defaults import DEFAULT_REQUEST_TIMEOUT_MS
from gemini_cli.llm import GeminiClient, LLMError
from gemini_cli.llm.providers import (
    ApiStyle,
    ProviderInfo,
    list_providers,
    provider_for_key,
)


async def verify_key(api_key: str, *, provider: ProviderInfo) -> None:
    """Verify *api_key* using the wire protocol the provider speaks."""
    if provider.api_style == ApiStyle.OPENAI:
        await verify_openai_key(api_key, provider)
    else:
        await verify_gemini_key(api_key, provider.base_url)


async def verify_gemini_key(api_key: str, endpoint: str) -> None:
    """List models through the Gemini SDK; cheap and token-free."""
    settings = Settings(base_url=endpoint)
    client = GeminiClient(settings, api_key=api_key)
    try:
        await client.verify()
    finally:
        client.close()


async def verify_openai_key(
    api_key: str,
    provider: ProviderInfo,
    *,
    client: httpx.AsyncClient | None = None,
) -> None:
    """Check an OpenAI-compatible key with a token-free model listing.

    A caller may inject *client* for tests; production code creates a
    short-lived client with the default request timeout.
    """
    timeout = max(0.001, DEFAULT_REQUEST_TIMEOUT_MS / 1000)
    owns_client = client is None
    http = client or httpx.AsyncClient(timeout=timeout)
    endpoint = f"{provider.base_url.rstrip('/')}/models"
    try:
        response = await http.get(
            endpoint,
            headers={"Authorization": f"Bearer {api_key}"},
        )
    except httpx.HTTPError as exc:
        raise LLMError(
            f"{provider.display_name} request failed: {type(exc).__name__}"
        ) from exc
    finally:
        if owns_client:
            await http.aclose()

    if response.status_code >= 400:
        raise LLMError(
            f"{provider.display_name} rejected the request "
            f"(status {response.status_code})",
            status=response.status_code,
        )


async def detect_provider(
    api_key: str,
    *,
    verifier: Callable[..., Awaitable[None]] | None = None,
) -> ProviderInfo:
    """Return the first registered provider that accepts *api_key*.

    The prefix hint is tried first, then the remaining providers in registry
    order (Google first). Every failure is collected so the final error names
    all attempted endpoints without exposing the key.

    ``verifier`` lets the login command reuse its patchable module-level
    wrapper; production callers use :func:`verify_key`.

    Raises:
        ProviderDetectionError: if every provider rejects the key.
    """
    check = verifier or verify_key
    hinted = provider_for_key(api_key)
    ordered = [hinted] if hinted is not None else []
    ordered.extend(provider for provider in list_providers() if provider not in ordered)

    failures: list[str] = []
    for provider in ordered:
        try:
            await check(api_key, provider=provider)
        except LLMError as exc:
            failures.append(f"{provider.display_name}: {exc}")
            continue
        return provider

    detail = "; ".join(failures)
    raise ProviderDetectionError(
        "the key was rejected by every known provider "
        f"({detail}). Use --provider to choose one explicitly."
    )


__all__ = [
    "detect_provider",
    "verify_gemini_key",
    "verify_key",
    "verify_openai_key",
]
