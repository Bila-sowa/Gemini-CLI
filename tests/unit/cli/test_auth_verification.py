"""Tests for protocol-aware API key verification."""

from __future__ import annotations

from collections.abc import Callable

import httpx
import pytest

from gemini_cli.auth import providers as providers_module
from gemini_cli.llm import LLMError
from gemini_cli.llm.providers import get_provider


def _client(
    handler: Callable[[httpx.Request], httpx.Response],
) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


async def test_openai_verification_lists_models_with_bearer_auth() -> None:
    seen: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["authorization"] = request.headers["authorization"]
        return httpx.Response(200, json={"data": []})

    async with _client(handler) as client:
        await providers_module.verify_openai_key(
            "sk-or-secret",
            get_provider("openrouter"),
            client=client,
        )

    assert seen["url"] == "https://openrouter.ai/api/v1/models"
    assert seen["authorization"] == "Bearer sk-or-secret"


async def test_openai_verification_maps_rejected_keys() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        del request
        return httpx.Response(401, json={"error": {"message": "invalid key"}})

    async with _client(handler) as client:
        with pytest.raises(LLMError) as excinfo:
            await providers_module.verify_openai_key(
                "sk-or-secret",
                get_provider("openrouter"),
                client=client,
            )

    assert excinfo.value.status == 401
    assert "sk-or-secret" not in str(excinfo.value)


async def test_openai_verification_maps_transport_errors() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        del request
        raise httpx.ConnectTimeout("timed out")

    async with _client(handler) as client:
        with pytest.raises(LLMError, match="OpenRouter request failed"):
            await providers_module.verify_openai_key(
                "sk-or-secret",
                get_provider("openrouter"),
                client=client,
            )


async def test_verify_key_dispatches_on_the_provider_protocol(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, str]] = []

    async def fake_openai(key: str, provider: object, **kwargs: object) -> None:
        del key, kwargs
        calls.append(("openai", provider.id))

    async def fake_gemini(key: str, endpoint: str) -> None:
        del key
        calls.append(("gemini", endpoint))

    monkeypatch.setattr(providers_module, "verify_openai_key", fake_openai)
    monkeypatch.setattr(providers_module, "verify_gemini_key", fake_gemini)

    await providers_module.verify_key("k", provider=get_provider("openrouter"))
    await providers_module.verify_key("k", provider=get_provider("google"))

    assert calls == [
        ("openai", "openrouter"),
        ("gemini", "https://generativelanguage.googleapis.com"),
    ]
