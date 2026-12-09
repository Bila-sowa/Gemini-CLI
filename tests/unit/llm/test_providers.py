"""Tests for the provider registry and API-key prefix detection."""

from __future__ import annotations

import pytest

from gemini_cli.config.defaults import DEFAULT_BASE_URL
from gemini_cli.llm.providers import (
    PROVIDERS,
    ApiStyle,
    UnknownProviderError,
    custom_provider,
    default_provider,
    get_provider,
    list_providers,
    provider_for_key,
    provider_for_url,
)


def test_google_is_the_default_provider() -> None:
    provider = default_provider()

    assert provider.id == "google"
    assert provider.base_url == DEFAULT_BASE_URL


def test_list_providers_starts_with_google() -> None:
    providers = list_providers()

    assert providers[0].id == "google"
    assert {provider.id for provider in providers} == set(PROVIDERS)


def test_get_provider_is_case_insensitive() -> None:
    assert get_provider(" OpenRouter ") is get_provider("openrouter")


def test_unknown_provider_lists_the_available_ids() -> None:
    with pytest.raises(UnknownProviderError, match="google, openrouter"):
        get_provider("azure")


@pytest.mark.parametrize(
    ("key", "provider_id"),
    [
        ("AIzaSyExample", "google"),
        ("sk-or-v1-example", "openrouter"),
    ],
)
def test_key_prefix_selects_a_provider(key: str, provider_id: str) -> None:
    provider = provider_for_key(key)

    assert provider is not None
    assert provider.id == provider_id


@pytest.mark.parametrize("key", ["", "   ", "unknown-format"])
def test_unknown_prefix_returns_none(key: str) -> None:
    assert provider_for_key(key) is None


def test_provider_for_url_matches_registered_endpoints() -> None:
    provider = provider_for_url("https://generativelanguage.googleapis.com/")

    assert provider is not None
    assert provider.id == "google"


def test_provider_for_url_returns_none_for_unknown_endpoints() -> None:
    assert provider_for_url("https://gateway.example.com/gemini") is None


def test_custom_provider_uses_the_host_as_display_name() -> None:
    provider = custom_provider("https://gateway.example.com/gemini/")

    assert provider.id == "custom"
    assert provider.base_url == "https://gateway.example.com/gemini"
    assert "gateway.example.com" in provider.display_name


def test_google_speaks_the_gemini_protocol() -> None:
    assert get_provider("google").api_style is ApiStyle.GEMINI


def test_openrouter_speaks_the_openai_protocol() -> None:
    provider = get_provider("openrouter")

    assert provider.api_style is ApiStyle.OPENAI
    assert provider.base_url == "https://openrouter.ai/api/v1"


def test_openrouter_namespaces_unqualified_model_ids() -> None:
    assert get_provider("openrouter").model_namespace == "google"
    assert get_provider("google").model_namespace == ""


def test_custom_gateways_default_to_the_gemini_protocol() -> None:
    assert custom_provider("https://gateway.example.com/gemini").api_style is (
        ApiStyle.GEMINI
    )
