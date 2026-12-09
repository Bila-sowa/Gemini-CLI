"""Tests for the provider inspection commands."""

from __future__ import annotations

import json

import pytest
from typer.testing import CliRunner

from gemini_cli.auth import AuthenticationError, ProviderDetectionError
from gemini_cli.auth.api_key import ResolvedApiKey
from gemini_cli.cli.app import app
from gemini_cli.cli.commands import providers as providers_module
from gemini_cli.llm.providers import get_provider

runner = CliRunner()


def test_providers_list_shows_the_registry() -> None:
    result = runner.invoke(app, ["providers", "list"])

    assert result.exit_code == 0
    assert "google" in result.stdout
    assert "openrouter" in result.stdout
    assert "https://openrouter.ai/api/v1" in result.stdout


def test_providers_list_json_is_machine_readable() -> None:
    result = runner.invoke(app, ["providers", "list", "--json"])

    assert result.exit_code == 0
    payload = json.loads(result.stdout)
    by_id = {item["id"]: item for item in payload}
    assert by_id["google"]["api_style"] == "gemini"
    assert by_id["openrouter"]["api_style"] == "openai"
    assert by_id["openrouter"]["key_prefixes"] == ["sk-or-"]
    assert by_id["openrouter"]["model_namespace"] == "google"


def test_providers_list_does_not_resolve_credentials(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail(settings: object) -> ResolvedApiKey:
        del settings
        raise AssertionError("providers list must not resolve credentials")

    monkeypatch.setattr(providers_module, "resolve_api_key", fail)

    result = runner.invoke(app, ["providers", "list"])

    assert result.exit_code == 0


@pytest.mark.parametrize(
    ("key", "expected"),
    [
        ("sk-or-v1-secret", "OpenRouter"),
        ("AIzaSyExample", "Google Gemini"),
    ],
)
def test_providers_detect_uses_the_key_prefix(key: str, expected: str) -> None:
    result = runner.invoke(app, ["providers", "detect", "--api-key", key])

    assert result.exit_code == 0
    assert f"Provider: {expected}" in result.stdout
    assert "Detected by: key prefix" in result.stdout
    assert "Verified: no" in result.stdout
    assert key not in result.stdout


def test_providers_detect_defaults_to_google_for_unknown_prefixes() -> None:
    result = runner.invoke(app, ["providers", "detect", "--api-key", "unknown-key"])

    assert result.exit_code == 0
    assert "Provider: Google Gemini (google)" in result.stdout
    assert "Detected by: default" in result.stdout


def test_providers_detect_uses_the_configured_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        providers_module,
        "resolve_api_key",
        lambda settings: ResolvedApiKey(
            key="sk-or-v1-secret",
            source="keyring",
            provider=get_provider("openrouter"),
        ),
    )

    result = runner.invoke(app, ["providers", "detect"])

    assert result.exit_code == 0
    assert "Provider: OpenRouter (openrouter)" in result.stdout
    assert "Detected by: stored provider" in result.stdout
    assert "sk-or-v1-secret" not in result.stdout


def test_providers_detect_reports_a_missing_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def missing(settings: object) -> ResolvedApiKey:
        del settings
        raise AuthenticationError("No Gemini API key found.")

    monkeypatch.setattr(providers_module, "resolve_api_key", missing)

    result = runner.invoke(app, ["providers", "detect"])

    assert result.exit_code == 1
    assert "No Gemini API key found" in result.stderr


async def _fake_probe(key: str) -> object:
    del key
    return get_provider("openrouter")


def test_providers_detect_verifies_with_the_probe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(providers_module, "detect_provider", _fake_probe)

    result = runner.invoke(
        app,
        ["providers", "detect", "--api-key", "sk-or-v1-secret", "--verify"],
    )

    assert result.exit_code == 0
    assert "Provider: OpenRouter" in result.stdout
    assert "Detected by: probe" in result.stdout
    assert "Verified: yes" in result.stdout


def test_providers_detect_verify_failure_exits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def rejected(key: str) -> object:
        del key
        raise ProviderDetectionError("rejected by every provider")

    monkeypatch.setattr(providers_module, "detect_provider", rejected)

    result = runner.invoke(
        app,
        ["providers", "detect", "--api-key", "bad-key", "--verify"],
    )

    assert result.exit_code == 1
    assert "rejected by every provider" in result.stderr
    assert "bad-key" not in result.stderr


def test_providers_help_lists_subcommands() -> None:
    result = runner.invoke(app, ["providers", "--help"])

    assert result.exit_code == 0
    assert "list" in result.stdout
    assert "detect" in result.stdout
