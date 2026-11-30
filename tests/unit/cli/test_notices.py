"""Tests for shared user-facing notices."""

from __future__ import annotations

from gemini_cli.cli.notices import role_weights_notice


def test_basic_role_has_no_weight_notice() -> None:
    assert role_weights_notice("basic", "gemini-3.8-flash") is None


def test_modern_model_reports_inactive_role_weights() -> None:
    notice = role_weights_notice("code", "gemini-3.8-flash")

    assert notice is not None
    assert "Role weights are inactive" in notice
    assert "system prompt" in notice


def test_legacy_model_has_no_weight_notice() -> None:
    assert role_weights_notice("code", "gemini-3.5-flash") is None


def test_provider_cautioned_model_returns_the_provider_warning() -> None:
    notice = role_weights_notice("code", "gemini-3.1-pro-preview")

    assert notice is not None
    assert "provider recommends temperature 1.0" in notice


def test_custom_model_reports_inactive_role_weights() -> None:
    notice = role_weights_notice("poet", "my-custom-model")

    assert notice is not None
    assert "Role weights are inactive" in notice
