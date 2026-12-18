"""Tests for shared user-facing notices."""

from __future__ import annotations

from gemini_cli.cli.notices import thinking_unavailable_notice


def test_auto_thinking_level_has_no_notice() -> None:
    assert thinking_unavailable_notice("gemini-3.8-flash", "auto") is None


def test_supported_thinking_level_has_no_notice() -> None:
    assert thinking_unavailable_notice("gemini-3.8-flash", "high") is None


def test_model_without_thinking_levels_reports_no_effect() -> None:
    notice = thinking_unavailable_notice("gemini-2.5-flash", "high")

    assert notice is not None
    assert "does not support thinking levels" in notice


def test_unsupported_level_on_supported_model_names_the_level() -> None:
    notice = thinking_unavailable_notice("gemini-3.1-pro-preview", "minimal")

    assert notice is not None
    assert "Thinking level 'minimal' is not supported" in notice
