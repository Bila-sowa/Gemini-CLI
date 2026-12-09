"""Tests for provider catalogue filtering."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from gemini_cli.llm.catalog import (
    entry_name,
    is_chat_model_name,
    outputs_text,
    supports_generate_content,
    supports_tools,
    tool_capable_model_names,
)


def test_entry_name_strips_the_gemini_prefix() -> None:
    entry = SimpleNamespace(name="models/gemini-3.8-flash")

    assert entry_name(entry) == "gemini-3.8-flash"


def test_entry_name_reads_openai_style_ids() -> None:
    assert entry_name({"id": "google/gemini-3.8-flash"}) == "google/gemini-3.8-flash"


def test_entry_name_prefers_name_over_id() -> None:
    entry = {"name": "models/gemini-3.8-flash", "id": "google/other"}

    assert entry_name(entry) == "gemini-3.8-flash"


def test_entry_name_rejects_entries_without_a_name_or_id() -> None:
    assert entry_name({}) is None
    assert entry_name({"name": "  ", "id": ""}) is None


@pytest.mark.parametrize(
    "name",
    [
        "gemini-2.5-flash-image",
        "google/nano-banana",
        "google/gemini-4-decision",
        "gemini-2.5-flash-native-audio",
        "gemini-live-2.5-flash-preview",
        "gemini-2.5-computer-use-preview",
        "gemini-embedding-001",
    ],
)
def test_non_chat_names_are_rejected(name: str) -> None:
    assert is_chat_model_name(name) is False


@pytest.mark.parametrize(
    "name",
    [
        "gemini-3.8-flash",
        "google/gemini-4-argon",
        "gemma-4-31b-it",
    ],
)
def test_chat_names_are_accepted(name: str) -> None:
    assert is_chat_model_name(name) is True


def test_missing_capability_fields_are_treated_as_unknown() -> None:
    entry = SimpleNamespace(name="custom-model")

    assert supports_generate_content(entry) is True
    assert supports_tools(entry) is True
    assert outputs_text(entry) is True


def test_entries_without_tools_are_rejected() -> None:
    entry = SimpleNamespace(
        name="google/gemini-4-no-tools",
        supported_parameters=["temperature", "top_p"],
        architecture={"output_modalities": ["text"]},
    )

    assert supports_tools(entry) is False


def test_entries_with_non_text_output_are_rejected() -> None:
    entry = SimpleNamespace(
        name="google/gemini-4-image",
        supported_parameters=["tools"],
        architecture={"output_modalities": ["image"]},
    )

    assert outputs_text(entry) is False


def test_entries_without_generate_content_are_rejected() -> None:
    entry = SimpleNamespace(
        name="gemini-live-2.5",
        supported_actions=["bidiGenerateContent"],
    )

    assert supports_generate_content(entry) is False


def test_tool_capable_model_names_applies_every_check() -> None:
    entries = [
        SimpleNamespace(
            name="google/gemini-3.8-flash",
            supported_parameters=["tools"],
            architecture={"output_modalities": ["text"]},
        ),
        SimpleNamespace(
            name="google/gemini-2.5-flash-image",
            supported_parameters=["tools"],
            architecture={"output_modalities": ["text"]},
        ),
        SimpleNamespace(
            name="google/gemini-4-no-tools",
            supported_parameters=["temperature"],
            architecture={"output_modalities": ["text"]},
        ),
        SimpleNamespace(
            name="google/gemini-4-image-out",
            supported_parameters=["tools"],
            architecture={"output_modalities": ["image"]},
        ),
        SimpleNamespace(
            name="google/gemini-4-decisions",
            supported_parameters=[],
            architecture={"output_modalities": ["decisions"]},
        ),
    ]

    assert tool_capable_model_names(entries) == ["google/gemini-3.8-flash"]


def test_tool_capable_model_names_reads_openai_entries() -> None:
    entries = [
        {
            "id": "google/gemini-3.8-flash",
            "supported_parameters": ["tools"],
            "architecture": {"output_modalities": ["text"]},
        },
        {
            "id": "google/gemini-4-carbon",
            "supported_parameters": ["tools"],
            "architecture": {"output_modalities": ["image"]},
        },
    ]

    assert tool_capable_model_names(entries) == ["google/gemini-3.8-flash"]
