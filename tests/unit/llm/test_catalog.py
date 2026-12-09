"""Tests for provider catalogue filtering."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from gemini_cli.llm.catalog import (
    discovered_models,
    entry_metadata,
    entry_name,
    is_chat_model_name,
    is_gemini_model_name,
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


def test_entry_name_prefers_the_request_id() -> None:
    entry = {"name": "Google: Gemini 3.8 Flash", "id": "models/google/gemini-3.8-flash"}

    assert entry_name(entry) == "google/gemini-3.8-flash"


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
        "gemini-omni-1.2-flash",
        "gemini-omni-flash-preview",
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


def test_openai_entries_expose_metadata() -> None:
    entry = {
        "id": "google/gemini-2.5-flash",
        "name": "Google: Gemini 2.5 Flash",
        "description": "Fast Gemini model.",
        "context_length": 1_048_576,
        "top_provider": {"max_completion_tokens": 65_536},
        "supported_parameters": ["tools", "temperature", "reasoning"],
        "architecture": {"output_modalities": ["text"]},
    }

    metadata = entry_metadata(entry)

    assert metadata is not None
    assert metadata.provider_id == "google/gemini-2.5-flash"
    assert metadata.display_name == "Google: Gemini 2.5 Flash"
    assert metadata.description == "Fast Gemini model."
    assert metadata.context_window == 1_048_576
    assert metadata.max_output_tokens == 65_536
    assert metadata.reasoning is True
    assert metadata.sampling_params == frozenset({"tools", "temperature", "reasoning"})


def test_google_entries_expose_metadata() -> None:
    entry = SimpleNamespace(
        name="models/gemini-3.8-flash",
        display_name="Gemini 3.8 Flash",
        description="Balanced model.",
        input_token_limit=1_048_576,
        output_token_limit=65_536,
        supported_actions=["generateContent"],
    )

    metadata = entry_metadata(entry)

    assert metadata is not None
    assert metadata.provider_id == "gemini-3.8-flash"
    assert metadata.display_name == "Gemini 3.8 Flash"
    assert metadata.context_window == 1_048_576
    assert metadata.max_output_tokens == 65_536
    assert metadata.reasoning is None
    assert metadata.sampling_params is None


def test_google_entries_report_thinking_support() -> None:
    entry = SimpleNamespace(
        name="models/gemini-2.5-flash",
        display_name="Gemini 2.5 Flash",
        thinking=True,
        supported_actions=["generateContent"],
    )

    metadata = entry_metadata(entry)

    assert metadata is not None
    assert metadata.reasoning is True


def test_non_gemini_models_are_ignored() -> None:
    entry = {
        "id": "meta-llama/llama-3.1-70b-instruct",
        "supported_parameters": ["tools"],
        "architecture": {"output_modalities": ["text"]},
    }

    assert entry_metadata(entry) is None
    assert is_gemini_model_name("meta-llama/llama-3.1-70b-instruct") is False


def test_discovered_models_returns_metadata_for_each_usable_entry() -> None:
    entries = [
        {"id": "google/gemini-3.8-flash", "supported_parameters": ["tools"]},
        {
            "id": "google/gemini-4-carbon",
            "supported_parameters": ["tools"],
            "architecture": {"output_modalities": ["image"]},
        },
        {"id": "meta-llama/llama-3.1-70b-instruct", "supported_parameters": ["tools"]},
    ]

    discovered = discovered_models(entries)

    assert [model.provider_id for model in discovered] == ["google/gemini-3.8-flash"]


def test_invalid_limits_are_ignored() -> None:
    entry = {
        "id": "google/gemini-2.5-flash",
        "context_length": -1,
        "top_provider": {"max_completion_tokens": "n/a"},
        "supported_parameters": ["tools"],
    }

    metadata = entry_metadata(entry)

    assert metadata is not None
    assert metadata.context_window is None
    assert metadata.max_output_tokens is None
