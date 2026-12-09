"""Tests for the Gemini model registry and tool declarations."""

from __future__ import annotations

import dataclasses

import pytest

from gemini_cli.llm import models
from gemini_cli.llm.models import (
    MODEL_REGISTRY,
    ModelInfo,
    ModelTier,
    ToolDefinition,
    UnknownModelError,
    get_fallback,
    get_model,
    list_models,
    resolve_model,
)


def test_registry_contains_current_models() -> None:
    current = {
        "gemini-4-argon",
        "gemini-4-carbon",
        "gemini-4-neon",
        "gemini-4-hydrogen",
        "gemini-3.8-flash",
        "gemini-3.7-flash",
        "gemini-3.6-flash",
        "gemini-3.5-flash",
        "gemini-3.5-flash-lite",
        "gemini-3.1-flash-lite",
        "gemini-3.1-pro-preview",
        "gemini-3-flash-preview",
        "gemini-2.5-flash-lite",
    }

    assert current <= set(MODEL_REGISTRY)
    for name in current:
        model = get_model(name)
        assert model.context_window == 1_048_576
        assert model.max_output_tokens == 65_536
        assert model.display_name
        assert model.description


def test_registry_covers_every_tier() -> None:
    assert get_model("gemini-4-argon").tier is ModelTier.PRO
    assert get_model("gemini-3.8-flash").tier is ModelTier.FLASH
    assert get_model("gemini-3.5-flash-lite").tier is ModelTier.FLASH_LITE
    assert get_model("gemma-4-31b-it").tier is ModelTier.GEMMA


def test_registry_contains_gemma_models() -> None:
    for name in ("gemma-4-31b-it", "gemma-4-26b-a4b-it"):
        model = get_model(name)
        assert model.tier is ModelTier.GEMMA
        assert model.context_window == 131_072
        assert model.max_output_tokens == 8_192
        assert model.fallback is None


def test_resolve_model_returns_registered_metadata() -> None:
    assert resolve_model("gemini-4-argon") is MODEL_REGISTRY["gemini-4-argon"]


def test_resolve_model_accepts_custom_model() -> None:
    model = resolve_model("my-custom-model")

    assert model.name == "my-custom-model"
    assert model.tier is ModelTier.FLASH
    assert model.context_window == 1_048_576
    assert model.max_output_tokens == 65_536
    assert model.fallback is None


@pytest.mark.parametrize("name", ["", " ", "gemini 4", "gemini\n4"])
def test_resolve_model_rejects_invalid_names(name: str) -> None:
    with pytest.raises(UnknownModelError):
        resolve_model(name)


def test_unknown_model_raises_with_available_names() -> None:
    with pytest.raises(UnknownModelError) as excinfo:
        get_model("gemini-3.0-ultra")

    message = str(excinfo.value)
    assert "gemini-3.0-ultra" in message
    assert "gemini-3.8-flash" in message


def test_pro_falls_back_to_flash() -> None:
    fallback = get_fallback("gemini-3.1-pro-preview")

    assert fallback is not None
    assert fallback.name == "gemini-3.8-flash"


def test_flagship_falls_back_to_flash() -> None:
    fallback = get_fallback("gemini-4-argon")

    assert fallback is not None
    assert fallback.name == "gemini-3.8-flash"


def test_lite_model_has_no_fallback() -> None:
    assert get_fallback("gemini-3.1-flash-lite") is None


def test_legacy_models_remain_available() -> None:
    assert get_model("gemini-2.5-flash").fallback == "gemini-3.5-flash-lite"
    assert get_model("gemini-2.5-pro").fallback == "gemini-3.8-flash"
    assert get_model("gemini-2.5-flash-lite").fallback == "gemini-3.5-flash-lite"


def test_unknown_model_fallback_raises() -> None:
    with pytest.raises(UnknownModelError):
        get_fallback("unknown-model")


def test_fallback_returns_single_link_without_looping(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    looped = dataclasses.replace(
        MODEL_REGISTRY["gemini-2.5-pro"], fallback="gemini-2.5-pro"
    )
    monkeypatch.setitem(models.MODEL_REGISTRY, "looping-model", looped)

    fallback = get_fallback("looping-model")

    assert fallback is not None
    assert fallback.name == "gemini-2.5-pro"


def test_list_models_returns_registry_entries() -> None:
    entries = list_models()

    assert entries
    assert all(isinstance(entry, ModelInfo) for entry in entries)
    assert {entry.name for entry in entries} == set(MODEL_REGISTRY)


def test_tool_definition_from_export() -> None:
    definition = ToolDefinition.from_export(
        {
            "name": "read_file",
            "description": "Read a file.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
            },
        }
    )

    assert definition.name == "read_file"
    assert definition.description == "Read a file."
    assert definition.parameters_json_schema["type"] == "object"


def test_tool_definition_prefers_explicit_schema_key() -> None:
    definition = ToolDefinition.from_export(
        {
            "name": "grep",
            "parameters": {"type": "object"},
            "parameters_json_schema": {"type": "object", "properties": {}},
        }
    )

    assert definition.parameters_json_schema == {"type": "object", "properties": {}}


def test_tool_definition_defaults() -> None:
    definition = ToolDefinition(name="noop", description="Does nothing.")

    assert definition.parameters_json_schema == {}


@pytest.mark.parametrize("payload", [{}, {"name": ""}, {"name": 1}])
def test_tool_definition_rejects_missing_name(payload: dict[str, object]) -> None:
    with pytest.raises(ValueError, match="name"):
        ToolDefinition.from_export(payload)


def test_reasoning_models_expose_thinking_levels() -> None:
    for name in (
        "gemini-4-argon",
        "gemini-3.8-flash",
        "gemini-3.5-flash-lite",
        "gemini-3-flash-preview",
    ):
        model = get_model(name)
        assert model.supports_thinking_level
        assert "low" in model.thinking_levels
        assert "minimal" in model.thinking_levels


def test_gemini_31_pro_does_not_support_minimal_thinking() -> None:
    model = get_model("gemini-3.1-pro-preview")

    assert model.supports_thinking_level
    assert "minimal" not in model.thinking_levels
    assert {"low", "medium", "high"} <= model.thinking_levels


def test_non_reasoning_models_have_no_thinking_levels() -> None:
    for name in ("gemini-2.5-pro", "gemini-2.5-flash", "gemma-4-31b-it"):
        assert get_model(name).supports_thinking_level is False


def test_custom_models_have_no_thinking_levels() -> None:
    model = resolve_model("my-custom-model")

    assert model.supports_thinking_level is False
    assert model.thinking_levels == frozenset()


def test_supports_thinking_level_checks_the_specific_level() -> None:
    assert models.supports_thinking_level("gemini-3.8-flash") is True
    assert models.supports_thinking_level("gemini-3.8-flash", "minimal") is True
    assert models.supports_thinking_level("gemini-3.1-pro-preview", "minimal") is False
    assert models.supports_thinking_level("gemini-2.5-flash", "high") is False


def test_thinking_display_falls_back_to_na() -> None:
    assert models.thinking_display("gemini-3.8-flash", "high") == "high"
    assert models.thinking_display("gemini-3.8-flash", "auto") == "auto"
    assert models.thinking_display("gemini-3.1-pro-preview", "minimal") == "n/a"
    assert models.thinking_display("gemini-2.5-flash", "high") == "n/a"


def test_sampling_capability_matches_model_generation() -> None:
    for name in (
        "gemini-4-argon",
        "gemini-3.8-flash",
        "gemini-3.7-flash",
        "gemini-3.6-flash",
    ):
        assert get_model(name).supports_sampling_params is False

    for name in (
        "gemini-3.5-flash",
        "gemini-3.5-flash-lite",
        "gemini-3.1-flash-lite",
        "gemini-3.1-pro-preview",
        "gemini-3-flash-preview",
        "gemini-2.5-pro",
        "gemini-2.5-flash",
        "gemini-2.5-flash-lite",
        "gemma-4-31b-it",
        "gemma-4-26b-a4b-it",
    ):
        assert get_model(name).supports_sampling_params is True


def test_custom_models_have_no_sampling_capability() -> None:
    assert resolve_model("my-custom-model").supports_sampling_params is False


def test_sampling_helper_matches_registry() -> None:
    assert models.supports_sampling_params("gemini-3.5-flash") is True
    assert models.supports_sampling_params("gemini-3.8-flash") is False
    assert models.supports_sampling_params("my-custom-model") is False


def test_sampling_warning_is_only_on_provider_cautioned_models() -> None:
    assert models.sampling_warning_for("gemini-3.1-pro-preview")
    assert models.sampling_warning_for("gemini-3-flash-preview")
    assert models.sampling_warning_for("gemini-3.1-flash-lite")
    assert models.sampling_warning_for("gemini-3.5-flash") is None
    assert models.sampling_warning_for("gemini-3.8-flash") is None


def test_supported_models_are_unfiltered_before_discovery() -> None:
    assert {model.name for model in models.supported_models()} == set(MODEL_REGISTRY)


def test_endpoint_catalog_hides_unreported_builtins() -> None:
    supported = models.register_endpoint_catalog(
        [
            "gemini-3.8-flash",
            "gemini-9-flash-preview",
            "text-embedding-004",
        ]
    )

    assert supported == ["gemini-3.8-flash"]
    assert [model.name for model in models.supported_models()] == ["gemini-3.8-flash"]
    assert models.is_model_supported("gemini-3.8-flash") is True
    assert models.is_model_supported("gemini-9-flash-preview") is False
    assert models.is_model_supported("gemini-4-argon") is False


def test_provider_only_models_are_never_registered() -> None:
    models.register_endpoint_catalog(["gemini-3.8-flash", "gemini-9-flash-preview"])

    with pytest.raises(UnknownModelError):
        get_model("gemini-9-flash-preview")
    assert "gemini-9-flash-preview" not in MODEL_REGISTRY


def test_prefixed_provider_ids_map_to_builtin_models() -> None:
    supported = models.register_endpoint_catalog(["models/google/gemini-3.8-flash"])

    assert supported == ["gemini-3.8-flash"]
    assert models.endpoint_model_id("gemini-3.8-flash") == "google/gemini-3.8-flash"
    assert models.endpoint_model_id("gemini-4-argon") == "gemini-4-argon"


def test_empty_catalog_does_not_hide_every_model() -> None:
    models.register_endpoint_catalog([])
    models.register_endpoint_catalog(["text-embedding-004"])

    assert len(models.supported_models()) == len(MODEL_REGISTRY)


def test_clear_resets_the_endpoint_catalog() -> None:
    models.register_endpoint_catalog(["gemini-3.8-flash"])
    models.clear_endpoint_catalog()

    assert {model.name for model in models.supported_models()} == set(MODEL_REGISTRY)
    assert models.endpoint_model_id("gemini-3.8-flash") == "gemini-3.8-flash"


def test_catalog_with_only_builtins_is_still_cleared() -> None:
    models.register_endpoint_catalog(["gemini-3.8-flash"])
    assert len(models.supported_models()) == 1

    models.clear_endpoint_catalog()

    assert {model.name for model in models.supported_models()} == set(MODEL_REGISTRY)


def test_catalog_with_no_usable_models_empties_the_menu() -> None:
    supported = models.register_endpoint_catalog(["gemini-9-flash-preview"], scanned=5)

    assert supported == []
    assert models.supported_models() == []
    assert models.is_model_supported("gemini-3.8-flash") is False


def test_zero_scanned_entries_leave_the_catalog_unchanged() -> None:
    models.register_endpoint_catalog([], scanned=0)

    assert len(models.supported_models()) == len(MODEL_REGISTRY)
