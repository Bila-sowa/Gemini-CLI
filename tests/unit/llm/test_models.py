"""Tests for the Gemini model registry and tool declarations."""

from __future__ import annotations

import dataclasses

import pytest

from gemini_cli.config.defaults import THINKING_LEVELS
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

    assert supported == ["gemini-3.8-flash", "gemini-9-flash-preview"]
    assert [model.name for model in models.supported_models()] == [
        "gemini-3.8-flash",
        "gemini-9-flash-preview",
    ]
    assert models.is_model_supported("gemini-3.8-flash") is True
    assert models.is_model_supported("gemini-9-flash-preview") is True
    assert models.is_model_supported("gemini-4-argon") is False


def test_discovered_models_are_registered_without_fallback() -> None:
    models.register_endpoint_catalog(["gemini-3.8-flash", "gemini-9-flash-preview"])

    discovered = get_model("gemini-9-flash-preview")
    assert discovered.fallback is None
    assert discovered.context_window == models.CUSTOM_MODEL_CONTEXT_WINDOW
    assert "gemini-9-flash-preview" in MODEL_REGISTRY


def test_non_gemini_models_are_never_registered() -> None:
    supported = models.register_endpoint_catalog(
        ["meta-llama/llama-3.1-70b-instruct", "gemini-3.8-flash"]
    )

    assert supported == ["gemini-3.8-flash"]
    assert "llama-3.1-70b-instruct" not in MODEL_REGISTRY


def test_provider_metadata_enriches_a_builtin_model() -> None:
    from gemini_cli.llm.catalog import DiscoveredModel

    models.register_endpoint_catalog(
        [
            DiscoveredModel(
                provider_id="google/gemini-3.8-flash",
                display_name="Gemini 3.8 Flash (provider)",
                description="Provider description.",
                context_window=500_000,
                max_output_tokens=32_000,
                reasoning=True,
            )
        ]
    )

    enriched = get_model("gemini-3.8-flash")
    assert enriched.display_name == "Gemini 3.8 Flash (provider)"
    assert enriched.description == "Provider description."
    assert enriched.context_window == 500_000
    assert enriched.max_output_tokens == 32_000
    assert enriched.thinking_levels == frozenset(THINKING_LEVELS)
    assert models.endpoint_model_id("gemini-3.8-flash") == "google/gemini-3.8-flash"


def test_provider_metadata_never_broadens_sampling_support() -> None:
    from gemini_cli.llm.catalog import DiscoveredModel

    models.register_endpoint_catalog(
        [
            DiscoveredModel(
                provider_id="gemini-3.8-flash",
                sampling_params=frozenset({"temperature", "top_p", "top_k"}),
            )
        ]
    )

    assert get_model("gemini-3.8-flash").supports_sampling_params is False


def test_provider_metadata_can_remove_unsupported_thinking() -> None:
    from gemini_cli.llm.catalog import DiscoveredModel

    models.register_endpoint_catalog(
        [
            DiscoveredModel(
                provider_id="gemini-3.8-flash",
                reasoning=False,
            )
        ]
    )

    assert get_model("gemini-3.8-flash").thinking_levels == frozenset()


def test_discovered_models_get_provider_metadata() -> None:
    from gemini_cli.llm.catalog import DiscoveredModel

    models.register_endpoint_catalog(
        [
            DiscoveredModel(
                provider_id="google/gemini-9-flash-preview",
                display_name="Gemini 9 Flash Preview",
                context_window=2_000_000,
                max_output_tokens=128_000,
                reasoning=True,
                sampling_params=frozenset({"temperature", "tools"}),
            )
        ]
    )

    discovered = get_model("gemini-9-flash-preview")
    assert discovered.display_name == "Gemini 9 Flash Preview"
    assert discovered.context_window == 2_000_000
    assert discovered.max_output_tokens == 128_000
    assert discovered.thinking_levels == frozenset(THINKING_LEVELS)
    assert discovered.supports_sampling_params is True
    assert models.endpoint_model_id("gemini-9-flash-preview") == (
        "google/gemini-9-flash-preview"
    )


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
    models.register_endpoint_catalog(["gemini-3.8-flash", "gemini-9-flash-preview"])
    models.clear_endpoint_catalog()

    assert {model.name for model in models.supported_models()} == set(MODEL_REGISTRY)
    assert "gemini-9-flash-preview" not in MODEL_REGISTRY
    assert models.endpoint_model_id("gemini-3.8-flash") == "gemini-3.8-flash"
    assert models.endpoint_catalog_summary() is None


def test_catalog_with_only_builtins_is_still_cleared() -> None:
    models.register_endpoint_catalog(["gemini-3.8-flash"])
    assert len(models.supported_models()) == 1

    models.clear_endpoint_catalog()

    assert {model.name for model in models.supported_models()} == set(MODEL_REGISTRY)


def test_catalog_with_no_usable_models_empties_the_menu() -> None:
    supported = models.register_endpoint_catalog(
        ["meta-llama/llama-3.1-70b-instruct"],
        scanned=5,
    )

    assert supported == []
    assert models.supported_models() == []
    assert models.is_model_supported("gemini-3.8-flash") is False
    summary = models.endpoint_catalog_summary()
    assert summary is not None
    assert summary.scanned == 5
    assert summary.supported == 0


def test_summary_reports_provider_only_models() -> None:
    models.register_endpoint_catalog(
        ["gemini-3.8-flash", "gemini-9-flash-preview"],
        scanned=10,
    )

    summary = models.endpoint_catalog_summary()

    assert summary is not None
    assert summary.scanned == 10
    assert summary.chat_capable == 2
    assert summary.supported == 2
    assert summary.provider_only == 1


def test_zero_scanned_entries_leave_the_catalog_unchanged() -> None:
    models.register_endpoint_catalog([], scanned=0)

    assert len(models.supported_models()) == len(MODEL_REGISTRY)
