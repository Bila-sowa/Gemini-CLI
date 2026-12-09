"""Supported Gemini and Gemma models, tool declarations, and fallback policy."""

from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from enum import StrEnum
from typing import Any

from gemini_cli.config.defaults import AUTO_THINKING_LEVEL, THINKING_LEVELS
from gemini_cli.llm.catalog import (
    DiscoveredModel,
    is_chat_model_name,
    is_gemini_model_name,
)

logger = logging.getLogger(__name__)

# Conservative metadata for a model that is configured by hand but absent from
# the registry. The limits are the largest published Gemini 4 window, so a
# custom model is never rejected locally for being too small.
CUSTOM_MODEL_CONTEXT_WINDOW = 1_048_576
CUSTOM_MODEL_MAX_OUTPUT_TOKENS = 65_536

# Provider catalogues can report implausible limits; ignore values outside
# these bounds instead of breaking context accounting.
_MAX_DISCOVERED_CONTEXT_WINDOW = 10_000_000
_MAX_DISCOVERED_OUTPUT_TOKENS = 1_000_000
_MAX_DISPLAY_NAME_CHARS = 80
_DISCOVERED_DESCRIPTION = "Model discovered from the configured API endpoint."
_SAMPLING_PARAMS = frozenset({"temperature", "top_p", "top_k"})

# Thinking levels supported by the Gemini 3/4 families. Gemini 3.1 Pro does not
# expose ``minimal``; the other reasoning models in the registry accept all of
# them. Models with no thinking levels ignore the setting entirely.
_ALL_THINKING_LEVELS = frozenset(THINKING_LEVELS)
_PRO_THINKING_LEVELS = frozenset({"low", "medium", "high"})

# Gemini 3.1 Pro and the Gemini 3 preview models still accept sampling
# parameters, but the provider recommends keeping temperature at 1.0. The
# application honors an explicit role profile and tells the user about the
# trade-off instead of silently ignoring it.
_PROVIDER_SAMPLING_WARNING = (
    "This model accepts role weights, but the provider recommends temperature "
    "1.0 for reasoning quality; lowering it may degrade complex tasks."
)

# Custom models are resolved for every request; warn once per name so an
# unsupported hand-written value is visible without flooding the log.
_warned_custom_models: set[str] = set()


class ModelTier(StrEnum):
    """Coarse capability class used for documentation and selection UIs."""

    FLASH = "flash"
    FLASH_LITE = "flash_lite"
    PRO = "pro"
    GEMMA = "gemma"


@dataclass(frozen=True)
class ModelInfo:
    """Metadata for a supported model."""

    name: str
    display_name: str
    tier: ModelTier
    context_window: int
    max_output_tokens: int
    description: str
    fallback: str | None = None
    thinking_levels: frozenset[str] = field(default_factory=frozenset)
    supports_sampling_params: bool = False
    sampling_warning: str | None = None

    @property
    def supports_thinking_level(self) -> bool:
        """Return whether the model exposes controllable thinking levels."""
        return bool(self.thinking_levels)


@dataclass(frozen=True)
class CatalogSummary:
    """Counts from the last successful endpoint discovery."""

    scanned: int
    chat_capable: int
    supported: int
    provider_only: int


# Registry of known text models, newest first. ``fallback`` points to another
# registry entry and is followed at most once. Custom models are resolved by
# :func:`resolve_model` and deliberately have no fallback.
#
# Limits are taken from the published model cards (November 2026). Gemma
# entries use the open-model context and output limits. The 2.5 entries remain
# available for existing users but are marked as legacy.
BUILTIN_MODEL_REGISTRY: dict[str, ModelInfo] = {
    "gemini-4-argon": ModelInfo(
        name="gemini-4-argon",
        display_name="Gemini 4 Argon",
        tier=ModelTier.PRO,
        context_window=1_048_576,
        max_output_tokens=65_536,
        description=(
            "Flagship reasoning for complex engineering, science, and long agent runs."
        ),
        fallback="gemini-3.8-flash",
        thinking_levels=_ALL_THINKING_LEVELS,
    ),
    "gemini-4-carbon": ModelInfo(
        name="gemini-4-carbon",
        display_name="Gemini 4 Carbon",
        tier=ModelTier.PRO,
        context_window=1_048_576,
        max_output_tokens=65_536,
        description=(
            "Balanced Gemini 4 Pro model for agentic coding and long-context workflows."
        ),
        fallback="gemini-4-hydrogen",
        thinking_levels=_ALL_THINKING_LEVELS,
    ),
    "gemini-4-neon": ModelInfo(
        name="gemini-4-neon",
        display_name="Gemini 4 Neon",
        tier=ModelTier.PRO,
        context_window=1_048_576,
        max_output_tokens=65_536,
        description=(
            "Fast Gemini 4 Pro model for high-throughput agents and precise tool use."
        ),
        fallback="gemini-4-hydrogen",
        thinking_levels=_ALL_THINKING_LEVELS,
    ),
    "gemini-4-hydrogen": ModelInfo(
        name="gemini-4-hydrogen",
        display_name="Gemini 4 Hydrogen",
        tier=ModelTier.FLASH,
        context_window=1_048_576,
        max_output_tokens=65_536,
        description=(
            "Efficient Gemini 4 Flash model for everyday agent tasks and subagents."
        ),
        fallback="gemini-3.8-flash",
        thinking_levels=_ALL_THINKING_LEVELS,
    ),
    "gemma-4-31b-it": ModelInfo(
        name="gemma-4-31b-it",
        display_name="Gemma 4 31B",
        tier=ModelTier.GEMMA,
        context_window=131_072,
        max_output_tokens=8_192,
        description=("Open Gemma 4 model for local-style agent work and tool calling."),
        supports_sampling_params=True,
    ),
    "gemma-4-26b-a4b-it": ModelInfo(
        name="gemma-4-26b-a4b-it",
        display_name="Gemma 4 26B",
        tier=ModelTier.GEMMA,
        context_window=131_072,
        max_output_tokens=8_192,
        description=(
            "Efficient open Gemma 4 mixture-of-experts model for agent tasks."
        ),
        supports_sampling_params=True,
    ),
    "gemini-3.8-flash": ModelInfo(
        name="gemini-3.8-flash",
        display_name="Gemini 3.8 Flash",
        tier=ModelTier.FLASH,
        context_window=1_048_576,
        max_output_tokens=65_536,
        description=(
            "Most intelligent Flash model for long-horizon coding and "
            "autonomous agents."
        ),
        fallback="gemini-3.6-flash",
        thinking_levels=_ALL_THINKING_LEVELS,
    ),
    "gemini-3.7-flash": ModelInfo(
        name="gemini-3.7-flash",
        display_name="Gemini 3.7 Flash",
        tier=ModelTier.FLASH,
        context_window=1_048_576,
        max_output_tokens=65_536,
        description=("Previous Flash generation for reliable everyday agent tasks."),
        fallback="gemini-3.8-flash",
        thinking_levels=_ALL_THINKING_LEVELS,
    ),
    "gemini-3.6-flash": ModelInfo(
        name="gemini-3.6-flash",
        display_name="Gemini 3.6 Flash",
        tier=ModelTier.FLASH,
        context_window=1_048_576,
        max_output_tokens=65_536,
        description="Previous-generation Flash for agentic coding and everyday tasks.",
        fallback="gemini-3.5-flash-lite",
        thinking_levels=_ALL_THINKING_LEVELS,
    ),
    "gemini-3.5-flash": ModelInfo(
        name="gemini-3.5-flash",
        display_name="Gemini 3.5 Flash",
        tier=ModelTier.FLASH,
        context_window=1_048_576,
        max_output_tokens=65_536,
        description="Older Flash generation for general assistant and tool tasks.",
        fallback="gemini-3.6-flash",
        thinking_levels=_ALL_THINKING_LEVELS,
        supports_sampling_params=True,
    ),
    "gemini-3.5-flash-lite": ModelInfo(
        name="gemini-3.5-flash-lite",
        display_name="Gemini 3.5 Flash-Lite",
        tier=ModelTier.FLASH_LITE,
        context_window=1_048_576,
        max_output_tokens=65_536,
        description="Fast, low-cost 3.5 model for high-throughput and subagent tasks.",
        fallback="gemini-3.1-flash-lite",
        thinking_levels=_ALL_THINKING_LEVELS,
        supports_sampling_params=True,
    ),
    "gemini-3.1-flash-lite": ModelInfo(
        name="gemini-3.1-flash-lite",
        display_name="Gemini 3.1 Flash-Lite",
        tier=ModelTier.FLASH_LITE,
        context_window=1_048_576,
        max_output_tokens=65_536,
        description="Low-latency 3.1 model for high-frequency lightweight tasks.",
        thinking_levels=_ALL_THINKING_LEVELS,
        supports_sampling_params=True,
        sampling_warning=_PROVIDER_SAMPLING_WARNING,
    ),
    "gemini-3.1-pro-preview": ModelInfo(
        name="gemini-3.1-pro-preview",
        display_name="Gemini 3.1 Pro Preview",
        tier=ModelTier.PRO,
        context_window=1_048_576,
        max_output_tokens=65_536,
        description="Preview Pro for precise tool use and multi-step workflows.",
        fallback="gemini-3.8-flash",
        thinking_levels=_PRO_THINKING_LEVELS,
        supports_sampling_params=True,
        sampling_warning=_PROVIDER_SAMPLING_WARNING,
    ),
    "gemini-3-flash-preview": ModelInfo(
        name="gemini-3-flash-preview",
        display_name="Gemini 3 Flash Preview",
        tier=ModelTier.FLASH,
        context_window=1_048_576,
        max_output_tokens=65_536,
        description="Preview Flash with strong multimodal and agentic coding skills.",
        fallback="gemini-3.8-flash",
        thinking_levels=_ALL_THINKING_LEVELS,
        supports_sampling_params=True,
        sampling_warning=_PROVIDER_SAMPLING_WARNING,
    ),
    "gemini-2.5-pro": ModelInfo(
        name="gemini-2.5-pro",
        display_name="Gemini 2.5 Pro (legacy)",
        tier=ModelTier.PRO,
        context_window=1_048_576,
        max_output_tokens=65_536,
        description="Legacy Pro model; prefer Gemini 4 Argon.",
        fallback="gemini-3.8-flash",
        supports_sampling_params=True,
    ),
    "gemini-2.5-flash": ModelInfo(
        name="gemini-2.5-flash",
        display_name="Gemini 2.5 Flash (legacy)",
        tier=ModelTier.FLASH,
        context_window=1_048_576,
        max_output_tokens=65_536,
        description="Legacy Flash model; prefer Gemini 3.8 Flash.",
        fallback="gemini-3.5-flash-lite",
        supports_sampling_params=True,
    ),
    "gemini-2.5-flash-lite": ModelInfo(
        name="gemini-2.5-flash-lite",
        display_name="Gemini 2.5 Flash-Lite (legacy)",
        tier=ModelTier.FLASH_LITE,
        context_window=1_048_576,
        max_output_tokens=65_536,
        description="Legacy low-cost model; prefer Gemini 3.5 Flash-Lite.",
        fallback="gemini-3.5-flash-lite",
        supports_sampling_params=True,
    ),
}


# Names the active endpoint reported. ``None`` means discovery has not produced
# a usable answer yet, so every known model is offered. Once a catalog arrives,
# the menu is restricted to the models it contains.
_endpoint_models: frozenset[str] | None = None

# Provider ids reported for models, for endpoints that prefix names
# (``google/gemini-3.8-flash``). Requests use the provider id while the
# registry, history, and menu keep the stable canonical name.
_endpoint_model_ids: dict[str, str] = {}

# Counts from the last successful discovery, used to explain what happened.
_endpoint_summary: CatalogSummary | None = None

# The CLI's model registry. Built-in entries keep their published metadata;
# provider catalogues can enrich them and add Gemini/Gemma tool-capable models.
MODEL_REGISTRY: dict[str, ModelInfo] = dict(BUILTIN_MODEL_REGISTRY)


class UnknownModelError(ValueError):
    """Raised when a model name is empty, malformed, or not registered."""

    def __init__(self, name: str) -> None:
        available = ", ".join(sorted(_all_model_names()))
        super().__init__(f"Unknown model '{name}'. Available: {available}")
        self.name = name


def _all_model_names() -> set[str]:
    """Return every model name the CLI currently knows."""
    return set(MODEL_REGISTRY)


@dataclass(frozen=True)
class ToolDefinition:
    """A tool declaration the model may call.

    The class deliberately avoids SDK types. ``parameters_json_schema`` follows
    JSON Schema, as produced by ``ToolRegistry.export_schemas()``.
    """

    name: str
    description: str
    parameters_json_schema: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_export(cls, payload: Mapping[str, Any]) -> ToolDefinition:
        """Build a definition from a registry export entry.

        Raises:
            ValueError: if ``name`` is missing or empty.
        """
        name = payload.get("name")
        if not isinstance(name, str) or not name.strip():
            msg = "Tool definition is missing a non-empty 'name'."
            raise ValueError(msg)

        description = payload.get("description")
        schema = payload.get("parameters_json_schema", payload.get("parameters"))
        return cls(
            name=name,
            description=description if isinstance(description, str) else "",
            parameters_json_schema=dict(schema) if isinstance(schema, Mapping) else {},
        )


def _is_valid_custom_model_name(name: str) -> bool:
    """Return whether *name* is safe to send to the provider as-is."""
    if not name or len(name) > 256:
        return False
    return all(
        character.isprintable() and not character.isspace() for character in name
    )


def get_model(name: str) -> ModelInfo:
    """Look up a registered model by its API name.

    Raises:
        UnknownModelError: if the model is not registered.
    """
    try:
        return MODEL_REGISTRY[name]
    except KeyError:
        raise UnknownModelError(name) from None


def resolve_model(name: str) -> ModelInfo:
    """Resolve a configured model name, accepting well-formed custom models.

    Registered models keep their published metadata. A non-empty, printable
    name without whitespace that is not in the registry is treated as a custom
    model with conservative generic metadata and no fallback. This keeps a
    hand-written ``.env`` value from stopping the application at startup; the
    provider still reports an error if the model does not exist.

    Raises:
        UnknownModelError: if *name* is empty or contains whitespace or control
            characters.
    """
    if not _is_valid_custom_model_name(name):
        raise UnknownModelError(name)

    known = MODEL_REGISTRY.get(name)
    if known is not None:
        return known

    if name not in _warned_custom_models:
        _warned_custom_models.add(name)
        logger.warning("Using custom model %r with generic metadata.", name)
    return ModelInfo(
        name=name,
        display_name=name,
        tier=ModelTier.FLASH,
        context_window=CUSTOM_MODEL_CONTEXT_WINDOW,
        max_output_tokens=CUSTOM_MODEL_MAX_OUTPUT_TOKENS,
        description="Custom model from configuration; metadata is generic.",
        fallback=None,
    )


def canonical_model_name(name: str) -> str:
    """Normalize a provider model id to the CLI's registry key.

    Google prefixes ids with ``models/`` and OpenAI-style providers may prefix
    them with an organization (``google/gemini-3.8-flash``). The last path
    segment is the stable name the CLI registers.
    """
    normalized = name.strip().removeprefix("models/")
    return normalized.rsplit("/", 1)[-1]


def _reset_registry() -> None:
    """Restore the registry to built-in entries only."""
    MODEL_REGISTRY.clear()
    MODEL_REGISTRY.update(BUILTIN_MODEL_REGISTRY)


def _sampling_supported(parameters: frozenset[str] | None) -> bool:
    return bool(parameters is not None and (_SAMPLING_PARAMS & parameters))


def _effective_builtin(base: ModelInfo, metadata: DiscoveredModel) -> ModelInfo:
    """Merge provider metadata into a built-in model without losing identity.

    Display fields and limits come from the provider when present. Thinking
    levels can be added when the provider advertises reasoning or removed when
    it explicitly does not. Sampling is only ever narrowed, never broadened.
    """
    updates: dict[str, Any] = {}

    display = metadata.display_name
    if display and display.strip():
        updates["display_name"] = display.strip()[:_MAX_DISPLAY_NAME_CHARS]
    if metadata.description:
        updates["description"] = metadata.description
    if (
        metadata.context_window
        and 0 < metadata.context_window <= _MAX_DISCOVERED_CONTEXT_WINDOW
    ):
        updates["context_window"] = metadata.context_window
    if (
        metadata.max_output_tokens
        and 0 < metadata.max_output_tokens <= _MAX_DISCOVERED_OUTPUT_TOKENS
    ):
        updates["max_output_tokens"] = metadata.max_output_tokens

    if metadata.reasoning is True and not base.thinking_levels:
        updates["thinking_levels"] = frozenset(THINKING_LEVELS)
    elif metadata.reasoning is False and base.thinking_levels:
        updates["thinking_levels"] = frozenset()

    if metadata.sampling_params is not None:
        updates["supports_sampling_params"] = (
            base.supports_sampling_params
            and _sampling_supported(metadata.sampling_params)
        )

    return replace(base, **updates) if updates else base


def _discovered_info(metadata: DiscoveredModel, canonical: str) -> ModelInfo:
    """Build metadata for a Gemini/Gemma model the CLI registry did not know."""
    display = (metadata.display_name or canonical).strip()[:_MAX_DISPLAY_NAME_CHARS]
    context_window = metadata.context_window
    if not context_window or context_window > _MAX_DISCOVERED_CONTEXT_WINDOW:
        context_window = CUSTOM_MODEL_CONTEXT_WINDOW
    max_output_tokens = metadata.max_output_tokens
    if not max_output_tokens or max_output_tokens > _MAX_DISCOVERED_OUTPUT_TOKENS:
        max_output_tokens = CUSTOM_MODEL_MAX_OUTPUT_TOKENS
    return ModelInfo(
        name=canonical,
        display_name=display or canonical,
        tier=ModelTier.FLASH,
        context_window=context_window,
        max_output_tokens=max_output_tokens,
        description=metadata.description or _DISCOVERED_DESCRIPTION,
        fallback=None,
        thinking_levels=(
            frozenset(THINKING_LEVELS) if metadata.reasoning else frozenset()
        ),
        supports_sampling_params=_sampling_supported(metadata.sampling_params),
    )


def register_endpoint_catalog(
    entries: Iterable[DiscoveredModel | str],
    *,
    scanned: int | None = None,
) -> list[str]:
    """Register the Gemini/Gemma tool-capable models an endpoint offers.

    Built-in models keep their identity and gain provider metadata when the
    catalogue supplies it. Additional Gemini/Gemma models are registered with
    the catalogue's metadata, or conservative defaults. Non-Gemini, non-chat,
    and malformed entries are ignored.

    ``scanned`` is the number of raw catalogue entries the endpoint returned. A
    non-empty catalogue where every entry was filtered out is authoritative: it
    means the provider offers no usable model, so the menu is emptied rather
    than falling back to built-ins that may not exist. A missing or zero count
    leaves the current catalog unchanged.

    Returns:
        The canonical model names the endpoint supports, in catalogue order.
    """
    candidates: list[DiscoveredModel] = []
    for entry in entries:
        metadata = (
            entry
            if isinstance(entry, DiscoveredModel)
            else DiscoveredModel(provider_id=str(entry))
        )
        provider_id = metadata.provider_id.strip().removeprefix("models/")
        canonical = canonical_model_name(provider_id)
        if not (
            _is_valid_custom_model_name(canonical)
            and is_chat_model_name(canonical)
            and is_gemini_model_name(canonical)
        ):
            continue
        candidates.append(replace(metadata, provider_id=provider_id))

    supported: list[str] = []
    provider_ids: dict[str, str] = {}
    effective: dict[str, ModelInfo] = {}
    seen: set[str] = set()
    for metadata in candidates:
        canonical = canonical_model_name(metadata.provider_id)
        if canonical in seen:
            continue
        seen.add(canonical)
        supported.append(canonical)
        if metadata.provider_id != canonical:
            provider_ids[canonical] = metadata.provider_id

        base = BUILTIN_MODEL_REGISTRY.get(canonical)
        effective[canonical] = (
            _effective_builtin(base, metadata)
            if base is not None
            else _discovered_info(metadata, canonical)
        )

    global _endpoint_models, _endpoint_summary
    scanned_count = scanned if scanned is not None else len(candidates)
    if not supported:
        if scanned:
            # The endpoint answered but nothing usable survived the filters.
            _endpoint_models = frozenset()
            _endpoint_model_ids.clear()
            _reset_registry()
            _endpoint_summary = CatalogSummary(
                scanned=scanned_count,
                chat_capable=len(candidates),
                supported=0,
                provider_only=0,
            )
        return []

    _endpoint_models = frozenset(supported)
    _endpoint_model_ids.clear()
    _endpoint_model_ids.update(provider_ids)
    _reset_registry()
    MODEL_REGISTRY.update(effective)
    _endpoint_summary = CatalogSummary(
        scanned=scanned_count,
        chat_capable=len(candidates),
        supported=len(supported),
        provider_only=sum(
            1 for name in supported if name not in BUILTIN_MODEL_REGISTRY
        ),
    )
    return supported


def clear_endpoint_catalog() -> None:
    """Forget the endpoint catalog, provider aliases, and provider metadata."""
    global _endpoint_models, _endpoint_summary
    if (
        _endpoint_models is None
        and not _endpoint_model_ids
        and _endpoint_summary is None
    ):
        return
    _endpoint_models = None
    _endpoint_model_ids.clear()
    _endpoint_summary = None
    _reset_registry()


def endpoint_catalog_summary() -> CatalogSummary | None:
    """Return counts from the last successful discovery, if any."""
    return _endpoint_summary


def endpoint_model_id(name: str) -> str:
    """Return the provider id for a registered model, or *name* unchanged."""
    return _endpoint_model_ids.get(name, name)


def is_model_supported(name: str) -> bool:
    """Return whether the active endpoint offers *name*.

    Before a catalog is known every registered model counts as supported, so
    the menu stays usable when discovery is unavailable.
    """
    if _endpoint_models is None:
        return name in MODEL_REGISTRY
    return name in _endpoint_models


def supported_models() -> list[ModelInfo]:
    """Return the models the active endpoint offers, in registry order.

    The built-in registry defines the offering; entries the endpoint did not
    report are hidden from selection UIs. Before discovery every model is
    returned so the application works without a catalog endpoint.
    """
    if _endpoint_models is None:
        return list(MODEL_REGISTRY.values())
    return [model for name, model in MODEL_REGISTRY.items() if name in _endpoint_models]


def get_fallback(name: str) -> ModelInfo | None:
    """Resolve the single fallback link for *name*.

    Raises:
        UnknownModelError: if *name* or its fallback is not registered.
    """
    model = get_model(name)
    if model.fallback is None:
        return None
    return get_model(model.fallback)


def supports_thinking_level(name: str, level: str | None = None) -> bool:
    """Return whether *name* supports thinking, optionally at *level*.

    ``None`` and ``auto`` mean "does the model expose thinking controls at
    all"; an explicit level also has to be in the model's allowed set.
    """
    levels = resolve_model(name).thinking_levels
    if not levels:
        return False
    if level is None:
        return True
    normalized = level.strip().lower()
    if normalized == AUTO_THINKING_LEVEL:
        return True
    return normalized in levels


def thinking_display(name: str, level: str) -> str:
    """Return the level to show in the UI, or ``n/a`` when it has no effect."""
    model = resolve_model(name)
    if not model.thinking_levels:
        return "n/a"
    normalized = level.strip().lower()
    if normalized == AUTO_THINKING_LEVEL:
        return normalized
    return normalized if normalized in model.thinking_levels else "n/a"


def supports_sampling_params(name: str) -> bool:
    """Return whether *name* honors temperature, top-p, and top-k."""
    return resolve_model(name).supports_sampling_params


def sampling_warning_for(name: str) -> str | None:
    """Return a provider warning for models that accept but discourage weights."""
    return resolve_model(name).sampling_warning


def list_models() -> list[ModelInfo]:
    """Return all registered models in registry order."""
    return list(MODEL_REGISTRY.values())


__all__ = [
    "BUILTIN_MODEL_REGISTRY",
    "CUSTOM_MODEL_CONTEXT_WINDOW",
    "CUSTOM_MODEL_MAX_OUTPUT_TOKENS",
    "MODEL_REGISTRY",
    "CatalogSummary",
    "ModelInfo",
    "ModelTier",
    "ToolDefinition",
    "UnknownModelError",
    "canonical_model_name",
    "clear_endpoint_catalog",
    "endpoint_catalog_summary",
    "endpoint_model_id",
    "get_fallback",
    "get_model",
    "is_model_supported",
    "list_models",
    "register_endpoint_catalog",
    "resolve_model",
    "sampling_warning_for",
    "supported_models",
    "supports_sampling_params",
    "supports_thinking_level",
    "thinking_display",
]
