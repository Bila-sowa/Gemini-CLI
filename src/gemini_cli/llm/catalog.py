"""Extract tool-capable Gemini/Gemma models and their metadata from catalogs.

Model listings from Google and OpenRouter include image, audio, embedding,
decision, and non-Google entries. The agent needs Gemini-family models that
return text and accept function tools, so discovery applies the same checks to
every provider catalogue and keeps useful metadata for the model menu.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

# Substrings that mark a model as non-chat or unable to use function tools.
# They cover Google image/audio/live families and OpenRouter decision models.
_NON_CHAT_MARKERS = (
    "embedding",
    "tts",
    "image",
    "imagen",
    "veo",
    "omni",
    "audio",
    "live",
    "banana",
    "decision",
    "decide",
    "moderation",
    "rerank",
    "speech",
    "transcribe",
    "realtime",
    "computer-use",
    "deep-research",
    "robotics",
)

_MAX_DESCRIPTION_CHARS = 200

# Parameters that indicate a model accepts sampling controls.
_SAMPLING_PARAMS = frozenset({"temperature", "top_p", "top_k"})

# Parameters that indicate reasoning support.
_REASONING_PARAMS = frozenset({"reasoning", "include_reasoning"})


@dataclass(frozen=True)
class DiscoveredModel:
    """One tool-capable Gemini/Gemma model reported by an endpoint.

    ``provider_id`` is the id the provider uses in requests. Optional
    metadata enriches the CLI's built-in registry when the endpoint actually
    provides it.
    """

    provider_id: str
    display_name: str | None = None
    description: str | None = None
    context_window: int | None = None
    max_output_tokens: int | None = None
    reasoning: bool | None = None
    sampling_params: frozenset[str] | None = None


def entry_field(entry: object, key: str) -> object:
    """Read *key* from an SDK model object or a plain mapping."""
    if isinstance(entry, Mapping):
        return entry.get(key)
    return getattr(entry, key, None)


def entry_name(entry: object) -> str | None:
    """Return the provider model id with the Gemini ``models/`` prefix removed.

    OpenAI-compatible catalogues such as OpenRouter expose the request id in
    ``id`` and a human label in ``name``; Google uses ``name`` for the id. The
    id wins whenever it is present so display labels never become model keys.
    """
    raw = entry_field(entry, "id")
    if not isinstance(raw, str) or not raw.strip():
        raw = entry_field(entry, "name")
    if not isinstance(raw, str):
        return None
    name = raw.strip().removeprefix("models/")
    return name or None


def entry_display_name(entry: object, fallback: str) -> str:
    """Return a human-facing name, preferring the provider's display field."""
    for key in ("display_name", "name"):
        raw = entry_field(entry, key)
        if isinstance(raw, str) and raw.strip():
            return raw.strip()
    return fallback


def _items(value: object) -> tuple[Any, ...] | None:
    """Return list-like catalogue values, or ``None`` when the field is absent."""
    if isinstance(value, (list, tuple, set, frozenset)):
        return tuple(value)
    return None


def _positive_int(value: object) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int) and value > 0:
        return value
    return None


def _description(entry: object) -> str | None:
    raw = entry_field(entry, "description")
    if not isinstance(raw, str):
        return None
    text = raw.strip()
    if not text:
        return None
    return text[:_MAX_DESCRIPTION_CHARS]


def _context_window(entry: object) -> int | None:
    value = _positive_int(entry_field(entry, "context_length"))
    if value is not None:
        return value
    return _positive_int(entry_field(entry, "input_token_limit"))


def _max_output_tokens(entry: object) -> int | None:
    value = _positive_int(entry_field(entry, "output_token_limit"))
    if value is not None:
        return value
    top_provider = entry_field(entry, "top_provider")
    if isinstance(top_provider, Mapping):
        return _positive_int(top_provider.get("max_completion_tokens"))
    return None


def _parameters(entry: object) -> frozenset[str] | None:
    raw = _items(entry_field(entry, "supported_parameters"))
    if raw is None:
        return None
    return frozenset(item for item in raw if isinstance(item, str))


def supports_generate_content(entry: object) -> bool:
    """Return whether the entry exposes the generateContent action.

    Google reports supported actions; a missing list is treated as unknown
    rather than unsupported.
    """
    actions = _items(entry_field(entry, "supported_actions"))
    if actions is None or not actions:
        return True
    return "generateContent" in actions


def supports_tools(entry: object) -> bool:
    """Return whether the entry advertises OpenAI-style function tools."""
    parameters = _items(entry_field(entry, "supported_parameters"))
    if parameters is None:
        return True
    return "tools" in parameters


def outputs_text(entry: object) -> bool:
    """Return whether the entry produces text rather than images or decisions."""
    architecture = entry_field(entry, "architecture")
    if not isinstance(architecture, Mapping):
        return True
    outputs = _items(architecture.get("output_modalities"))
    if outputs is None or not outputs:
        return True
    return "text" in outputs


def is_chat_model_name(name: str) -> bool:
    """Return whether *name* looks like a chat model rather than a special one."""
    lowered = name.lower()
    return not any(marker in lowered for marker in _NON_CHAT_MARKERS)


def is_gemini_model_name(name: str) -> bool:
    """Return whether *name* belongs to the Gemini or Gemma family."""
    lowered = name.lower()
    return "gemini" in lowered or "gemma" in lowered


def _reasoning(entry: object, parameters: frozenset[str] | None) -> bool | None:
    if parameters is not None:
        return bool(_REASONING_PARAMS & parameters)
    thinking = entry_field(entry, "thinking")
    if isinstance(thinking, bool):
        return thinking
    return None


def entry_metadata(entry: object) -> DiscoveredModel | None:
    """Return the discovery record for one catalogue entry, if it is usable."""
    name = entry_name(entry)
    if name is None:
        return None
    if not is_gemini_model_name(name) or not is_chat_model_name(name):
        return None
    if not supports_generate_content(entry):
        return None
    if not supports_tools(entry):
        return None
    if not outputs_text(entry):
        return None

    parameters = _parameters(entry)
    return DiscoveredModel(
        provider_id=name,
        display_name=entry_display_name(entry, name),
        description=_description(entry),
        context_window=_context_window(entry),
        max_output_tokens=_max_output_tokens(entry),
        reasoning=_reasoning(entry, parameters),
        sampling_params=parameters,
    )


def discovered_models(entries: Iterable[object]) -> list[DiscoveredModel]:
    """Return usable Gemini/Gemma models reported by a provider catalogue."""
    models: list[DiscoveredModel] = []
    for entry in entries:
        metadata = entry_metadata(entry)
        if metadata is not None:
            models.append(metadata)
    return models


def tool_capable_model_names(entries: Iterable[object]) -> list[str]:
    """Return the ids of entries that can chat and call tools."""
    return [model.provider_id for model in discovered_models(entries)]


__all__ = [
    "DiscoveredModel",
    "discovered_models",
    "entry_display_name",
    "entry_field",
    "entry_metadata",
    "entry_name",
    "is_chat_model_name",
    "is_gemini_model_name",
    "outputs_text",
    "supports_generate_content",
    "supports_tools",
    "tool_capable_model_names",
]
