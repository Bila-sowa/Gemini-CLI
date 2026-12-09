"""Filter provider model catalogs down to tool-capable chat models.

Model listings from Google and OpenRouter include image, audio, embedding,
decision, and other non-chat entries. The agent needs models that return text
and accept function tools, so discovery applies the same checks to every
provider catalogue before a name reaches the registry.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

# Substrings that mark a model as non-chat or unable to use function tools.
# They cover Google image/audio/live families and OpenRouter decision models.
_NON_CHAT_MARKERS = (
    "embedding",
    "tts",
    "image",
    "imagen",
    "veo",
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


def entry_field(entry: object, key: str) -> object:
    """Read *key* from an SDK model object or a plain mapping."""
    if isinstance(entry, Mapping):
        return entry.get(key)
    return getattr(entry, key, None)


def entry_name(entry: object) -> str | None:
    """Return the provider model id with the Gemini ``models/`` prefix removed.

    Google reports entries under ``name`` while OpenAI-compatible catalogues
    such as OpenRouter use ``id``. The first non-empty string wins.
    """
    raw = entry_field(entry, "name")
    if not isinstance(raw, str) or not raw.strip():
        raw = entry_field(entry, "id")
    if not isinstance(raw, str):
        return None
    name = raw.strip().removeprefix("models/")
    return name or None


def _items(value: object) -> tuple[Any, ...] | None:
    """Return list-like catalogue values, or ``None`` when the field is absent."""
    if isinstance(value, (list, tuple, set, frozenset)):
        return tuple(value)
    return None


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


def tool_capable_model_names(entries: Iterable[object]) -> list[str]:
    """Return the ids of entries that can chat and call tools."""
    names: list[str] = []
    for entry in entries:
        name = entry_name(entry)
        if name is None or not is_chat_model_name(name):
            continue
        if not supports_generate_content(entry):
            continue
        if not supports_tools(entry):
            continue
        if not outputs_text(entry):
            continue
        names.append(name)
    return names


__all__ = [
    "entry_field",
    "entry_name",
    "is_chat_model_name",
    "outputs_text",
    "supports_generate_content",
    "supports_tools",
    "tool_capable_model_names",
]
