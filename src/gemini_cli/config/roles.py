"""Built-in assistant role catalog.

A role is prompt-only: it selects a versioned system-prompt fragment and the
label/description shown in the CLI. Model generation controls such as
``thinking_level`` are configured globally rather than per role.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType


@dataclass(frozen=True, slots=True)
class RoleDefinition:
    """Everything the application needs to know about one built-in role."""

    name: str
    display_name: str
    description: str
    template: str
    prompt_version: str

    def __post_init__(self) -> None:
        if not self.name or self.name != self.name.strip().lower():
            msg = "Role names must be non-empty lowercase strings."
            raise ValueError(msg)
        for field_name in ("display_name", "description", "template", "prompt_version"):
            if not str(getattr(self, field_name)).strip():
                msg = f"Role '{self.name}' requires a non-empty {field_name}."
                raise ValueError(msg)
        if not self.template.endswith(".jinja2"):
            msg = f"Role template '{self.template}' must end with '.jinja2'."
            raise ValueError(msg)


# Prompt versions track the model-visible role contract; bump the version of a
# role whenever its rendered instructions change.
ROLE_DEFINITIONS: Mapping[str, RoleDefinition] = MappingProxyType(
    {
        "basic": RoleDefinition(
            name="basic",
            display_name="Gemini Basic",
            description="Fast, reliable help for everyday tasks.",
            template="role_basic.jinja2",
            prompt_version="2",
        ),
        "code": RoleDefinition(
            name="code",
            display_name="Gemini Code",
            description="Built for coding and technical problem-solving.",
            template="role_code.jinja2",
            prompt_version="2",
        ),
        "creator": RoleDefinition(
            name="creator",
            display_name="Gemini Creator",
            description="Built for ideas, concepts, and creative direction.",
            template="role_creator.jinja2",
            prompt_version="2",
        ),
        "analyser": RoleDefinition(
            name="analyser",
            display_name="Gemini Analyser",
            description="Built for analysis and clear insights.",
            template="role_analyser.jinja2",
            prompt_version="2",
        ),
        "poet": RoleDefinition(
            name="poet",
            display_name="Gemini Poet",
            description="For poetry, prose, and expressive writing.",
            template="role_poet.jinja2",
            prompt_version="2",
        ),
    }
)


def role_names() -> tuple[str, ...]:
    """Return canonical role names in catalog order."""
    return tuple(ROLE_DEFINITIONS)


def role_definitions() -> tuple[RoleDefinition, ...]:
    """Return every built-in role definition in catalog order."""
    return tuple(ROLE_DEFINITIONS.values())


def find_role(name: str) -> RoleDefinition | None:
    """Return the role for *name* (case-insensitive), or ``None`` if unknown."""
    return ROLE_DEFINITIONS.get(name.strip().lower())


__all__ = [
    "ROLE_DEFINITIONS",
    "RoleDefinition",
    "find_role",
    "role_definitions",
    "role_names",
]
