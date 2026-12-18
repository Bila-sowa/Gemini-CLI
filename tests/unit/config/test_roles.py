"""Tests for the built-in assistant role catalog."""

from __future__ import annotations

import pytest

from gemini_cli.config.defaults import AVAILABLE_ROLES, DEFAULT_ROLE
from gemini_cli.config.roles import (
    ROLE_DEFINITIONS,
    RoleDefinition,
    find_role,
    role_definitions,
    role_names,
)


def test_catalog_drives_available_roles() -> None:
    assert role_names() == AVAILABLE_ROLES
    assert DEFAULT_ROLE in AVAILABLE_ROLES


def test_role_definitions_have_complete_unique_metadata() -> None:
    definitions = role_definitions()
    templates = [definition.template for definition in definitions]

    assert definitions
    assert len({definition.name for definition in definitions}) == len(definitions)
    assert len(set(templates)) == len(templates)
    for definition in definitions:
        assert definition.name == definition.name.lower()
        assert definition.display_name
        assert definition.description
        assert definition.template.endswith(".jinja2")
        assert definition.prompt_version


def test_find_role_normalizes_input_and_rejects_unknown_names() -> None:
    assert find_role("  CoDe  ") is ROLE_DEFINITIONS["code"]
    assert find_role("pilot") is None


@pytest.mark.parametrize(
    "kwargs",
    [
        {"name": ""},
        {"name": "Code"},
        {"display_name": " "},
        {"description": ""},
        {"template": ""},
        {"template": "role_code.txt"},
        {"prompt_version": ""},
    ],
)
def test_invalid_role_definitions_are_rejected(kwargs: dict[str, str]) -> None:
    values = {
        "name": "code",
        "display_name": "Gemini Code",
        "description": "Coding role.",
        "template": "role_code.jinja2",
        "prompt_version": "2",
        **kwargs,
    }

    with pytest.raises(ValueError):
        RoleDefinition(**values)


def test_definitions_are_immutable() -> None:
    with pytest.raises(TypeError):
        ROLE_DEFINITIONS["code"] = ROLE_DEFINITIONS["basic"]  # type: ignore[index]
