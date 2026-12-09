"""Tests for role-specific generation profiles."""

from __future__ import annotations

import pytest

from gemini_cli.config.defaults import AVAILABLE_ROLES
from gemini_cli.llm.generation import (
    ROLE_GENERATION_PROFILES,
    GenerationProfile,
    get_generation_profile,
    role_has_weights,
)


def test_profiles_cover_every_role() -> None:
    assert set(ROLE_GENERATION_PROFILES) == set(AVAILABLE_ROLES)


def test_basic_does_not_override_sampling() -> None:
    profile = get_generation_profile("basic")

    assert profile.temperature is None
    assert profile.top_p is None
    assert profile.top_k is None
    assert profile.has_weights is False
    assert role_has_weights("basic") is False


@pytest.mark.parametrize(
    ("role", "temperature", "top_p", "top_k"),
    [
        ("code", 0.35, 0.90, 20),
        ("creator", 1.10, 0.95, 40),
        ("analyser", 0.60, 0.90, 20),
        ("poet", 1.20, 0.98, 40),
    ],
)
def test_role_profiles_have_expected_weights(
    role: str,
    temperature: float,
    top_p: float,
    top_k: int,
) -> None:
    profile = get_generation_profile(role)

    assert profile.temperature == temperature
    assert profile.top_p == top_p
    assert profile.top_k == top_k
    assert profile.has_weights is True
    assert role_has_weights(role) is True


def test_role_lookup_is_case_insensitive() -> None:
    assert get_generation_profile("  CODE  ") == get_generation_profile("code")


def test_unknown_role_is_rejected() -> None:
    with pytest.raises(ValueError, match="Unknown role 'wizard'"):
        get_generation_profile("wizard")


@pytest.mark.parametrize(
    "kwargs",
    [
        {"temperature": -0.1},
        {"temperature": 2.1},
        {"top_p": -0.1},
        {"top_p": 1.1},
        {"top_k": 0},
    ],
)
def test_invalid_profiles_are_rejected(kwargs: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        GenerationProfile(**kwargs)


def test_profiles_are_immutable() -> None:
    with pytest.raises(TypeError):
        ROLE_GENERATION_PROFILES["basic"] = GenerationProfile(temperature=1.0)  # type: ignore[index]
