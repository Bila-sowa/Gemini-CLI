"""Role-specific sampling profiles for legacy Gemini models.

Modern Gemini 3.6+ and Gemini 4 models ignore custom sampling parameters and
control reasoning depth through ``thinking_level`` instead. The profiles here
are therefore applied only when the resolved model still honors temperature,
top-p, and top-k.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType


@dataclass(frozen=True, slots=True)
class GenerationProfile:
    """Sampling overrides selected by an assistant role."""

    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None

    def __post_init__(self) -> None:
        if self.temperature is not None and not 0.0 <= self.temperature <= 2.0:
            msg = "temperature must be between 0.0 and 2.0."
            raise ValueError(msg)
        if self.top_p is not None and not 0.0 <= self.top_p <= 1.0:
            msg = "top_p must be between 0.0 and 1.0."
            raise ValueError(msg)
        if self.top_k is not None and self.top_k < 1:
            msg = "top_k must be at least 1."
            raise ValueError(msg)

    @property
    def has_weights(self) -> bool:
        """Return whether this profile changes any sampling parameter."""
        return any(
            value is not None for value in (self.temperature, self.top_p, self.top_k)
        )


# ``basic`` deliberately has no overrides so switching to it preserves the
# provider default behavior.
ROLE_GENERATION_PROFILES: Mapping[str, GenerationProfile] = MappingProxyType(
    {
        "basic": GenerationProfile(),
        "code": GenerationProfile(temperature=0.35, top_p=0.90, top_k=20),
        "creator": GenerationProfile(temperature=1.10, top_p=0.95, top_k=40),
        "analyser": GenerationProfile(temperature=0.60, top_p=0.90, top_k=20),
        "poet": GenerationProfile(temperature=1.20, top_p=0.98, top_k=40),
    }
)


def get_generation_profile(role: str) -> GenerationProfile:
    """Return the sampling profile for *role*.

    Raises:
        ValueError: if the role has no profile.
    """
    normalized = role.strip().lower()
    try:
        return ROLE_GENERATION_PROFILES[normalized]
    except KeyError:
        available = ", ".join(sorted(ROLE_GENERATION_PROFILES))
        msg = f"Unknown role '{role}'. Available: {available}"
        raise ValueError(msg) from None


def role_has_weights(role: str) -> bool:
    """Return whether *role* defines any sampling overrides."""
    return get_generation_profile(role).has_weights


__all__ = [
    "ROLE_GENERATION_PROFILES",
    "GenerationProfile",
    "get_generation_profile",
    "role_has_weights",
]
