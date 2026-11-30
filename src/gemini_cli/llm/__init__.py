"""LLM integration package — public surface."""

from gemini_cli.llm.client import (
    GeminiClient,
    LLMError,
    Message,
    ModelResponse,
    StreamEvent,
    ToolCallRequest,
    UsageInfo,
)
from gemini_cli.llm.generation import (
    ROLE_GENERATION_PROFILES,
    GenerationProfile,
    get_generation_profile,
    role_has_weights,
)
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
    sampling_warning_for,
    supports_sampling_params,
    supports_thinking_level,
    thinking_display,
)
from gemini_cli.llm.retry import RetryPolicy, with_retry

__all__ = [
    "MODEL_REGISTRY",
    "ROLE_GENERATION_PROFILES",
    "GeminiClient",
    "GenerationProfile",
    "LLMError",
    "Message",
    "ModelInfo",
    "ModelResponse",
    "ModelTier",
    "RetryPolicy",
    "StreamEvent",
    "ToolCallRequest",
    "ToolDefinition",
    "UnknownModelError",
    "UsageInfo",
    "get_fallback",
    "get_generation_profile",
    "get_model",
    "list_models",
    "resolve_model",
    "role_has_weights",
    "sampling_warning_for",
    "supports_sampling_params",
    "supports_thinking_level",
    "thinking_display",
    "with_retry",
]
