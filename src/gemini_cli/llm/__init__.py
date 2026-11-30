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
    supports_thinking_level,
    thinking_display,
)
from gemini_cli.llm.retry import RetryPolicy, with_retry

__all__ = [
    "MODEL_REGISTRY",
    "GeminiClient",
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
    "get_model",
    "list_models",
    "resolve_model",
    "supports_thinking_level",
    "thinking_display",
    "with_retry",
]
