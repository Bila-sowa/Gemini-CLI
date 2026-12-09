"""Provider-neutral LLM domain types.

Both the Gemini and OpenAI-compatible clients accept and emit these types, so
higher layers never import a provider SDK. Keeping them in their own module lets
an alternative client reuse the contracts without importing ``google.genai``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from gemini_cli.llm.retry import status_code

MessageRole = Literal["user", "assistant", "tool"]
StreamEventType = Literal["text_delta", "tool_call_delta", "usage", "done", "error"]
CallStatus = Literal["success", "error", "timeout", "rate_limited", "cancelled"]

MAX_ERROR_DETAIL_CHARS = 300


@dataclass(frozen=True)
class ToolCallRequest:
    """A complete function call requested by the model.

    ``thought_signature`` is opaque Gemini reasoning state attached to the
    function-call part. Gemini 3 models reject a replayed tool turn without it,
    so it travels with the call and is sent back unchanged on the next request.
    It is excluded from ``repr`` to keep provider state out of logs.
    """

    id: str
    name: str
    arguments: dict[str, Any]
    thought_signature: bytes | None = field(default=None, repr=False)


@dataclass(frozen=True)
class Message:
    """Application-level conversation message.

    ``name`` is required for ``role="tool"`` messages because Gemini needs the
    function name to attach a response. ``tool_calls`` carries the calls of an
    assistant turn so the history can be replayed to the model.
    """

    role: MessageRole
    content: str
    tool_call_id: str | None = None
    name: str | None = None
    tool_calls: tuple[ToolCallRequest, ...] = ()


@dataclass(frozen=True)
class UsageInfo:
    """Token accounting reported by the model."""

    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0
    total_tokens: int = 0


@dataclass(frozen=True)
class ModelResponse:
    """A single non-streaming model response."""

    content: str | None
    tool_calls: list[ToolCallRequest]
    usage: UsageInfo
    model: str
    finish_reason: str


@dataclass(frozen=True)
class StreamEvent:
    """One event of a streaming response."""

    event_type: StreamEventType
    data: Any = None
    metadata: dict[str, Any] = field(default_factory=dict)


class LLMError(RuntimeError):
    """Raised when a provider request fails irrecoverably."""

    def __init__(self, message: str, *, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


def to_llm_error(exc: BaseException, *, provider: str) -> LLMError:
    """Wrap a provider exception in a user-safe :class:`LLMError`.

    The status code is preserved when the exception exposes one. Details are
    truncated and never include credentials, which live outside the exception.
    """
    if isinstance(exc, LLMError):
        return exc

    code = status_code(exc)
    detail = str(exc).strip()
    if len(detail) > MAX_ERROR_DETAIL_CHARS:
        detail = f"{detail[: MAX_ERROR_DETAIL_CHARS - 3]}..."
    prefix = (
        f"{provider} request failed (status {code})"
        if code
        else (f"{provider} request failed")
    )
    message = f"{prefix}: {detail}" if detail else prefix
    return LLMError(message, status=code)


__all__ = [
    "MAX_ERROR_DETAIL_CHARS",
    "CallStatus",
    "LLMError",
    "Message",
    "MessageRole",
    "ModelResponse",
    "StreamEvent",
    "StreamEventType",
    "ToolCallRequest",
    "UsageInfo",
    "to_llm_error",
]
