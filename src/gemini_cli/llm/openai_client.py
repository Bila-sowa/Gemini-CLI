"""Async OpenAI-compatible client for OpenRouter and similar providers.

The client satisfies the same ``ChatClient`` contract as :class:`GeminiClient`:
it streams domain :class:`~gemini_cli.llm.types.StreamEvent` objects, so the
agent loop, tools, session, and UI stay provider-independent. Only the wire
mapping lives here.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import AsyncIterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import httpx
from openai import AsyncOpenAI

from gemini_cli.config import Settings
from gemini_cli.config.defaults import AUTO_THINKING_LEVEL
from gemini_cli.llm.catalog import discovered_models
from gemini_cli.llm.models import (
    ModelInfo,
    ToolDefinition,
    endpoint_model_id,
    register_endpoint_catalog,
    resolve_model,
)
from gemini_cli.llm.providers import ProviderInfo
from gemini_cli.llm.retry import status_code
from gemini_cli.llm.types import (
    CallStatus,
    LLMError,
    Message,
    StreamEvent,
    ToolCallRequest,
    UsageInfo,
    to_llm_error,
)
from gemini_cli.telemetry import ModelCallEvent, emit_model_call

logger = logging.getLogger(__name__)


def _create_openai_client(
    settings: Settings,
    api_key: str,
    base_url: str,
) -> AsyncOpenAI:
    """Build the SDK client; isolated so tests can substitute a fake.

    Retries are disabled in the SDK: the application owns backoff, and a
    streamed response is never replayed.
    """
    timeout = max(0.001, settings.request_timeout_ms / 1000)
    return AsyncOpenAI(
        api_key=api_key,
        base_url=base_url or None,
        timeout=timeout,
        max_retries=0,
    )


def _is_timeout(exc: BaseException) -> bool:
    return isinstance(exc, TimeoutError) or "timeout" in type(exc).__name__.lower()


def _call_status(exc: BaseException) -> CallStatus:
    if _is_timeout(exc):
        return "timeout"
    if status_code(exc) == 429:
        return "rate_limited"
    return "error"


def _as_int(value: object) -> int:
    if isinstance(value, bool):
        return 0
    if isinstance(value, int):
        return value
    return 0


def _field(source: object, key: str) -> object:
    """Read *key* from an SDK object or a plain mapping."""
    if isinstance(source, Mapping):
        return source.get(key)
    return getattr(source, key, None)


def _json_arguments(arguments: Mapping[str, Any]) -> str:
    return json.dumps(dict(arguments), ensure_ascii=False, separators=(",", ":"))


def _messages_from(
    messages: Sequence[Message],
    system_instruction: str | None,
) -> list[dict[str, Any]]:
    """Map the domain history onto Chat Completions messages."""
    payload: list[dict[str, Any]] = []
    if system_instruction and system_instruction.strip():
        payload.append({"role": "system", "content": system_instruction})

    for message in messages:
        if message.role == "user":
            payload.append({"role": "user", "content": message.content})
            continue

        if message.role == "assistant":
            calls = [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {
                        "name": call.name,
                        "arguments": _json_arguments(call.arguments),
                    },
                }
                for call in message.tool_calls
            ]
            entry: dict[str, Any] = {
                "role": "assistant",
                "content": message.content or (None if calls else ""),
            }
            if calls:
                entry["tool_calls"] = calls
            payload.append(entry)
            continue

        if not message.tool_call_id:
            msg = "Tool messages require the tool call id."
            raise ValueError(msg)
        payload.append(
            {
                "role": "tool",
                "tool_call_id": message.tool_call_id,
                "content": message.content,
            }
        )

    return payload


def _tools_from(tools: Sequence[ToolDefinition]) -> list[dict[str, Any]]:
    declarations: list[dict[str, Any]] = []
    for tool in tools:
        function: dict[str, Any] = {
            "name": tool.name,
            "description": tool.description,
        }
        if tool.parameters_json_schema:
            function["parameters"] = tool.parameters_json_schema
        declarations.append({"type": "function", "function": function})
    return declarations


def _usage_from(usage: object | None) -> UsageInfo:
    if usage is None:
        return UsageInfo()

    input_tokens = _as_int(_field(usage, "prompt_tokens"))
    output_tokens = _as_int(_field(usage, "completion_tokens"))
    total_tokens = _as_int(_field(usage, "total_tokens"))
    if not total_tokens:
        total_tokens = input_tokens + output_tokens

    details = _field(usage, "prompt_tokens_details")
    cached_tokens = _as_int(_field(details, "cached_tokens")) if details else 0

    return UsageInfo(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cached_tokens=cached_tokens,
        total_tokens=total_tokens,
    )


def _reasoning_details_text(details: object) -> str | None:
    """Extract visible text from OpenRouter structured reasoning details."""
    if not isinstance(details, Sequence) or isinstance(details, (str, bytes)):
        return None
    parts: list[str] = []
    for detail in details:
        kind = _field(detail, "type")
        value = _field(detail, "text")
        if kind == "reasoning.summary" and not value:
            value = _field(detail, "summary")
        if isinstance(value, str) and value:
            parts.append(value)
    return "".join(parts) or None


def _delta_reasoning(delta: object) -> str | None:
    """Read provider-specific reasoning text from a streamed delta.

    OpenRouter reports either a raw ``reasoning`` string or structured
    ``reasoning_details``; some compatible gateways use ``reasoning_content``.
    Unknown fields may live in ``model_extra`` when the SDK model does not
    declare them. Raw text takes precedence to avoid duplicating equivalent
    fields in the same chunk.
    """
    sources: list[object] = [delta]
    extra = getattr(delta, "model_extra", None)
    if isinstance(extra, Mapping):
        sources.append(extra)

    for source in sources:
        for attribute in ("reasoning", "reasoning_content"):
            value = _field(source, attribute)
            if isinstance(value, str) and value:
                return value
    for source in sources:
        reasoning = _reasoning_details_text(_field(source, "reasoning_details"))
        if reasoning:
            return reasoning
    return None


class _InvalidToolArgumentsError(ValueError):
    """Raised when a streamed tool call does not contain a JSON object."""

    def __init__(self, name: str, index: int) -> None:
        label = name or f"#{index}"
        super().__init__(f"Model returned invalid JSON arguments for tool '{label}'.")


@dataclass
class _PendingToolCall:
    """Builder for a tool call whose arguments arrive in several fragments."""

    index: int
    call_id: str = ""
    name: str = ""
    fragments: list[str] = field(default_factory=list)


class OpenAIToolCallAccumulator:
    """Rebuild complete tool calls from OpenAI streamed deltas.

    Calls are keyed by their ``index`` because the provider sends name and
    argument fragments separately. Nothing is emitted until the whole stream
    has arrived, so a malformed argument object never reaches dispatch.
    """

    def __init__(self) -> None:
        self._pending: dict[int, _PendingToolCall] = {}

    def feed(self, tool_call: object) -> None:
        index = _as_int(getattr(tool_call, "index", None))
        pending = self._pending.setdefault(index, _PendingToolCall(index))

        call_id = getattr(tool_call, "id", None)
        if isinstance(call_id, str) and call_id:
            pending.call_id = call_id

        function = getattr(tool_call, "function", None)
        if function is None:
            return
        name = getattr(function, "name", None)
        if isinstance(name, str) and name:
            pending.name = name
        arguments = getattr(function, "arguments", None)
        if isinstance(arguments, str) and arguments:
            pending.fragments.append(arguments)

    def complete(self) -> list[ToolCallRequest]:
        """Return every assembled call, in provider order.

        Raises:
            _InvalidToolArgumentsError: if a call's arguments are not a JSON object.
        """
        calls: list[ToolCallRequest] = []
        for index in sorted(self._pending):
            pending = self._pending[index]
            raw = "".join(pending.fragments) or "{}"
            try:
                arguments = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise _InvalidToolArgumentsError(pending.name, index) from exc
            if not isinstance(arguments, dict):
                raise _InvalidToolArgumentsError(pending.name, index)
            calls.append(
                ToolCallRequest(
                    id=pending.call_id or f"call_{index}",
                    name=pending.name,
                    arguments=arguments,
                )
            )
        self._pending.clear()
        return calls


class OpenAIClient:
    """Async wrapper around the OpenAI Chat Completions streaming API."""

    def __init__(
        self,
        settings: Settings,
        *,
        api_key: str,
        provider: ProviderInfo,
    ) -> None:
        key = api_key.strip()
        if not key:
            msg = "An API key is required."
            raise ValueError(msg)

        self._settings = settings
        self._api_key = key
        self._provider = provider
        self._base_url = (settings.base_url or provider.base_url).rstrip("/")
        self._client: AsyncOpenAI | None = None
        self._close_task: asyncio.Task[None] | None = None

    def __repr__(self) -> str:
        return f"OpenAIClient(model={self.model!r}, provider={self._provider.id!r})"

    @property
    def model(self) -> str:
        """The configured model name."""
        return self._settings.model

    def close(self) -> None:
        """Best-effort synchronous close for callers without a running loop."""
        client = self._client
        if client is None:
            return
        self._client = None
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            asyncio.run(client.close())
            return
        # A loop is running: defer the asynchronous close to it.
        self._close_task = loop.create_task(client.close())

    async def aclose(self) -> None:
        """Release the SDK client and its HTTP resources from async callers."""
        client = self._client
        if client is None:
            return
        self._client = None
        await client.close()

    def _sdk_client(self) -> AsyncOpenAI:
        if self._client is None:
            self._client = _create_openai_client(
                self._settings,
                self._api_key,
                self._base_url,
            )
        return self._client

    def _request_model(self) -> str:
        """Return the provider model id for the configured registry name."""
        canonical = resolve_model(self._settings.model).name
        mapped = endpoint_model_id(canonical)
        if mapped != canonical:
            return mapped

        namespace = self._provider.model_namespace.strip("/")
        if namespace and "/" not in canonical:
            return f"{namespace}/{canonical}"
        return canonical

    def _thinking_effort(self, model: ModelInfo) -> str | None:
        """Map the configured thinking level onto ``reasoning_effort``."""
        level = self._settings.thinking_level.strip().lower()
        if level == AUTO_THINKING_LEVEL or level not in model.thinking_levels:
            return None
        return level

    def _request_params(
        self,
        model: ModelInfo,
        messages: list[dict[str, Any]],
        tools: Sequence[ToolDefinition] | None,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {
            "model": self._request_model(),
            "messages": messages,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if tools:
            params["tools"] = _tools_from(tools)
        if self._settings.max_output_tokens:
            params["max_tokens"] = self._settings.max_output_tokens

        effort = self._thinking_effort(model)
        if effort is not None:
            params["extra_body"] = {"reasoning_effort": effort}
        return params

    def _emit_call(
        self,
        model_name: str,
        duration_seconds: float,
        usage: UsageInfo,
        status: CallStatus,
    ) -> None:
        emit_model_call(
            ModelCallEvent(
                model=model_name,
                duration_ms=round(duration_seconds * 1000, 3),
                input_tokens=usage.input_tokens,
                output_tokens=usage.output_tokens,
                cached_tokens=usage.cached_tokens,
                status=status,
                retry_count=0,
            )
        )

    async def generate_stream(
        self,
        messages: Sequence[Message],
        tools: Sequence[ToolDefinition] | None = None,
        system_instruction: str | None = None,
    ) -> AsyncIterator[StreamEvent]:
        """Stream a model response as domain events.

        Reasoning deltas are surfaced as thought text, tool calls are buffered
        until their arguments are complete, and a stream is never replayed.

        Raises:
            ValueError: if a tool message has no call id.
            UnknownModelError: if the configured model name is malformed.
        """
        model = resolve_model(self._settings.model)
        model_name = model.name
        params = self._request_params(
            model,
            _messages_from(messages, system_instruction),
            tools,
        )
        accumulator = OpenAIToolCallAccumulator()
        usage = UsageInfo()
        finish_reason = ""
        status: CallStatus = "success"
        started = time.perf_counter()

        try:
            stream = await self._sdk_client().chat.completions.create(**params)
            async for chunk in stream:
                chunk_usage = getattr(chunk, "usage", None)
                if chunk_usage is not None:
                    usage = _usage_from(chunk_usage)
                for choice in getattr(chunk, "choices", None) or []:
                    reason = getattr(choice, "finish_reason", None)
                    if isinstance(reason, str) and reason:
                        finish_reason = reason
                for event in self._events_from_chunk(chunk, accumulator):
                    yield event

            try:
                calls = accumulator.complete()
            except _InvalidToolArgumentsError as exc:
                status = "error"
                yield StreamEvent(
                    "error",
                    data=LLMError(str(exc)),
                    metadata={"status": status},
                )
                calls = []
            for call in calls:
                yield StreamEvent("tool_call_delta", data=call)
        except asyncio.CancelledError:
            status = "cancelled"
            raise
        except Exception as exc:
            status = _call_status(exc)
            yield StreamEvent(
                "error",
                data=to_llm_error(exc, provider=self._provider.display_name),
                metadata={"status": status},
            )
        finally:
            self._emit_call(
                model_name,
                time.perf_counter() - started,
                usage,
                status,
            )

        yield StreamEvent("usage", data=usage)
        metadata = {"finish_reason": finish_reason} if finish_reason else {}
        yield StreamEvent("done", data=model_name, metadata=metadata)

    @staticmethod
    def _events_from_chunk(
        chunk: object,
        accumulator: OpenAIToolCallAccumulator,
    ) -> list[StreamEvent]:
        events: list[StreamEvent] = []
        for choice in getattr(chunk, "choices", None) or []:
            delta = getattr(choice, "delta", None)
            if delta is None:
                continue

            reasoning = _delta_reasoning(delta)
            if reasoning:
                events.append(
                    StreamEvent(
                        "text_delta",
                        data=reasoning,
                        metadata={"thought": True},
                    )
                )

            content = getattr(delta, "content", None)
            if isinstance(content, str) and content:
                events.append(StreamEvent("text_delta", data=content))

            for tool_call in getattr(delta, "tool_calls", None) or []:
                accumulator.feed(tool_call)
        return events

    async def list_available_models(self) -> list[str]:
        """Discover the Gemini/Gemma models the configured endpoint offers.

        The catalogue is fetched through ``GET /models`` so OpenRouter metadata
        (``supported_parameters``, ``architecture``) is available, then reduced
        to tool-capable chat entries. Built-in models are enriched and
        additional Gemini/Gemma models are registered with provider metadata.

        Raises:
            LLMError: if the endpoint cannot be queried or returns no catalog.
        """
        endpoint = f"{self._base_url}/models"
        timeout = max(0.001, self._settings.request_timeout_ms / 1000)
        try:
            async with httpx.AsyncClient(timeout=timeout) as http:
                response = await http.get(
                    endpoint,
                    headers={"Authorization": f"Bearer {self._api_key}"},
                )
                response.raise_for_status()
                payload = response.json()
        except httpx.HTTPStatusError as exc:
            raise LLMError(
                f"{self._provider.display_name} rejected the model listing "
                f"(status {exc.response.status_code})",
                status=exc.response.status_code,
            ) from exc
        except (httpx.HTTPError, ValueError) as exc:
            raise LLMError(
                f"{self._provider.display_name} model discovery failed: "
                f"{type(exc).__name__}"
            ) from exc

        if not isinstance(payload, Mapping):
            raise LLMError(
                f"{self._provider.display_name} returned an unexpected model listing."
            )
        entries = payload.get("data")
        if not isinstance(entries, list):
            raise LLMError(
                f"{self._provider.display_name} returned an unexpected model listing."
            )

        names = discovered_models(entries)
        return register_endpoint_catalog(names, scanned=len(entries))


__all__ = [
    "OpenAIClient",
    "OpenAIToolCallAccumulator",
]
