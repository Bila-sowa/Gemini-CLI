"""Deterministic OpenAI-SDK-shaped fixtures for the OpenAI client tests.

The builders mimic the attributes the client reads from streamed chunks and
catalog responses; no network call is ever made.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Iterable
from types import SimpleNamespace
from typing import Any, ClassVar

import httpx


def make_tool_call(
    index: int,
    *,
    call_id: str | None = None,
    name: str | None = None,
    arguments: str | None = None,
) -> SimpleNamespace:
    """Build one streamed ``delta.tool_calls`` entry."""
    return SimpleNamespace(
        index=index,
        id=call_id,
        function=SimpleNamespace(name=name, arguments=arguments),
    )


def make_chunk(
    *,
    content: str | None = None,
    reasoning: str | None = None,
    tool_calls: Iterable[SimpleNamespace] = (),
    usage: object | None = None,
    finish_reason: str | None = None,
) -> SimpleNamespace:
    """Build one streamed chunk with a single choice."""
    delta = SimpleNamespace(
        content=content,
        reasoning=reasoning,
        tool_calls=list(tool_calls),
    )
    choice = SimpleNamespace(delta=delta, finish_reason=finish_reason)
    return SimpleNamespace(choices=[choice], usage=usage)


def make_usage(
    *,
    prompt: int = 10,
    completion: int = 5,
    total: int | None = None,
    cached: int = 0,
) -> SimpleNamespace:
    """Build a usage payload, including cached prompt tokens."""
    return SimpleNamespace(
        prompt_tokens=prompt,
        completion_tokens=completion,
        total_tokens=total if total is not None else prompt + completion,
        prompt_tokens_details=SimpleNamespace(cached_tokens=cached),
    )


class _AsyncStream:
    """Async iterator over chunks that may fail partway through."""

    def __init__(
        self,
        chunks: list[SimpleNamespace],
        error: Exception | None = None,
    ) -> None:
        self._chunks = chunks
        self._error = error

    def __aiter__(self) -> AsyncIterator[SimpleNamespace]:
        return self._iterate()

    async def _iterate(self) -> AsyncIterator[SimpleNamespace]:
        for chunk in self._chunks:
            yield chunk
        if self._error is not None:
            raise self._error


class FakeCompletions:
    """Stand-in for ``client.chat.completions``."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.chunks: list[SimpleNamespace] = []
        self.error: Exception | None = None
        self.stream_error: Exception | None = None

    async def create(self, **kwargs: Any) -> _AsyncStream:
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        return _AsyncStream(self.chunks, self.stream_error)


class FakeOpenAIClient:
    """Minimal replacement for ``openai.AsyncOpenAI``."""

    def __init__(self) -> None:
        self.completions = FakeCompletions()
        self.chat = SimpleNamespace(completions=self.completions)
        self.closed = False

    async def close(self) -> None:
        self.closed = True


class FakeHttpResponse:
    """Stand-in for an ``httpx.Response``."""

    def __init__(
        self,
        payload: object = None,
        *,
        status_code: int = 200,
        json_error: Exception | None = None,
    ) -> None:
        self._payload = payload
        self.status_code = status_code
        self._json_error = json_error
        self.request = httpx.Request("GET", "https://example.test/models")

    def json(self) -> object:
        if self._json_error is not None:
            raise self._json_error
        return self._payload

    def raise_for_status(self) -> None:
        if self.status_code < 400:
            return
        response = httpx.Response(
            self.status_code,
            request=self.request,
        )
        raise httpx.HTTPStatusError(
            f"HTTP {self.status_code}",
            request=self.request,
            response=response,
        )


class FakeHttpClient:
    """Async context manager that returns a prepared response."""

    response: ClassVar[FakeHttpResponse | None] = None
    error: ClassVar[Exception | None] = None
    calls: ClassVar[list[dict[str, Any]]] = []

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self.init_kwargs = kwargs
        self.calls = type(self).calls

    async def __aenter__(self) -> FakeHttpClient:
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        return None

    async def get(
        self,
        url: str,
        *,
        headers: dict[str, str] | None = None,
    ) -> FakeHttpResponse:
        self.calls.append({"url": url, "headers": headers or {}})
        if type(self).error is not None:
            raise type(self).error
        assert type(self).response is not None
        return type(self).response


def catalog_payload(*entries: dict[str, Any]) -> dict[str, Any]:
    """Build an OpenAI-style ``/models`` payload."""
    return {"data": list(entries)}


def tool_entry(
    model_id: str,
    *,
    tools: bool = True,
    output: str = "text",
) -> dict[str, Any]:
    """Build one OpenRouter catalogue entry."""
    return {
        "id": model_id,
        "supported_parameters": ["tools", "temperature"] if tools else ["temperature"],
        "architecture": {"output_modalities": [output]},
    }


def json_arguments(value: dict[str, Any]) -> str:
    """Serialize tool arguments the way a provider would stream them."""
    return json.dumps(value, separators=(",", ":"))
