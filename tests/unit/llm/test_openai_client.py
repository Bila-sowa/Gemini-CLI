"""Tests for the OpenAI-compatible streaming client."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from gemini_cli.config import Settings
from gemini_cli.llm import models
from gemini_cli.llm import openai_client as openai_module
from gemini_cli.llm.models import ToolDefinition
from gemini_cli.llm.openai_client import (
    OpenAIClient,
    OpenAIToolCallAccumulator,
)
from gemini_cli.llm.providers import get_provider
from gemini_cli.llm.types import LLMError, Message, ToolCallRequest
from tests.fixtures.fake_openai import (
    FakeHttpClient,
    FakeHttpResponse,
    FakeOpenAIClient,
    catalog_payload,
    json_arguments,
    make_chunk,
    make_tool_call,
    make_usage,
    tool_entry,
)

TEST_KEY = "sk-or-v1-test"


class FakeApiError(Exception):
    """HTTP-shaped error raised by the fake SDK."""

    def __init__(self, code: int) -> None:
        super().__init__(f"HTTP {code}")
        self.status_code = code


class FakeTimeoutError(Exception):
    """Error whose name marks it as a timeout."""


@pytest.fixture
def settings(tmp_path, monkeypatch: pytest.MonkeyPatch) -> Settings:
    for name in (
        "GEMINI_MODEL",
        "GEMINI_BASE_URL",
        "GEMINI_RETRY_ATTEMPTS",
        "GEMINI_TELEMETRY_ENABLED",
        "GEMINI_THINKING_LEVEL",
        "GEMINI_ROLE",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)
    return Settings(_env_file=None)


@pytest.fixture
def fake_sdk(monkeypatch: pytest.MonkeyPatch) -> FakeOpenAIClient:
    fake = FakeOpenAIClient()
    monkeypatch.setattr(
        openai_module,
        "_create_openai_client",
        lambda settings, api_key, base_url: fake,
    )
    return fake


@pytest.fixture
def client(settings: Settings, fake_sdk: FakeOpenAIClient) -> OpenAIClient:
    return OpenAIClient(
        settings,
        api_key=TEST_KEY,
        provider=get_provider("openrouter"),
    )


@pytest.fixture(autouse=True)
def fake_http(monkeypatch: pytest.MonkeyPatch) -> type[FakeHttpClient]:
    FakeHttpClient.response = None
    FakeHttpClient.error = None
    FakeHttpClient.calls = []
    monkeypatch.setattr(openai_module.httpx, "AsyncClient", FakeHttpClient)
    return FakeHttpClient


async def _collect(
    client: OpenAIClient,
    messages: list[Message] | None = None,
    tools: list[ToolDefinition] | None = None,
    system: str | None = None,
) -> list:
    return [
        event
        async for event in client.generate_stream(
            messages or [],
            tools,
            system,
        )
    ]


def test_constructor_requires_a_key(settings: Settings) -> None:
    with pytest.raises(ValueError, match="API key"):
        OpenAIClient(settings, api_key="  ", provider=get_provider("openrouter"))


def test_repr_does_not_expose_the_key(
    client: OpenAIClient,
) -> None:
    assert TEST_KEY not in repr(client)
    assert "openrouter" in repr(client)


def test_create_openai_client_configures_the_sdk(
    settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}

    def fake_async_openai(**kwargs: object) -> object:
        captured.update(kwargs)
        return object()

    monkeypatch.setattr(openai_module, "AsyncOpenAI", fake_async_openai)

    openai_module._create_openai_client(
        settings,
        "secret",
        "https://openrouter.ai/api/v1",
    )

    assert captured["api_key"] == "secret"
    assert captured["base_url"] == "https://openrouter.ai/api/v1"
    assert captured["max_retries"] == 0
    assert captured["timeout"] == settings.request_timeout_ms / 1000


async def test_history_and_tools_are_mapped_to_chat_completions(
    client: OpenAIClient,
    fake_sdk: FakeOpenAIClient,
) -> None:
    messages = [
        Message(role="user", content="hello"),
        Message(
            role="assistant",
            content="",
            tool_calls=(
                ToolCallRequest(
                    id="call_1",
                    name="read_file",
                    arguments={"path": "a.txt"},
                ),
            ),
        ),
        Message(
            role="tool",
            content="contents",
            tool_call_id="call_1",
            name="read_file",
        ),
    ]
    tools = [
        ToolDefinition(
            name="read_file",
            description="Read a file.",
            parameters_json_schema={
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        )
    ]

    await _collect(client, messages, tools, "Be helpful.")

    call = fake_sdk.completions.calls[0]
    assert call["model"] == "google/gemini-3.8-flash"
    assert call["stream"] is True
    assert call["stream_options"] == {"include_usage": True}
    assert call["max_tokens"] == client._settings.max_output_tokens
    assert call["messages"] == [
        {"role": "system", "content": "Be helpful."},
        {"role": "user", "content": "hello"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "read_file",
                        "arguments": json_arguments({"path": "a.txt"}),
                    },
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "contents"},
    ]
    assert call["tools"] == [
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a file.",
                "parameters": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"],
                },
            },
        }
    ]


async def test_assistant_without_calls_keeps_text(
    client: OpenAIClient,
    fake_sdk: FakeOpenAIClient,
) -> None:
    await _collect(client, [Message(role="assistant", content="my answer")])

    assert fake_sdk.completions.calls[0]["messages"] == [
        {"role": "assistant", "content": "my answer"}
    ]


def test_tool_message_requires_a_call_id(client: OpenAIClient) -> None:
    with pytest.raises(ValueError, match="call id"):
        openai_module._messages_from(
            [Message(role="tool", content="result", name="read_file")],
            None,
        )


async def test_text_stream_emits_usage_and_done(
    client: OpenAIClient,
    fake_sdk: FakeOpenAIClient,
) -> None:
    fake_sdk.completions.chunks = [
        make_chunk(content="Hel"),
        make_chunk(content="lo"),
        make_chunk(usage=make_usage(prompt=4, completion=2, cached=1)),
    ]

    events = await _collect(client, [Message(role="user", content="hi")])

    assert [event.event_type for event in events] == [
        "text_delta",
        "text_delta",
        "usage",
        "done",
    ]
    assert events[0].data == "Hel"
    assert events[1].data == "lo"
    assert events[2].data.input_tokens == 4
    assert events[2].data.output_tokens == 2
    assert events[2].data.cached_tokens == 1
    assert events[2].data.total_tokens == 6
    assert events[3].data == "gemini-3.8-flash"


async def test_stream_done_preserves_finish_reason(
    client: OpenAIClient,
    fake_sdk: FakeOpenAIClient,
) -> None:
    fake_sdk.completions.chunks = [
        make_chunk(content="truncated", finish_reason="length")
    ]

    events = await _collect(client, [Message(role="user", content="hi")])

    assert events[-1].event_type == "done"
    assert events[-1].metadata == {"finish_reason": "length"}


async def test_reasoning_is_surfaced_as_thought_text(
    client: OpenAIClient,
    fake_sdk: FakeOpenAIClient,
) -> None:
    fake_sdk.completions.chunks = [
        make_chunk(reasoning="I should read the file."),
        make_chunk(content="Done."),
    ]

    events = await _collect(client, [Message(role="user", content="go")])

    assert events[0].event_type == "text_delta"
    assert events[0].data == "I should read the file."
    assert events[0].metadata == {"thought": True}
    assert events[1].event_type == "text_delta"
    assert events[1].metadata == {}


async def test_reasoning_content_is_also_supported(
    client: OpenAIClient,
    fake_sdk: FakeOpenAIClient,
) -> None:
    delta = SimpleNamespace(content=None, reasoning_content="reasoning")
    fake_sdk.completions.chunks = [
        SimpleNamespace(choices=[SimpleNamespace(delta=delta)], usage=None)
    ]

    events = await _collect(client, [Message(role="user", content="go")])

    assert events[0].metadata == {"thought": True}
    assert events[0].data == "reasoning"


async def test_structured_reasoning_details_are_surfaced(
    client: OpenAIClient,
    fake_sdk: FakeOpenAIClient,
) -> None:
    delta = SimpleNamespace(
        content=None,
        model_extra={
            "reasoning_details": [
                {"type": "reasoning.text", "text": "considering "},
                {"type": "reasoning.encrypted", "data": "hidden"},
                {"type": "reasoning.summary", "summary": "the options"},
            ]
        },
    )
    fake_sdk.completions.chunks = [
        SimpleNamespace(choices=[SimpleNamespace(delta=delta)], usage=None)
    ]

    events = await _collect(client, [Message(role="user", content="go")])

    assert events[0].event_type == "text_delta"
    assert events[0].data == "considering the options"
    assert events[0].metadata == {"thought": True}
    assert "hidden" not in str(events[0].data)


async def test_raw_reasoning_takes_precedence_over_structured_details(
    client: OpenAIClient,
    fake_sdk: FakeOpenAIClient,
) -> None:
    delta = SimpleNamespace(
        content=None,
        reasoning="raw",
        reasoning_details=[{"type": "reasoning.text", "text": "duplicate"}],
    )
    fake_sdk.completions.chunks = [
        SimpleNamespace(choices=[SimpleNamespace(delta=delta)], usage=None)
    ]

    events = await _collect(client, [Message(role="user", content="go")])

    assert events[0].data == "raw"


async def test_reasoning_maps_to_thinking_agent_events(
    client: OpenAIClient,
    fake_sdk: FakeOpenAIClient,
) -> None:
    from gemini_cli.core.streaming import AgentEventType, from_stream_event

    fake_sdk.completions.chunks = [
        make_chunk(reasoning="considering"),
        make_chunk(content="answer"),
        make_chunk(
            tool_calls=[
                make_tool_call(0, call_id="c", name="read_file", arguments="{}")
            ]
        ),
    ]

    stream_events = await _collect(client, [Message(role="user", content="go")])
    agent_events = [
        mapped
        for event in stream_events
        if (mapped := from_stream_event(event)) is not None
    ]

    assert agent_events[0].event_type is AgentEventType.THINKING
    assert agent_events[0].data == "considering"
    assert agent_events[1].event_type is AgentEventType.TEXT_CHUNK
    assert agent_events[2].event_type is AgentEventType.TOOL_CALL_START
    assert agent_events[2].data.name == "read_file"


async def test_tool_call_fragments_are_assembled(
    client: OpenAIClient,
    fake_sdk: FakeOpenAIClient,
) -> None:
    fake_sdk.completions.chunks = [
        make_chunk(
            tool_calls=[
                make_tool_call(
                    0,
                    call_id="call_abc",
                    name="read_file",
                    arguments='{"path":',
                )
            ]
        ),
        make_chunk(
            tool_calls=[make_tool_call(0, arguments='"a.txt"}')],
            finish_reason="tool_calls",
        ),
    ]

    events = await _collect(client, [Message(role="user", content="go")])

    tool_events = [event for event in events if event.event_type == "tool_call_delta"]
    assert len(tool_events) == 1
    call = tool_events[0].data
    assert call.id == "call_abc"
    assert call.name == "read_file"
    assert call.arguments == {"path": "a.txt"}
    assert [event.event_type for event in events[-2:]] == ["usage", "done"]


async def test_tool_call_without_id_gets_a_synthetic_one(
    client: OpenAIClient,
    fake_sdk: FakeOpenAIClient,
) -> None:
    fake_sdk.completions.chunks = [
        make_chunk(
            tool_calls=[
                make_tool_call(0, name="read_file", arguments='{"path":"a.txt"}')
            ]
        )
    ]

    events = await _collect(client, [Message(role="user", content="go")])

    call = next(event for event in events if event.event_type == "tool_call_delta")
    assert call.data.id == "call_0"


async def test_empty_tool_arguments_become_an_empty_object(
    client: OpenAIClient,
    fake_sdk: FakeOpenAIClient,
) -> None:
    fake_sdk.completions.chunks = [
        make_chunk(tool_calls=[make_tool_call(0, call_id="c", name="noop")])
    ]

    events = await _collect(client, [Message(role="user", content="go")])

    call = next(event for event in events if event.event_type == "tool_call_delta")
    assert call.data.arguments == {}


async def test_invalid_tool_arguments_emit_an_error(
    client: OpenAIClient,
    fake_sdk: FakeOpenAIClient,
) -> None:
    fake_sdk.completions.chunks = [
        make_chunk(
            tool_calls=[
                make_tool_call(0, call_id="c", name="read_file", arguments="{oops")
            ]
        )
    ]

    events = await _collect(client, [Message(role="user", content="go")])

    assert events[0].event_type == "error"
    assert isinstance(events[0].data, LLMError)
    assert "invalid JSON" in str(events[0].data)
    assert not any(event.event_type == "tool_call_delta" for event in events)


async def test_usage_accepts_plain_mappings(
    client: OpenAIClient,
    fake_sdk: FakeOpenAIClient,
) -> None:
    fake_sdk.completions.chunks = [
        make_chunk(
            usage={
                "prompt_tokens": 7,
                "completion_tokens": 3,
                "total_tokens": 10,
                "prompt_tokens_details": {"cached_tokens": 2},
            }
        )
    ]

    events = await _collect(client, [Message(role="user", content="go")])

    usage = next(event.data for event in events if event.event_type == "usage")
    assert usage.input_tokens == 7
    assert usage.output_tokens == 3
    assert usage.cached_tokens == 2
    assert usage.total_tokens == 10


@pytest.mark.parametrize("status", [401, 429, 500])
async def test_status_errors_become_llm_errors(
    client: OpenAIClient,
    fake_sdk: FakeOpenAIClient,
    status: int,
) -> None:
    fake_sdk.completions.error = FakeApiError(status)

    events = await _collect(client, [Message(role="user", content="go")])

    assert events[0].event_type == "error"
    error = events[0].data
    assert isinstance(error, LLMError)
    assert error.status == status
    assert TEST_KEY not in str(error)
    assert events[0].metadata["status"] == (
        "rate_limited" if status == 429 else "error"
    )


async def test_stream_errors_become_error_events(
    client: OpenAIClient,
    fake_sdk: FakeOpenAIClient,
) -> None:
    fake_sdk.completions.chunks = [make_chunk(content="partial")]
    fake_sdk.completions.stream_error = FakeApiError(500)

    events = await _collect(client, [Message(role="user", content="go")])

    assert events[0].event_type == "text_delta"
    assert events[1].event_type == "error"
    assert events[-1].event_type == "done"


async def test_timeout_is_reported_as_a_timeout(
    client: OpenAIClient,
    fake_sdk: FakeOpenAIClient,
) -> None:
    fake_sdk.completions.error = FakeTimeoutError("late")

    events = await _collect(client, [Message(role="user", content="go")])

    assert events[0].event_type == "error"
    assert events[0].metadata["status"] == "timeout"
    assert isinstance(events[0].data, LLMError)


async def test_cancellation_is_re_raised(
    client: OpenAIClient,
    fake_sdk: FakeOpenAIClient,
) -> None:
    fake_sdk.completions.stream_error = asyncio.CancelledError()

    with pytest.raises(asyncio.CancelledError):
        await _collect(client, [Message(role="user", content="go")])


async def test_reasoning_effort_matches_the_model_thinking_levels(
    client: OpenAIClient,
    fake_sdk: FakeOpenAIClient,
) -> None:
    client._settings = client._settings.model_copy(
        update={"model": "gemini-4-argon", "thinking_level": "high"}
    )

    await _collect(client, [Message(role="user", content="go")])

    assert fake_sdk.completions.calls[0]["extra_body"] == {"reasoning_effort": "high"}


async def test_auto_thinking_level_omits_reasoning_effort(
    client: OpenAIClient,
    fake_sdk: FakeOpenAIClient,
) -> None:
    client._settings = client._settings.model_copy(
        update={"model": "gemini-4-argon", "thinking_level": "auto"}
    )

    await _collect(client, [Message(role="user", content="go")])

    assert "extra_body" not in fake_sdk.completions.calls[0]


async def test_models_without_thinking_levels_omit_reasoning_effort(
    client: OpenAIClient,
    fake_sdk: FakeOpenAIClient,
) -> None:
    client._settings = client._settings.model_copy(
        update={"model": "gemma-4-31b-it", "thinking_level": "high"}
    )

    await _collect(client, [Message(role="user", content="go")])

    assert "extra_body" not in fake_sdk.completions.calls[0]


@pytest.mark.parametrize(
    ("model", "role"),
    [
        ("gemini-2.5-flash-lite", "code"),
        ("gemini-3.8-flash", "poet"),
    ],
)
async def test_roles_do_not_add_sampling_parameters(
    client: OpenAIClient,
    fake_sdk: FakeOpenAIClient,
    model: str,
    role: str,
) -> None:
    """Roles are prompt-only on newer and legacy OpenAI-compatible models."""
    client._settings = client._settings.model_copy(
        update={"model": model, "role": role}
    )

    await _collect(client, [Message(role="user", content="go")])

    call = fake_sdk.completions.calls[0]
    assert "temperature" not in call
    assert "top_p" not in call
    assert "extra_body" not in call


async def test_endpoint_alias_is_used_for_requests(
    client: OpenAIClient,
    fake_sdk: FakeOpenAIClient,
) -> None:
    models.register_endpoint_catalog(["google/gemini-3.8-flash"])

    await _collect(client, [Message(role="user", content="go")])

    assert fake_sdk.completions.calls[0]["model"] == "google/gemini-3.8-flash"


async def test_custom_prefixed_model_is_not_double_prefixed(
    client: OpenAIClient,
    fake_sdk: FakeOpenAIClient,
) -> None:
    client._settings = client._settings.model_copy(
        update={"model": "google/gemini-custom-preview"}
    )

    await _collect(client, [Message(role="user", content="go")])

    assert fake_sdk.completions.calls[0]["model"] == "google/gemini-custom-preview"


async def test_model_defaults_to_the_namespace_for_openrouter(
    client: OpenAIClient,
    fake_sdk: FakeOpenAIClient,
) -> None:
    await _collect(client, [Message(role="user", content="go")])

    assert fake_sdk.completions.calls[0]["model"] == "google/gemini-3.8-flash"


async def test_close_releases_the_sdk_client(
    client: OpenAIClient,
    fake_sdk: FakeOpenAIClient,
) -> None:
    await _collect(client, [Message(role="user", content="go")])
    await client.aclose()

    assert fake_sdk.closed is True


async def test_model_discovery_registers_tool_capable_gemini_models(
    client: OpenAIClient,
    fake_http: type[FakeHttpClient],
) -> None:
    fake_http.response = FakeHttpResponse(
        catalog_payload(
            tool_entry("google/gemini-3.8-flash"),
            tool_entry("google/gemini-4-argon", tools=False),
            tool_entry("google/gemini-4-carbon", output="image"),
            tool_entry("google/gemini-9-flash-preview"),
        )
    )

    supported = await client.list_available_models()

    assert supported == ["gemini-3.8-flash", "gemini-9-flash-preview"]
    assert models.endpoint_model_id("gemini-3.8-flash") == "google/gemini-3.8-flash"
    assert models.endpoint_model_id("gemini-9-flash-preview") == (
        "google/gemini-9-flash-preview"
    )
    assert fake_http.calls == [
        {
            "url": "https://openrouter.ai/api/v1/models",
            "headers": {"Authorization": f"Bearer {TEST_KEY}"},
        }
    ]


async def test_model_discovery_reports_http_status_errors(
    client: OpenAIClient,
    fake_http: type[FakeHttpClient],
) -> None:
    fake_http.response = FakeHttpResponse(status_code=401)

    with pytest.raises(LLMError) as excinfo:
        await client.list_available_models()

    assert excinfo.value.status == 401


async def test_model_discovery_reports_connection_errors(
    client: OpenAIClient,
    fake_http: type[FakeHttpClient],
) -> None:
    fake_http.error = openai_module.httpx.ConnectError("down")

    with pytest.raises(LLMError, match="discovery failed"):
        await client.list_available_models()


async def test_model_discovery_rejects_malformed_json(
    client: OpenAIClient,
    fake_http: type[FakeHttpClient],
) -> None:
    fake_http.response = FakeHttpResponse(json_error=ValueError("bad json"))

    with pytest.raises(LLMError, match="discovery failed"):
        await client.list_available_models()


@pytest.mark.parametrize("payload", [None, [], {"data": "nope"}, {}])
async def test_model_discovery_rejects_unexpected_payloads(
    client: OpenAIClient,
    fake_http: type[FakeHttpClient],
    payload: object,
) -> None:
    fake_http.response = FakeHttpResponse(payload)

    with pytest.raises(LLMError, match="unexpected"):
        await client.list_available_models()


def test_accumulator_supports_parallel_calls() -> None:
    accumulator = OpenAIToolCallAccumulator()
    accumulator.feed(
        make_tool_call(0, call_id="a", name="read_file", arguments='{"path":"a"}')
    )
    accumulator.feed(
        make_tool_call(1, call_id="b", name="grep", arguments='{"pattern":"x"}')
    )

    calls = accumulator.complete()

    assert [call.id for call in calls] == ["a", "b"]
    assert calls[0].arguments == {"path": "a"}
    assert calls[1].arguments == {"pattern": "x"}


def test_accumulator_rejects_non_object_arguments() -> None:
    accumulator = OpenAIToolCallAccumulator()
    accumulator.feed(make_tool_call(0, call_id="a", name="noop", arguments="[1, 2]"))

    with pytest.raises(ValueError, match="invalid JSON"):
        accumulator.complete()


def test_settings_can_override_the_provider_endpoint(settings: Settings) -> None:
    configured = settings.model_copy(update={"base_url": "https://gateway.test/v1"})
    client = OpenAIClient(
        configured,
        api_key=TEST_KEY,
        provider=get_provider("openrouter"),
    )

    assert client._base_url == "https://gateway.test/v1"
