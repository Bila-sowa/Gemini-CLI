"""Integration tests for the think-act-observe agent loop."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import pytest

from gemini_cli.cli.turn import TurnRunner
from gemini_cli.config import Settings
from gemini_cli.core.agent import Agent
from gemini_cli.core.context_manager import (
    ContextManager,
    estimate_messages,
    estimate_tokens,
)
from gemini_cli.core.context_tracker import ContextWindowTracker
from gemini_cli.core.session import Session
from gemini_cli.core.streaming import AgentEvent, AgentEventType
from gemini_cli.llm import LLMError, Message, StreamEvent, ToolCallRequest
from gemini_cli.sandbox.approval import ApprovalDecision, ApprovalManager
from gemini_cli.tools import ToolRegistry
from gemini_cli.tools.base import RiskLevel, ToolResult
from tests.fixtures.fake_llm import (
    FakeLLMClient,
    error_response,
    text_response,
    thinking_response,
    tool_call_response,
)
from tests.fixtures.fake_tools import FakeApprovalCallback, FakeParams, FakeTool

SYSTEM_PROMPT = "You are a test agent."


@dataclass
class Harness:
    """Everything a test needs to drive one agent."""

    agent: Agent
    session: Session
    client: FakeLLMClient
    context_window: ContextWindowTracker
    registry: ToolRegistry


def build_harness(
    tmp_path: Path,
    responses: Sequence[Sequence[StreamEvent] | BaseException],
    *,
    tools: Sequence[FakeTool] = (),
    approval: ApprovalManager | None = None,
    max_iterations: int = 25,
    max_input_chars: int = 32_000,
) -> Harness:
    """Build an agent wired to deterministic collaborators."""
    settings = Settings(
        _env_file=None,
        allowed_roots=[tmp_path],
        max_agent_iterations=max_iterations,
        max_input_chars=max_input_chars,
    )
    registry = ToolRegistry()
    for tool in tools:
        registry.register(tool)

    context_window = ContextWindowTracker(window_tokens=50_000)
    client = FakeLLMClient(responses)
    agent = Agent(
        client,
        registry,
        approval if approval is not None else ApprovalManager(),
        ContextManager(50_000),
        context_window,
        settings,
        SYSTEM_PROMPT,
    )
    return Harness(
        agent=agent,
        session=Session(model="gemini-2.5-flash"),
        client=client,
        context_window=context_window,
        registry=registry,
    )


async def collect(harness: Harness, message: str = "hello") -> list[AgentEvent]:
    return [event async for event in harness.agent.run(harness.session, message)]


def event_types(events: Sequence[AgentEvent]) -> list[AgentEventType]:
    return [event.event_type for event in events]


def make_call(
    call_id: str = "call_1",
    name: str = "fake_tool",
    value: str = "x",
    *,
    thought_signature: bytes | None = None,
) -> ToolCallRequest:
    return ToolCallRequest(
        id=call_id,
        name=name,
        arguments={"value": value},
        thought_signature=thought_signature,
    )


async def test_text_only_turn(tmp_path: Path) -> None:
    harness = build_harness(tmp_path, [text_response("Hello there")])

    events = await collect(harness)

    assert event_types(events) == [AgentEventType.TEXT_CHUNK, AgentEventType.DONE]
    assert events[0].data == "Hello there"
    assert [message.role for message in harness.session.messages] == [
        "user",
        "assistant",
    ]
    assert harness.session.messages[1].content == "Hello there"
    assert harness.session.total_input_tokens == 10
    assert harness.session.total_output_tokens == 5
    assert harness.session.iteration_count == 1
    expected = estimate_tokens(SYSTEM_PROMPT) + estimate_messages(
        harness.session.get_history()
    )
    status = harness.context_window.status()
    assert status.used_tokens == expected
    assert status.budget_tokens == 50_000
    assert status.trimmed is False


async def test_truncated_response_is_continued(tmp_path: Path) -> None:
    harness = build_harness(
        tmp_path,
        [
            text_response("partial", finish_reason="length"),
            text_response(" and complete", finish_reason="stop"),
        ],
    )

    events = await collect(harness)

    assert event_types(events) == [
        AgentEventType.TEXT_CHUNK,
        AgentEventType.TEXT_CHUNK,
        AgentEventType.DONE,
    ]
    assert len(harness.client.calls) == 2
    continuation = harness.session.messages[2]
    assert continuation.role == "user"
    assert "cut off" in continuation.content
    assert harness.client.calls[1]["messages"][-1] == continuation
    assert harness.session.messages[-1].content == " and complete"
    assert harness.session.iteration_count == 2
    assert harness.session.total_output_tokens == 10


async def test_truncated_tool_call_is_not_executed_and_is_continued(
    tmp_path: Path,
) -> None:
    tool = FakeTool()
    call = make_call()
    truncated_tool_response = [
        StreamEvent("text_delta", data="partial "),
        StreamEvent("tool_call_delta", data=call),
        StreamEvent(
            "done",
            data="fake-model",
            metadata={"finish_reason": "length"},
        ),
    ]
    harness = build_harness(
        tmp_path,
        [truncated_tool_response, text_response("continued", finish_reason="stop")],
        tools=[tool],
    )

    events = await collect(harness)

    assert event_types(events) == [
        AgentEventType.TEXT_CHUNK,
        AgentEventType.TOOL_CALL_START,
        AgentEventType.TOOL_CALL_END,
        AgentEventType.TEXT_CHUNK,
        AgentEventType.DONE,
    ]
    end = events[2]
    assert end.metadata is not None
    assert end.metadata["status"] == "error"
    assert isinstance(end.data, ToolResult)
    assert end.data.success is False
    assert "truncated" in (end.data.error or "")
    assert tool.calls == []
    assert len(harness.client.calls) == 2
    assert [message.role for message in harness.session.messages] == [
        "user",
        "assistant",
        "user",
        "assistant",
    ]
    assert harness.session.messages[1].content == "partial "
    assert harness.session.messages[1].tool_calls == ()
    assert "cut off" in harness.session.messages[2].content
    assert harness.session.messages[-1].content == "continued"
    assert harness.session.iteration_count == 2


async def test_repeated_truncated_tool_call_fails_without_execution(
    tmp_path: Path,
) -> None:
    tool = FakeTool()
    call = make_call()
    truncated_tool_response = [
        StreamEvent("tool_call_delta", data=call),
        StreamEvent(
            "done",
            data="fake-model",
            metadata={"finish_reason": "max_tokens"},
        ),
    ]
    harness = build_harness(
        tmp_path,
        [list(truncated_tool_response) for _ in range(3)],
        tools=[tool],
    )

    events = await collect(harness)

    assert [event.event_type for event in events].count(AgentEventType.ERROR) == 1
    assert any(
        event.event_type is AgentEventType.ERROR and "truncated" in event.data
        for event in events
    )
    assert events[-1].event_type is AgentEventType.DONE
    assert tool.calls == []
    assert [message.role for message in harness.session.messages] == ["user"]
    assert harness.session.iteration_count == 3


async def test_empty_response_is_retried_without_polluting_history(
    tmp_path: Path,
) -> None:
    harness = build_harness(
        tmp_path,
        [
            text_response("", finish_reason="stop"),
            text_response("Recovered", finish_reason="stop"),
        ],
    )

    events = await collect(harness)

    assert event_types(events) == [AgentEventType.TEXT_CHUNK, AgentEventType.DONE]
    assert events[0].data == "Recovered"
    assert len(harness.client.calls) == 2
    assert [message.role for message in harness.session.messages] == [
        "user",
        "assistant",
    ]
    assert harness.session.messages[-1].content == "Recovered"
    assert harness.session.iteration_count == 2


async def test_repeated_empty_responses_fail_explicitly(tmp_path: Path) -> None:
    harness = build_harness(
        tmp_path,
        [text_response("", finish_reason="stop") for _ in range(3)],
    )

    events = await collect(harness)

    assert event_types(events) == [AgentEventType.ERROR, AgentEventType.DONE]
    assert "empty response" in events[0].data
    assert len(harness.client.calls) == 3
    assert [message.role for message in harness.session.messages] == ["user"]
    assert harness.session.iteration_count == 3


async def test_request_shape(tmp_path: Path) -> None:
    tool = FakeTool()
    harness = build_harness(tmp_path, [text_response("hi")], tools=[tool])

    await collect(harness, "what is this?")

    request = harness.client.calls[0]
    assert request["system_instruction"] == SYSTEM_PROMPT
    assert all(isinstance(message, Message) for message in request["messages"])
    assert request["messages"][0].role == "user"
    assert request["messages"][0].content == "what is this?"
    assert [definition.name for definition in request["tools"]] == ["fake_tool"]
    assert "value" in request["tools"][0].parameters_json_schema["properties"]


async def test_tool_call_round_trip(tmp_path: Path) -> None:
    tool = FakeTool(result=ToolResult(success=True, output="file contents"))
    call = make_call()
    harness = build_harness(
        tmp_path,
        [tool_call_response([call]), text_response("All done")],
        tools=[tool],
    )

    events = await collect(harness)

    assert event_types(events) == [
        AgentEventType.TOOL_CALL_START,
        AgentEventType.TOOL_CALL_END,
        AgentEventType.TEXT_CHUNK,
        AgentEventType.DONE,
    ]
    assert events[0].data is call
    assert events[0].metadata == {"tool": "fake_tool", "call_id": "call_1"}
    assert events[1].data == ToolResult(success=True, output="file contents")
    assert events[1].metadata == {
        "tool": "fake_tool",
        "call_id": "call_1",
        "status": "success",
    }

    assert tool.calls == [FakeParams(value="x")]
    assert [message.role for message in harness.session.messages] == [
        "user",
        "assistant",
        "tool",
        "assistant",
    ]
    observation = harness.session.messages[2]
    assert observation.name == "fake_tool"
    assert observation.tool_call_id == "call_1"
    assert observation.content == "file contents"

    assert len(harness.client.calls) == 2
    assert len(harness.client.calls[1]["messages"]) == 3
    assert harness.session.total_input_tokens == 20
    assert harness.session.total_output_tokens == 10
    status = harness.context_window.status()
    assert status.used_tokens >= (
        estimate_tokens(SYSTEM_PROMPT)
        + estimate_messages(harness.session.get_history())
    )
    assert status.used_tokens <= status.budget_tokens


async def test_tool_signature_is_replayed_to_the_next_request(tmp_path: Path) -> None:
    tool = FakeTool()
    signature = b"opaque-thought-signature"
    call = make_call(thought_signature=signature)
    harness = build_harness(
        tmp_path,
        [tool_call_response([call]), text_response("All done")],
        tools=[tool],
    )

    await collect(harness)

    replayed = harness.client.calls[1]["messages"][1]
    assert replayed.role == "assistant"
    assert replayed.tool_calls[0].thought_signature == signature


async def test_multiple_tool_calls_in_one_turn(tmp_path: Path) -> None:
    tool = FakeTool()
    harness = build_harness(
        tmp_path,
        [
            tool_call_response([make_call(value="a"), make_call("call_2", value="b")]),
            text_response("done"),
        ],
        tools=[tool],
    )

    events = await collect(harness)

    # Both requests are announced while the stream is consumed, then each
    # execution completes in order.
    assert event_types(events) == [
        AgentEventType.TOOL_CALL_START,
        AgentEventType.TOOL_CALL_START,
        AgentEventType.TOOL_CALL_END,
        AgentEventType.TOOL_CALL_END,
        AgentEventType.TEXT_CHUNK,
        AgentEventType.DONE,
    ]
    assert [call.value for call in tool.calls] == ["a", "b"]
    observations = [
        message for message in harness.session.messages if message.role == "tool"
    ]
    assert len(observations) == 2


async def test_iteration_limit_stops_the_loop(tmp_path: Path) -> None:
    tool = FakeTool()
    harness = build_harness(
        tmp_path,
        [
            tool_call_response([make_call("call_1")]),
            tool_call_response([make_call("call_2")]),
            text_response("never requested"),
        ],
        tools=[tool],
        max_iterations=2,
    )

    events = await collect(harness)

    assert event_types(events) == [
        AgentEventType.TOOL_CALL_START,
        AgentEventType.TOOL_CALL_END,
        AgentEventType.TOOL_CALL_START,
        AgentEventType.TOOL_CALL_END,
        AgentEventType.ERROR,
        AgentEventType.DONE,
    ]
    assert "maximum" in events[-2].data
    assert "2" in events[-2].data
    assert harness.session.iteration_count == 2
    assert harness.client.remaining == 1


async def test_iteration_limit_resets_per_turn_and_keeps_session(
    tmp_path: Path,
) -> None:
    tool = FakeTool()
    harness = build_harness(
        tmp_path,
        [
            tool_call_response([make_call("call_1")]),
            text_response("first done"),
            tool_call_response([make_call("call_2")]),
            text_response("second done"),
        ],
        tools=[tool],
        max_iterations=2,
    )

    first = await collect(harness, "first")
    second = await collect(harness, "second")

    assert AgentEventType.ERROR not in event_types(first)
    assert AgentEventType.ERROR not in event_types(second)
    assert first[-2].data == "first done"
    assert second[-2].data == "second done"
    # The guard is per turn, while the session keeps cumulative accounting.
    assert harness.session.iteration_count == 4
    assert harness.session.total_input_tokens == 40
    assert harness.session.total_output_tokens == 20
    assert [message.role for message in harness.session.messages] == [
        "user",
        "assistant",
        "tool",
        "assistant",
        "user",
        "assistant",
        "tool",
        "assistant",
    ]
    assert harness.session.messages[0].content == "first"
    assert harness.session.messages[3].content == "first done"
    assert harness.session.messages[-1].content == "second done"


async def test_denied_tool_call_is_observed_and_loop_continues(
    tmp_path: Path,
) -> None:
    callback = FakeApprovalCallback(ApprovalDecision.DENIED)
    tool = FakeTool(risk_level=RiskLevel.WRITE)
    harness = build_harness(
        tmp_path,
        [tool_call_response([make_call()]), text_response("Understood")],
        tools=[tool],
        approval=ApprovalManager(callback),
    )

    events = await collect(harness)

    assert event_types(events) == [
        AgentEventType.TOOL_CALL_START,
        AgentEventType.TOOL_CALL_END,
        AgentEventType.TEXT_CHUNK,
        AgentEventType.DONE,
    ]
    assert events[1].metadata is not None
    assert events[1].metadata["status"] == "denied"
    assert tool.calls == []
    assert harness.session.messages[2].content == ("The user denied this tool call.")
    assert len(callback.calls) == 1


async def test_missing_approval_handler_denies_destructive_tool(
    tmp_path: Path,
) -> None:
    tool = FakeTool(risk_level=RiskLevel.DESTRUCTIVE)
    harness = build_harness(
        tmp_path,
        [tool_call_response([make_call()]), text_response("Understood")],
        tools=[tool],
    )

    events = await collect(harness)

    assert event_types(events) == [
        AgentEventType.TOOL_CALL_START,
        AgentEventType.TOOL_CALL_END,
        AgentEventType.TEXT_CHUNK,
        AgentEventType.DONE,
    ]
    assert events[1].metadata is not None
    assert events[1].metadata["status"] == "denied"
    assert tool.calls == []
    assert "requires approval" in harness.session.messages[2].content


async def test_unknown_tool_produces_an_observation(tmp_path: Path) -> None:
    harness = build_harness(
        tmp_path,
        [
            tool_call_response([make_call(name="missing_tool")]),
            text_response("recovered"),
        ],
    )

    events = await collect(harness)

    assert event_types(events) == [
        AgentEventType.TOOL_CALL_START,
        AgentEventType.TOOL_CALL_END,
        AgentEventType.TEXT_CHUNK,
        AgentEventType.DONE,
    ]
    assert events[1].metadata is not None
    assert events[1].metadata["status"] == "error"
    assert "Unknown tool" in harness.session.messages[2].content
    assert harness.session.messages[-1].content == "recovered"


async def test_tool_failure_is_reported_without_breaking_the_loop(
    tmp_path: Path,
) -> None:
    tool = FakeTool(result=ToolResult(success=False, output="partial", error="boom"))
    harness = build_harness(
        tmp_path,
        [tool_call_response([make_call()]), text_response("noted")],
        tools=[tool],
    )

    events = await collect(harness)

    assert events[1].metadata is not None
    assert events[1].metadata["status"] == "error"
    assert harness.session.messages[2].content == "boom\n\npartial"
    assert harness.session.messages[-1].content == "noted"


async def test_empty_message_is_rejected(tmp_path: Path) -> None:
    harness = build_harness(tmp_path, [])

    events = await collect(harness, "   ")

    assert event_types(events) == [AgentEventType.ERROR, AgentEventType.DONE]
    assert "must not be empty" in events[0].data
    assert harness.client.calls == []
    assert harness.session.messages == []


async def test_oversized_message_is_rejected(tmp_path: Path) -> None:
    harness = build_harness(tmp_path, [], max_input_chars=100)

    events = await collect(harness, "x" * 101)

    assert event_types(events) == [AgentEventType.ERROR, AgentEventType.DONE]
    assert "100" in events[0].data
    assert harness.client.calls == []
    assert harness.session.messages == []


async def test_stream_error_event_ends_the_turn(tmp_path: Path) -> None:
    harness = build_harness(
        tmp_path,
        [error_response("rate limited", status="rate_limited")],
    )

    events = await collect(harness)

    assert event_types(events) == [AgentEventType.ERROR, AgentEventType.DONE]
    assert events[0].data == "rate limited"
    assert events[0].metadata == {"status": "rate_limited"}
    assert [message.role for message in harness.session.messages] == ["user"]


async def test_raised_llm_error_ends_the_turn(tmp_path: Path) -> None:
    harness = build_harness(tmp_path, [LLMError("model unavailable")])

    events = await collect(harness)

    assert event_types(events) == [AgentEventType.ERROR, AgentEventType.DONE]
    assert events[0].data == "model unavailable"


async def test_read_tool_is_auto_approved(tmp_path: Path) -> None:
    callback = FakeApprovalCallback()
    tool = FakeTool(risk_level=RiskLevel.READ)
    harness = build_harness(
        tmp_path,
        [tool_call_response([make_call()]), text_response("done")],
        tools=[tool],
        approval=ApprovalManager(callback),
    )

    await collect(harness)

    assert callback.calls == []
    assert len(tool.calls) == 1


async def test_write_tool_asks_for_approval(tmp_path: Path) -> None:
    callback = FakeApprovalCallback(ApprovalDecision.APPROVED)
    tool = FakeTool(risk_level=RiskLevel.WRITE)
    harness = build_harness(
        tmp_path,
        [tool_call_response([make_call()]), text_response("done")],
        tools=[tool],
        approval=ApprovalManager(callback),
    )

    await collect(harness)

    assert len(callback.calls) == 1
    assert callback.calls[0][1] == "write"
    assert len(tool.calls) == 1


async def test_thinking_is_shown_but_not_replayed(tmp_path: Path) -> None:
    harness = build_harness(
        tmp_path,
        [thinking_response("pondering", "answer")],
    )

    events = await collect(harness)

    assert event_types(events) == [
        AgentEventType.THINKING,
        AgentEventType.TEXT_CHUNK,
        AgentEventType.DONE,
    ]
    assert events[0].data == "pondering"
    assert harness.session.messages[1].content == "answer"


async def test_done_is_emitted_exactly_once(tmp_path: Path) -> None:
    harness = build_harness(tmp_path, [text_response("hi")])

    events = await collect(harness)

    assert event_types(events).count(AgentEventType.DONE) == 1


async def test_context_status_is_recomputed_after_a_session_restore(
    tmp_path: Path,
) -> None:
    harness = build_harness(tmp_path, [text_response("Hello")])
    await collect(harness)
    before = harness.context_window.status()

    restored = Session(model="gemini-2.5-flash")
    restored.messages = list(harness.session.get_history())
    harness.agent.refresh_context(restored)

    after = harness.context_window.status()
    assert after.used_tokens == before.used_tokens
    assert after.percentage == before.percentage
    assert after.trimmed == before.trimmed


async def test_stop_after_tool_call_delta_does_not_execute_the_tool(
    tmp_path: Path,
) -> None:
    call = make_call()

    class BlockingToolCallClient:
        def __init__(self) -> None:
            self.closed = asyncio.Event()

        async def generate_stream(
            self,
            messages: Sequence[Message],
            tools: Sequence[object] | None = None,
            system_instruction: str | None = None,
        ) -> AsyncIterator[StreamEvent]:
            del messages, tools, system_instruction
            yield StreamEvent("tool_call_delta", data=call)
            try:
                await asyncio.Event().wait()
            finally:
                self.closed.set()

    settings = Settings(_env_file=None, allowed_roots=[tmp_path])
    client = BlockingToolCallClient()
    tool = FakeTool()
    registry = ToolRegistry()
    registry.register(tool)
    agent = Agent(
        client,  # type: ignore[arg-type]
        registry,
        ApprovalManager(),
        ContextManager(50_000),
        ContextWindowTracker(50_000),
        settings,
        SYSTEM_PROMPT,
    )
    session = Session(model="gemini-2.5-flash")
    runner: TurnRunner | None = None

    async def consume() -> None:
        nonlocal runner
        task = asyncio.current_task()
        assert task is not None
        runner = TurnRunner(agent, session, "hello", cancel=task.cancel)
        async for event in runner.events():
            if event.event_type is AgentEventType.TOOL_CALL_START:
                # The tool-call delta is still part of the model stream.
                assert agent.tool_active is False
                runner.request_stop()

    with pytest.raises(asyncio.CancelledError):
        await consume()

    assert runner is not None and runner.stopped is True
    assert client.closed.is_set()
    assert tool.calls == []
    assert agent.tool_active is False


async def test_cancelled_stream_keeps_partial_assistant_text(
    tmp_path: Path,
) -> None:
    class BlockingClient:
        def __init__(self) -> None:
            self.started = asyncio.Event()
            self.closed = asyncio.Event()

        async def generate_stream(
            self,
            messages: Sequence[Message],
            tools: Sequence[object] | None = None,
            system_instruction: str | None = None,
        ) -> AsyncIterator[StreamEvent]:
            del messages, tools, system_instruction
            yield StreamEvent("text_delta", data="partial")
            self.started.set()
            try:
                await asyncio.Event().wait()
            finally:
                self.closed.set()

    settings = Settings(_env_file=None, allowed_roots=[tmp_path])
    client = BlockingClient()
    agent = Agent(
        client,  # type: ignore[arg-type]
        ToolRegistry(),
        ApprovalManager(),
        ContextManager(50_000),
        ContextWindowTracker(50_000),
        settings,
        SYSTEM_PROMPT,
    )
    session = Session(model="gemini-2.5-flash")

    async def consume() -> None:
        async for _event in agent.run(session, "hello"):
            pass

    task = asyncio.create_task(consume())
    await client.started.wait()
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task

    assert client.closed.is_set()
    assert [message.role for message in session.messages] == ["user", "assistant"]
    assert session.messages[1].content == "partial"


def test_interrupted_tool_turn_gets_an_assistant_marker() -> None:
    call = ToolCallRequest(id="call_1", name="fake_tool", arguments={})
    session = Session(model="gemini-2.5-flash")
    session.add_user_message("hello")
    session.add_assistant_message(tool_calls=(call,))
    session.add_tool_result("call_1", ToolResult(success=True, output="ok"))

    Agent._record_interrupted_turn(session, [], True)

    assert session.last_message() is not None
    assert session.last_message().content == "[generation stopped]"
