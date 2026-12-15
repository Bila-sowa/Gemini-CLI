"""Focused tests for the shared agent-turn lifecycle."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Sequence

import pytest

from gemini_cli.cli.turn import TurnRunner
from gemini_cli.core.session import Session
from gemini_cli.core.streaming import AgentEvent, AgentEventType


class GatedAgent:
    def __init__(self, steps: Sequence[AgentEvent | asyncio.Event]) -> None:
        self.steps = list(steps)

    async def run(
        self,
        session: Session,
        user_message: str,
    ) -> AsyncIterator[AgentEvent]:
        del session, user_message
        for step in self.steps:
            if isinstance(step, asyncio.Event):
                await step.wait()
            else:
                yield step


async def test_stop_during_tool_batch_finishes_every_tool_event() -> None:
    release_tools = asyncio.Event()
    next_model = asyncio.Event()
    agent = GatedAgent(
        [
            AgentEvent(AgentEventType.TOOL_CALL_START),
            AgentEvent(AgentEventType.TOOL_CALL_START),
            release_tools,
            AgentEvent(AgentEventType.TOOL_CALL_END),
            AgentEvent(AgentEventType.TOOL_CALL_END),
            next_model,
            AgentEvent(AgentEventType.TEXT_CHUNK, "must not run"),
            AgentEvent(AgentEventType.DONE),
        ]
    )
    task = asyncio.current_task()
    assert task is not None
    runner = TurnRunner(agent, Session(), "hello", cancel=task.cancel)
    seen: list[AgentEventType] = []

    with pytest.raises(asyncio.CancelledError):
        async for event in runner.events():
            seen.append(event.event_type)
            if seen == [
                AgentEventType.TOOL_CALL_START,
                AgentEventType.TOOL_CALL_START,
            ]:
                runner.request_stop()
                release_tools.set()

    assert seen == [
        AgentEventType.TOOL_CALL_START,
        AgentEventType.TOOL_CALL_START,
        AgentEventType.TOOL_CALL_END,
        AgentEventType.TOOL_CALL_END,
    ]
    assert runner.stopped is True
    assert next_model.is_set() is False
