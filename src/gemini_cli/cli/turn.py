"""Shared lifecycle policy for one agent turn.

The runner owns the model-wait state and decides when a user stop request
cancels the running task. Presentation layers still choose how to render
events and how the user triggers a stop.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable
from enum import StrEnum
from typing import Protocol

from gemini_cli.cli.waiting import ModelWaitTracker
from gemini_cli.core.session import Session
from gemini_cli.core.streaming import AgentEvent, AgentEventType


class TurnPhase(StrEnum):
    """What the agent is currently doing inside a turn."""

    MODEL = "model"
    TOOL = "tool"


class TurnSource(Protocol):
    """Minimal agent surface consumed by :class:`TurnRunner`."""

    def run(
        self,
        session: Session,
        user_message: str,
    ) -> AsyncIterator[AgentEvent]:
        """Yield events for one user turn."""
        ...


class TurnRunner:
    """Drive one agent turn and coordinate a graceful user stop.

    ``cancel`` interrupts the task that hosts this runner. Cancelling during a
    model request takes effect immediately. Cancelling while tools are running
    is deferred until the current tool batch has produced its final event.
    """

    def __init__(
        self,
        agent: TurnSource,
        session: Session,
        message: str,
        *,
        cancel: Callable[[], None] | None = None,
    ) -> None:
        self._agent = agent
        self._session = session
        self._message = message
        self._cancel = cancel
        self._tracker = ModelWaitTracker()
        self._phase = TurnPhase.MODEL
        self._stop_requested = False
        self._stopped = False
        self._finished = False
        self._cancel_sent = False
        self._switch_to_model_after_event = False

    @property
    def phase(self) -> TurnPhase:
        """Return whether the model or a tool batch is active."""
        return self._phase

    @property
    def waiting(self) -> bool:
        """Return whether a model request is currently awaited."""
        return self._tracker.waiting and not self._stop_requested

    @property
    def tools_active(self) -> bool:
        """Whether actual tool execution, not a model tool-call delta, is active."""
        active = getattr(self._agent, "tool_active", None)
        if active is None:
            # Test doubles that only emit event streams can still model the
            # execution phase explicitly through their events.
            return self._phase is TurnPhase.TOOL
        return bool(active)

    @property
    def stop_requested(self) -> bool:
        """Return whether the user asked to stop this turn."""
        return self._stop_requested

    @property
    def stopped(self) -> bool:
        """Return whether this turn ended because of a user stop."""
        return self._stopped

    def request_stop(self) -> None:
        """Request a graceful stop at the next safe boundary."""
        if self._stop_requested or self._finished:
            return
        self._stop_requested = True
        if not self.tools_active:
            self._send_cancel()

    async def events(self) -> AsyncIterator[AgentEvent]:
        """Yield agent events while enforcing the shared stop policy."""
        try:
            async for event in self._agent.run(self._session, self._message):
                if event.event_type is AgentEventType.TOOL_CALL_START:
                    self._phase = TurnPhase.TOOL
                waiting = self._tracker.on_event(event.event_type)
                if (
                    self._phase is TurnPhase.TOOL
                    and event.event_type is AgentEventType.TOOL_CALL_END
                    and waiting
                ):
                    # Expose the completed batch before switching back to a
                    # model wait; cancellation happens when iteration resumes.
                    self._switch_to_model_after_event = True
                if event.event_type is AgentEventType.DONE:
                    self._finished = True

                yield event

                if self._switch_to_model_after_event and waiting:
                    self._switch_to_model_after_event = False
                    self._phase = TurnPhase.MODEL
                    if self._stop_requested:
                        self._send_cancel()
                if event.event_type is AgentEventType.DONE:
                    break
        except asyncio.CancelledError:
            self._stopped = self._stop_requested
            raise
        finally:
            self._finished = True

    def _send_cancel(self) -> None:
        if self._cancel_sent:
            return
        self._cancel_sent = True
        if self._cancel is not None:
            self._cancel()


__all__ = ["TurnPhase", "TurnRunner", "TurnSource"]
