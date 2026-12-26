"""Tests for the shared, UI-neutral session controller."""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from pathlib import Path

import pytest

from gemini_cli.auth import AuthenticationError
from gemini_cli.cli.session_controller import (
    ChoicePrompt,
    SessionController,
    persist_env_choice,
)
from gemini_cli.cli.session_options import MenuOption
from gemini_cli.cli.slash_commands import (
    ResolvedCommand,
    parse_slash_command,
    resolve_command,
)
from gemini_cli.config import Settings
from gemini_cli.core.context_tracker import ContextWindowStatus
from gemini_cli.core.session import Session
from gemini_cli.core.streaming import AgentEvent
from gemini_cli.llm import LLMError


class FakeContext:
    def __init__(self) -> None:
        self.reset_calls = 0

    def reset(self) -> None:
        self.reset_calls += 1

    def status(self) -> ContextWindowStatus:
        return ContextWindowStatus(
            used_tokens=130_000,
            window_tokens=1_048_576,
            budget_tokens=1_040_384,
            reserved_output_tokens=8_192,
            percentage=12.5,
            remaining_tokens=910_384,
        )


class FakeAgent:
    def __init__(self, events: Sequence[AgentEvent] = ()) -> None:
        self.events = list(events)
        self.refreshes = 0

    def refresh_context(self, session: Session) -> None:
        del session
        self.refreshes += 1

    async def run(
        self,
        session: Session,
        user_message: str,
    ) -> AsyncIterator[AgentEvent]:
        del session, user_message
        for event in self.events:
            yield event


class FakeClient:
    def __init__(self) -> None:
        self.discoveries = 0
        self.error: Exception | None = None

    async def list_available_models(self) -> list[str]:
        self.discoveries += 1
        if self.error is not None:
            raise self.error
        return ["gemini-4-argon"]


class FakeRuntime:
    def __init__(
        self,
        *,
        model: str = "gemini-3.8-flash",
        role: str = "basic",
        thinking: str = "auto",
    ) -> None:
        self.settings = Settings(
            _env_file=None,
            model=model,
            role=role,
            thinking_level=thinking,
        )
        self.client = FakeClient()
        self.agent = FakeAgent()
        self.context_window = FakeContext()
        self.closed = False

    async def close(self) -> None:
        self.closed = True


class RecordingChooser:
    def __init__(self, selections: Sequence[MenuOption | None]) -> None:
        self._selections = iter(selections)
        self.prompts: list[ChoicePrompt] = []

    async def choose(self, prompt: ChoicePrompt) -> MenuOption | None:
        self.prompts.append(prompt)
        return next(self._selections)


@pytest.fixture(autouse=True)
def _isolate_project_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)


async def test_failed_rebuild_keeps_the_old_runtime_and_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = FakeRuntime()
    controller = SessionController(runtime)  # type: ignore[arg-type]

    async def failing_build(*_args: object, **_kwargs: object) -> None:
        raise AuthenticationError("no credentials")

    monkeypatch.setattr(
        "gemini_cli.cli.session_controller.build_runtime",
        failing_build,
    )

    result = await controller.set_role("code")

    assert result.messages == ("Error: no credentials",)
    assert result.runtime_changed is False
    assert controller.runtime is runtime
    assert controller.session.role == "basic"
    assert runtime.closed is False


async def test_successful_rebuild_updates_session_and_closes_old_runtime(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = FakeRuntime()
    replacement = FakeRuntime(role="code")
    saved: list[tuple[str, str]] = []
    controller = SessionController(runtime)  # type: ignore[arg-type]

    async def fake_build(*_args: object, **_kwargs: object) -> FakeRuntime:
        return replacement

    def fake_set_env(_path: Path, key: str, value: str) -> None:
        saved.append((key, value))

    monkeypatch.setattr(
        "gemini_cli.cli.session_controller.build_runtime",
        fake_build,
    )
    monkeypatch.setattr(
        "gemini_cli.cli.session_controller.set_env_value",
        fake_set_env,
    )

    result = await controller.set_role("code")

    assert result.runtime_changed is True
    assert controller.runtime is replacement
    assert controller.session.role == "code"
    assert runtime.closed is True
    assert replacement.closed is False
    assert saved == [("GEMINI_ROLE", "code")]
    assert "Role: code" in result.messages
    assert any("Saved GEMINI_ROLE" in message for message in result.messages)


async def test_close_releases_the_current_replacement_runtime(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = FakeRuntime()
    replacement = FakeRuntime(role="code")
    controller = SessionController(original)  # type: ignore[arg-type]

    async def fake_build(*_args: object, **_kwargs: object) -> FakeRuntime:
        return replacement

    monkeypatch.setattr(
        "gemini_cli.cli.session_controller.build_runtime",
        fake_build,
    )
    monkeypatch.setattr(
        "gemini_cli.cli.session_controller.set_env_value",
        lambda _path, _key, _value: None,
    )
    await controller.set_role("code")

    await controller.close()

    assert original.closed is True
    assert replacement.closed is True


async def test_current_custom_model_selection_is_an_unchanged_noop() -> None:
    controller = SessionController(  # type: ignore[arg-type]
        FakeRuntime(model="my-custom-model")
    )

    result = await controller.set_model("my-custom-model")

    assert result.messages == ("Model unchanged.",)
    assert result.runtime_changed is False


async def test_cancelled_choice_does_not_change_the_role() -> None:
    controller = SessionController(FakeRuntime())  # type: ignore[arg-type]
    chooser = RecordingChooser([None])

    result = await controller.choose_role(chooser)

    assert result.messages == ()
    assert controller.session.role == "basic"
    assert chooser.prompts[0].title == "Roles:"
    assert {option.value for option in chooser.prompts[0].options} >= {
        "basic",
        "code",
    }


async def test_discovery_failure_is_non_fatal_and_still_offers_models(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = FakeRuntime()
    runtime.client.error = LLMError("endpoint unavailable")
    controller = SessionController(runtime)  # type: ignore[arg-type]
    chooser = RecordingChooser([None])

    result = await controller.choose_model(chooser)

    assert any("Could not discover models" in item for item in result.messages)
    assert runtime.client.discoveries == 1
    assert len(chooser.prompts) == 1
    assert any(
        option.value == "gemini-3.8-flash" for option in chooser.prompts[0].options
    )


async def test_clear_starts_a_new_session_and_resets_context() -> None:
    runtime = FakeRuntime()
    controller = SessionController(runtime)  # type: ignore[arg-type]
    original = controller.session

    result = controller.clear()

    assert result.session_cleared is True
    assert controller.session is not original
    assert runtime.context_window.reset_calls == 1
    assert result.messages == ("Conversation cleared.",)


async def test_context_refreshes_before_returning_status() -> None:
    runtime = FakeRuntime()
    controller = SessionController(runtime)  # type: ignore[arg-type]

    result = controller.context()

    assert result.context_status is not None
    assert result.context_status.percentage == 12.5
    assert runtime.agent.refreshes == 1


def test_toggle_stats_updates_runtime_and_persists_each_change(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = FakeRuntime()
    controller = SessionController(runtime)  # type: ignore[arg-type]
    saved: list[tuple[str, str]] = []
    monkeypatch.delenv("GEMINI_STATS_ENABLED", raising=False)
    monkeypatch.setattr(
        "gemini_cli.cli.session_controller.set_env_value",
        lambda _path, key, value: saved.append((key, value)),
    )

    disabled = controller.toggle_stats()
    assert disabled.stats_enabled is False
    assert runtime.settings.stats_enabled is False
    assert disabled.messages[0] == "Stats: off"
    assert any("Saved GEMINI_STATS_ENABLED" in item for item in disabled.messages)
    assert saved == [("GEMINI_STATS_ENABLED", "false")]

    enabled = controller.toggle_stats()
    assert enabled.stats_enabled is True
    assert runtime.settings.stats_enabled is True
    assert enabled.messages[0] == "Stats: on"
    assert saved[-1] == ("GEMINI_STATS_ENABLED", "true")


async def test_line_stats_execution_is_read_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = FakeRuntime()
    controller = SessionController(runtime)  # type: ignore[arg-type]
    saved: list[tuple[str, str]] = []
    monkeypatch.setattr(
        "gemini_cli.cli.session_controller.set_env_value",
        lambda _path, key, value: saved.append((key, value)),
    )
    command = parse_slash_command("/stats")
    assert command is not None
    resolution = resolve_command(command, fullscreen=False)
    assert isinstance(resolution, ResolvedCommand)

    result = await controller.execute(resolution, fullscreen=False)

    assert result.messages == ()
    assert result.stats_enabled is None
    assert runtime.settings.stats_enabled is True
    assert saved == []


async def test_persist_env_choice_reports_failures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def failing_set_env(_path: Path, _key: str, _value: str) -> None:
        raise OSError("read-only")

    monkeypatch.setattr(
        "gemini_cli.cli.session_controller.set_env_value",
        failing_set_env,
    )

    messages = persist_env_choice("GEMINI_MODEL", "gemini-4-argon")

    assert messages == (
        f"Could not save GEMINI_MODEL to {Path.cwd() / '.env'}: read-only",
    )
