"""Plain line-oriented interface for ``--no-tui``, pipes, and CI.

The line interface shares command execution and turn-control policy with the
full-screen app. It differs only in presentation: numbered text prompts and a
Rich waiting spinner. Thinking and tool activity stay in the full-screen UI.
"""

from __future__ import annotations

import asyncio
import signal
import sys
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass

from gemini_cli import __version__
from gemini_cli.auth.credentials_store import delete_api_key
from gemini_cli.cli.notices import thinking_unavailable_notice
from gemini_cli.cli.runtime import CliRuntime, build_runtime
from gemini_cli.cli.session_controller import (
    ChoicePrompt,
    ChoiceProvider,
    SessionController,
)
from gemini_cli.cli.session_options import (
    AUTH_OPTIONS,
    MenuOption,
    auth_overview,
    compact_tokens,
    discovery_summary,
    model_options,
    provider_label,
    render_context_summary,
    render_stats_summary,
    role_options,
    theme_options,
    thinking_options,
)
from gemini_cli.cli.slash_commands import (
    SLASH_COMMANDS,
    CommandAction,
    CommandProblem,
    ResolvedCommand,
    SlashCommand,
    format_command_problem,
    format_unexpected_argument,
    parse_slash_command,
    render_help,
    resolve_command,
)
from gemini_cli.cli.turn import TurnRunner
from gemini_cli.cli.waiting import RichWaitIndicator
from gemini_cli.config.env_file import set_env_value
from gemini_cli.core.session import Session
from gemini_cli.core.streaming import AgentEventType
from gemini_cli.llm import thinking_display
from gemini_cli.sandbox.approval import ApprovalDecision

# Legacy line-mode convenience: the TUI is slash-only, but the plain fallback
# keeps accepting bare ``exit`` and ``quit`` from earlier releases.
_BARE_EXIT_COMMANDS = frozenset({"exit", "quit"})


@dataclass(frozen=True)
class ReplOutcome:
    """Result of handling one slash command in line mode.

    Retained as a compatibility surface for callers that imported it; the line
    interface now uses :class:`~gemini_cli.cli.session_controller.CommandResult`.
    """

    session: Session
    exit_requested: bool = False
    model: str | None = None
    role: str | None = None
    thinking: str | None = None


class ConsoleApprovalCallback:
    """Ask the user to confirm a sensitive tool call.

    Any input error is treated as a denial so an approval prompt can never
    fail open.
    """

    def __init__(
        self,
        *,
        input_func: Callable[[str], str] | None = None,
    ) -> None:
        self._input = input_func if input_func is not None else input
        self._input_active = False

    @property
    def input_active(self) -> bool:
        """Return whether the console is blocked on an approval answer."""
        return self._input_active

    async def request_approval(
        self,
        action_description: str,
        risk_level: str,
        details: str,
    ) -> ApprovalDecision:
        print(f"\nApproval required ({risk_level}): {action_description}")
        print(f"  {details}")
        self._input_active = True
        try:
            try:
                answer = self._input("Approve? [y/N]: ").strip().lower()
            except (EOFError, KeyboardInterrupt):
                return ApprovalDecision.DENIED
        finally:
            self._input_active = False
        if answer in {"y", "yes"}:
            return ApprovalDecision.APPROVED
        return ApprovalDecision.DENIED


class TextChoiceProvider(ChoiceProvider):
    """Render a choice as a numbered list and read a line from the terminal."""

    def __init__(
        self,
        *,
        input_func: Callable[[str], str],
        output: Callable[[str], None],
    ) -> None:
        self._input = input_func
        self._write = output

    async def choose(self, prompt: ChoicePrompt) -> MenuOption | None:
        self._write(f"{prompt.title}\n")
        for index, option in enumerate(prompt.options, start=1):
            description = f" - {option.description}" if option.description else ""
            self._write(f"  {index}. {option.label}{description}\n")
        while True:
            try:
                raw = self._input("Select a number or name (empty to cancel): ")
            except (EOFError, KeyboardInterrupt):
                self._write("\n")
                return None
            answer = raw.strip()
            if not answer:
                return None
            if answer.isdigit():
                index = int(answer)
                if 1 <= index <= len(prompt.options):
                    return prompt.options[index - 1]
            folded = answer.casefold()
            for option in prompt.options:
                if folded in {option.value.casefold(), option.label.casefold()}:
                    return option
            self._write("Enter a number or name from the list.\n")


class _LineTurnRenderer:
    """Render neutral agent events without the full-screen widgets."""

    def __init__(
        self,
        write: Callable[[str], None],
        error_write: Callable[[str], None] | None = None,
    ) -> None:
        self._write = write
        self._error_write = error_write or write

    def text(self, chunk: str) -> None:
        if chunk:
            self._write(chunk)

    def error(self, message: str) -> None:
        self._error_write(f"\nError: {message}\n")

    def done(self) -> None:
        self._write("\n")

    def stopped(self) -> None:
        self._write("\nGeneration stopped.\n")


@contextmanager
def _sigint_requests_stop(
    runner: TurnRunner,
    approval_callback: ConsoleApprovalCallback | None = None,
) -> Iterator[None]:
    """Translate Ctrl+C during a turn into a graceful stop request.

    When a synchronous approval prompt is active, the callback must also see
    ``KeyboardInterrupt`` so it can release the terminal read and deny safely.
    """
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    try:
        loop = asyncio.get_running_loop()
        previous = signal.getsignal(signal.SIGINT)
    except (ValueError, OSError):
        yield
        return

    def handle_sigint(_signum: int, _frame: object) -> None:
        loop.call_soon_threadsafe(runner.request_stop)
        if approval_callback is not None and approval_callback.input_active:
            raise KeyboardInterrupt

    try:
        signal.signal(signal.SIGINT, handle_sigint)
    except (ValueError, OSError):
        yield
        return
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, previous)


async def run_repl(
    runtime: CliRuntime,
    *,
    input_func: Callable[[str], str] | None = None,
    output: Callable[[str], None] | None = None,
    error_output: Callable[[str], None] | None = None,
    approval_callback: ConsoleApprovalCallback | None = None,
    interactive: bool | None = None,
) -> None:
    """Run the plain line interface until the user exits or input ends."""
    read = input_func if input_func is not None else input
    write = output if output is not None else _echo
    callbacks_injected = input_func is not None or output is not None
    is_interactive = (
        interactive
        if interactive is not None
        else (not callbacks_injected and sys.stdin.isatty() and sys.stdout.isatty())
    )
    diagnostic_write = error_output
    if diagnostic_write is None:
        diagnostic_write = (
            write if is_interactive or output is not None else _echo_stderr
        )

    approval = approval_callback if is_interactive else None
    if approval is None and is_interactive:
        approval = ConsoleApprovalCallback(input_func=read)
    controller = SessionController(
        runtime,
        approval_callback=approval,
    )
    settings = controller.runtime.settings
    if settings.stats_enabled:
        write(f"{_stats_summary(controller)}\n\n")
    _write_notice(
        thinking_unavailable_notice(settings.model, settings.thinking_level),
        diagnostic_write,
    )
    chooser: ChoiceProvider | None = (
        TextChoiceProvider(input_func=read, output=write) if is_interactive else None
    )

    try:
        while True:
            try:
                line = read("> ")
            except (EOFError, KeyboardInterrupt):
                write("\n")
                return

            message = line.strip()
            if not message:
                continue
            if message.casefold() in _BARE_EXIT_COMMANDS:
                return

            command = parse_slash_command(message)
            if command is not None:
                resolution = resolve_command(command, fullscreen=False)
                exited = await _handle_slash(
                    resolution,
                    controller,
                    chooser,
                    write,
                )
                if exited:
                    return
                continue

            write(f"User: {message}\n")
            await _run_turn(
                controller.runtime,
                controller.session,
                message,
                write,
                show_indicator=output is None,
                error_output=diagnostic_write,
                approval_callback=approval,
            )
    finally:
        await controller.close()


async def _handle_slash(
    resolution: ResolvedCommand | CommandProblem,
    controller: SessionController,
    chooser: ChoiceProvider | None,
    write: Callable[[str], None],
) -> bool:
    """Handle one resolved command and report whether the REPL should exit."""
    if isinstance(resolution, CommandProblem):
        write(f"{format_command_problem(resolution)}\n")
        return False

    spec = resolution.spec
    unexpected = format_unexpected_argument(spec, resolution.argument)
    if unexpected is not None:
        write(f"{unexpected}\n")
        return False

    result = await controller.execute(
        resolution,
        chooser=chooser,
        fullscreen=False,
    )
    for message in result.messages:
        write(f"{message}\n")
    if result.context_status is not None:
        write(
            render_context_summary(
                result.context_status,
                controller.runtime.settings.model,
            )
            + "\n"
        )
    if spec.action is CommandAction.STATS:
        write(f"{_stats_summary(controller)}\n")
    return result.exit_requested


def _stats_summary(controller: SessionController) -> str:
    """Render current session statistics with freshly observed context usage."""
    controller.runtime.agent.refresh_context(controller.session)
    settings = controller.runtime.settings
    return render_stats_summary(
        version=__version__,
        model=settings.model,
        role=settings.role,
        thinking=thinking_display(settings.model, settings.thinking_level),
        context=controller.runtime.context_window.status(),
        input_tokens=controller.session.total_input_tokens,
        output_tokens=controller.session.total_output_tokens,
        message_count=len(controller.session.messages),
    )


async def _run_turn(
    runtime: CliRuntime,
    session: Session,
    message: str,
    write: Callable[[str], None],
    *,
    show_indicator: bool,
    error_output: Callable[[str], None] | None = None,
    approval_callback: ConsoleApprovalCallback | None = None,
) -> None:
    task = asyncio.current_task()

    def cancel_turn() -> None:
        if task is not None:
            task.cancel()

    runner = TurnRunner(
        runtime.agent,
        session,
        message,
        cancel=cancel_turn,
    )
    renderer = _LineTurnRenderer(write, error_output)
    indicator = RichWaitIndicator(enabled=None if show_indicator else False)
    indicator.set_waiting(True)
    stopped = False
    try:
        with _sigint_requests_stop(runner, approval_callback):
            try:
                async for event in runner.events():
                    indicator.set_waiting(False)
                    if event.event_type is AgentEventType.TEXT_CHUNK:
                        renderer.text(str(event.data))
                    elif event.event_type is AgentEventType.ERROR:
                        renderer.error(str(event.data))
                    elif event.event_type is AgentEventType.DONE:
                        renderer.done()

                    if runner.waiting:
                        indicator.set_waiting(True)
            except asyncio.CancelledError:
                if not (runner.stopped or runner.stop_requested):
                    raise
                stopped = True
                renderer.stopped()
    finally:
        indicator.close()
    if stopped:
        return


def _write_notice(
    notice: str | None,
    write: Callable[[str], None],
) -> None:
    if notice is not None:
        write(f"{notice}\n")


def _echo(text: str) -> None:
    print(text, end="", flush=True)


def _echo_stderr(text: str) -> None:
    print(text, end="", file=sys.stderr, flush=True)


__all__ = [
    "AUTH_OPTIONS",
    "SLASH_COMMANDS",
    "ConsoleApprovalCallback",
    "MenuOption",
    "ReplOutcome",
    "SlashCommand",
    "TextChoiceProvider",
    "auth_overview",
    "build_runtime",
    "compact_tokens",
    "delete_api_key",
    "discovery_summary",
    "model_options",
    "parse_slash_command",
    "provider_label",
    "render_context_summary",
    "render_help",
    "render_stats_summary",
    "role_options",
    "run_repl",
    "set_env_value",
    "theme_options",
    "thinking_options",
]
