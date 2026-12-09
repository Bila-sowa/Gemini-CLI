"""One-shot execution command."""

from __future__ import annotations

import asyncio

import typer

from gemini_cli.auth import AuthenticationError, CredentialStoreError
from gemini_cli.cli.command_arguments import (
    CommandArgumentError,
    parse_thinking_argument,
)
from gemini_cli.cli.notices import role_weights_notice
from gemini_cli.cli.runtime import build_runtime
from gemini_cli.cli.waiting import ModelWaitTracker, RichWaitIndicator
from gemini_cli.config import Settings
from gemini_cli.config.defaults import AUTO_THINKING_LEVEL
from gemini_cli.core.session import Session
from gemini_cli.core.streaming import AgentEventType
from gemini_cli.llm import supports_thinking_level

_ERROR_COLOR = typer.colors.RED


def run(
    prompt: str = typer.Argument(..., help="The task to execute."),
    model: str | None = typer.Option(
        None,
        "--model",
        help="Override the configured model.",
    ),
    role: str | None = typer.Option(
        None,
        "--role",
        help="Set the assistant role.",
    ),
    thinking: str | None = typer.Option(
        None,
        "--thinking",
        help="Set the thinking level (auto, minimal, low, medium, high).",
    ),
) -> None:
    """Execute a single prompt and print the result."""
    try:
        thinking_level = parse_thinking_argument(thinking) if thinking else None
    except CommandArgumentError as exc:
        typer.secho(f"Error: {exc}", fg=_ERROR_COLOR, err=True)
        raise typer.Exit(code=1) from exc

    try:
        exit_code = asyncio.run(_run(prompt, model, role, thinking_level))
    except KeyboardInterrupt:
        raise typer.Exit(code=130) from None
    except (AuthenticationError, CredentialStoreError) as exc:
        typer.secho(f"Error: {exc}", fg=_ERROR_COLOR, err=True)
        raise typer.Exit(code=1) from exc

    if exit_code != 0:
        raise typer.Exit(code=exit_code)


def _warn_if_role_weights_inactive(role: str, model: str) -> None:
    """Report role weights that the active model ignores or discourages."""
    notice = role_weights_notice(role, model)
    if notice is not None:
        typer.secho(f"Warning: {notice}", fg=typer.colors.YELLOW, err=True)


def _warn_if_thinking_unavailable(model: str, level: str) -> None:
    """Report a thinking setting that the active model cannot honor."""
    if level == AUTO_THINKING_LEVEL or supports_thinking_level(model, level):
        return
    if supports_thinking_level(model):
        message = (
            f"Warning: model {model} does not support thinking level '{level}'; "
            "the setting has no effect."
        )
    else:
        message = (
            f"Warning: model {model} does not support thinking levels; "
            "the setting has no effect."
        )
    typer.secho(message, fg=typer.colors.YELLOW, err=True)


async def _run(
    prompt: str,
    model: str | None,
    role: str | None,
    thinking: str | None = None,
) -> int:
    settings = Settings()
    runtime = await build_runtime(
        settings,
        model=model,
        role=role,
        thinking=thinking,
        # No callback: non-interactive runs are fail-closed.
        approval_callback=None,
    )
    _warn_if_thinking_unavailable(
        runtime.settings.model,
        runtime.settings.thinking_level,
    )
    _warn_if_role_weights_inactive(
        runtime.settings.role,
        runtime.settings.model,
    )
    try:
        session = Session(
            model=runtime.settings.model,
            role=runtime.settings.role,
        )
        failed = False
        indicator = RichWaitIndicator()
        tracker = ModelWaitTracker()
        indicator.set_waiting(True)

        try:
            async for event in runtime.agent.run(session, prompt):
                # Clear the spinner before writing anything so streamed text is
                # never interleaved with terminal animation.
                indicator.set_waiting(False)
                if event.event_type is AgentEventType.TEXT_CHUNK:
                    typer.echo(str(event.data), nl=False)
                elif event.event_type is AgentEventType.ERROR:
                    typer.secho(
                        f"\nError: {event.data}",
                        fg=_ERROR_COLOR,
                        err=True,
                    )
                    failed = True
                elif event.event_type is AgentEventType.DONE:
                    typer.echo()

                if tracker.on_event(event.event_type):
                    indicator.set_waiting(True)
        finally:
            indicator.close()

        return 1 if failed else 0
    finally:
        await runtime.close()


__all__ = ["run"]
