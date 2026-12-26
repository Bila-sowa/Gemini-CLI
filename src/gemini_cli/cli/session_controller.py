"""UI-neutral session operations shared by the TUI and line interface.

The controller owns the active runtime and conversation, validates command
arguments, rebuilds runtimes, persists interactive choices, and asks an
injected chooser when a command needs a selection. It never renders output or
reads input directly.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from gemini_cli.auth import AuthenticationError, CredentialStoreError
from gemini_cli.auth.credentials_store import delete_api_key
from gemini_cli.cli.command_arguments import (
    CommandArgumentError,
    parse_model_argument,
    parse_role_argument,
    parse_thinking_argument,
)
from gemini_cli.cli.notices import thinking_unavailable_notice
from gemini_cli.cli.runtime import CliRuntime, build_runtime
from gemini_cli.cli.session_options import (
    AUTH_DETAILS,
    AUTH_OPTIONS,
    MenuOption,
    auth_overview,
    discovery_summary,
    model_options,
    provider_label,
    role_options,
    thinking_options,
)
from gemini_cli.cli.slash_commands import (
    CommandAction,
    CommandProblem,
    ResolvedCommand,
    format_command_problem,
    render_command_help,
    render_help,
    resolve_command_name,
)
from gemini_cli.config.env_file import EnvFileError, set_env_value
from gemini_cli.core.context_tracker import ContextWindowStatus
from gemini_cli.core.session import Session
from gemini_cli.llm import (
    LLMError,
    UnknownModelError,
    is_model_supported,
    thinking_display,
)
from gemini_cli.llm.prompts import PromptError
from gemini_cli.sandbox.approval import ApprovalCallback


@dataclass(frozen=True, slots=True)
class ChoicePrompt:
    """A request for one option from the active interface."""

    title: str
    options: tuple[MenuOption, ...]


class ChoiceProvider(Protocol):
    """Interface-specific mechanism for choosing an option."""

    async def choose(self, prompt: ChoicePrompt) -> MenuOption | None:
        """Return the selected option, or ``None`` when cancelled."""
        ...


@dataclass(frozen=True, slots=True)
class CommandResult:
    """Structured outcome rendered by the calling interface."""

    messages: tuple[str, ...] = ()
    runtime_changed: bool = False
    session_cleared: bool = False
    context_status: ContextWindowStatus | None = None
    stats_enabled: bool | None = None
    exit_requested: bool = False
    handled: bool = True


def persist_env_choice(key: str, value: str) -> tuple[str, ...]:
    """Store one setting in the project ``.env`` and describe the outcome."""
    path = Path.cwd() / ".env"
    try:
        set_env_value(path, key, value)
    except (EnvFileError, OSError) as exc:
        return (f"Could not save {key} to {path}: {exc}",)

    messages = [f"Saved {key} to {path} for future sessions."]
    if os.environ.get(key):
        messages.append(
            f"{key} is also set in the environment; that value takes precedence."
        )
    return tuple(messages)


def _combine(
    prefix: tuple[str, ...],
    result: CommandResult,
) -> CommandResult:
    return CommandResult(
        messages=(*prefix, *result.messages),
        runtime_changed=result.runtime_changed,
        session_cleared=result.session_cleared,
        context_status=result.context_status,
        stats_enabled=result.stats_enabled,
        exit_requested=result.exit_requested,
        handled=result.handled,
    )


class SessionController:
    """Perform session-level commands independently of the presentation."""

    def __init__(
        self,
        runtime: CliRuntime,
        *,
        session: Session | None = None,
        approval_callback: ApprovalCallback | None = None,
    ) -> None:
        self.runtime = runtime
        self.session = session or Session(
            model=runtime.settings.model,
            role=runtime.settings.role,
        )
        self._approval_callback = approval_callback

    async def close(self) -> None:
        """Close whichever runtime is active when the interface exits."""
        await self.runtime.close()

    async def execute(
        self,
        resolution: ResolvedCommand,
        *,
        chooser: ChoiceProvider | None = None,
        fullscreen: bool = True,
    ) -> CommandResult:
        """Execute one resolved command and return its structured outcome."""
        action = resolution.spec.action
        argument = resolution.argument
        match action:
            case CommandAction.HELP:
                return CommandResult(messages=self._help(argument, fullscreen))
            case CommandAction.EXIT:
                return CommandResult(exit_requested=True)
            case CommandAction.CLEAR:
                return self.clear()
            case CommandAction.RESET:
                return self.reset()
            case CommandAction.MODEL:
                if argument:
                    return await self.set_model(argument)
                return await self.choose_model(chooser)
            case CommandAction.ROLE:
                if argument:
                    return await self.set_role(argument)
                return await self.choose_role(chooser)
            case CommandAction.THINKING:
                if argument:
                    return await self.set_thinking(argument)
                return await self.choose_thinking(chooser)
            case CommandAction.AUTH:
                return await self.auth(chooser)
            case CommandAction.CONTEXT:
                return self.context()
            case CommandAction.STATS:
                if fullscreen:
                    return self.toggle_stats()
                return CommandResult()
            case CommandAction.THEME:
                # Theme application belongs to the full-screen presentation.
                return CommandResult(handled=False)
        return CommandResult()

    def _help(self, argument: str, fullscreen: bool) -> tuple[str, ...]:
        if argument:
            resolution = resolve_command_name(argument, fullscreen=fullscreen)
            if isinstance(resolution, CommandProblem):
                return (format_command_problem(resolution),)
            return (render_command_help(resolution.spec).rstrip(),)
        return (render_help(fullscreen=fullscreen).rstrip(),)

    def clear(self) -> CommandResult:
        """Start a fresh conversation while keeping the active runtime."""
        self.session = Session(
            model=self.runtime.settings.model,
            role=self.runtime.settings.role,
        )
        self.runtime.context_window.reset()
        return CommandResult(
            messages=("Conversation cleared.",),
            session_cleared=True,
        )

    def reset(self) -> CommandResult:
        """Remove the stored API key."""
        try:
            delete_api_key()
        except CredentialStoreError as exc:
            return CommandResult(messages=(f"Error: {exc}",))
        return CommandResult(
            messages=("Stored API key removed. Run 'gemini-cli-py login' again.",)
        )

    def context(self) -> CommandResult:
        """Refresh and return the active session's context-window status."""
        self.runtime.agent.refresh_context(self.session)
        return CommandResult(
            context_status=self.runtime.context_window.status(),
        )

    def toggle_stats(self) -> CommandResult:
        """Toggle statistics display and persist the choice for future sessions."""
        enabled = not self.runtime.settings.stats_enabled
        self.runtime.settings.stats_enabled = enabled
        messages = [f"Stats: {'on' if enabled else 'off'}"]
        messages.extend(
            persist_env_choice(
                "GEMINI_STATS_ENABLED",
                "true" if enabled else "false",
            )
        )
        return CommandResult(
            messages=tuple(messages),
            stats_enabled=enabled,
        )

    async def auth(
        self,
        chooser: ChoiceProvider | None,
    ) -> CommandResult:
        """Describe authentication methods, optionally through a selector."""
        if chooser is None:
            return CommandResult(messages=auth_overview())
        selected = await chooser.choose(
            ChoicePrompt("Authentication methods:", AUTH_OPTIONS)
        )
        if selected is None:
            return CommandResult()
        detail = AUTH_DETAILS.get(selected.value, selected.description)
        return CommandResult(messages=(detail,))

    async def set_model(self, raw: str) -> CommandResult:
        """Validate and apply a model name."""
        candidate = raw.strip().lower()
        if candidate == self.runtime.settings.model.strip().lower():
            return CommandResult(messages=("Model unchanged.",))
        try:
            value = parse_model_argument(raw)
        except CommandArgumentError as exc:
            return CommandResult(messages=(f"Error: {exc}",))
        if value == self.runtime.settings.model:
            return CommandResult(messages=("Model unchanged.",))

        messages: list[str] = []
        changed = await self._replace(messages, model=value)
        if not changed:
            return CommandResult(messages=tuple(messages))
        messages.append(f"Model: {self.runtime.settings.model}")
        messages.extend(persist_env_choice("GEMINI_MODEL", value))
        self._append_notices(messages, check_thinking=True)
        return CommandResult(messages=tuple(messages), runtime_changed=True)

    async def set_role(self, raw: str) -> CommandResult:
        """Validate and apply an assistant role."""
        try:
            value = parse_role_argument(raw)
        except CommandArgumentError as exc:
            return CommandResult(messages=(f"Error: {exc}",))
        if value == self.runtime.settings.role:
            return CommandResult(messages=("Role unchanged.",))

        messages: list[str] = []
        changed = await self._replace(messages, role=value)
        if not changed:
            return CommandResult(messages=tuple(messages))
        messages.append(f"Role: {self.runtime.settings.role}")
        messages.extend(persist_env_choice("GEMINI_ROLE", value))
        return CommandResult(messages=tuple(messages), runtime_changed=True)

    async def set_thinking(self, raw: str) -> CommandResult:
        """Validate and apply a thinking level."""
        try:
            value = parse_thinking_argument(raw)
        except CommandArgumentError as exc:
            return CommandResult(messages=(f"Error: {exc}",))
        if value == self.runtime.settings.thinking_level:
            return CommandResult(messages=("Thinking level unchanged.",))

        messages: list[str] = []
        changed = await self._replace(messages, thinking=value)
        if not changed:
            return CommandResult(messages=tuple(messages))
        display = thinking_display(
            self.runtime.settings.model,
            self.runtime.settings.thinking_level,
        )
        messages.append(f"Thinking: {display}")
        messages.extend(persist_env_choice("GEMINI_THINKING_LEVEL", value))
        self._append_notices(messages, check_thinking=True)
        return CommandResult(messages=tuple(messages), runtime_changed=True)

    async def choose_model(
        self,
        chooser: ChoiceProvider | None,
    ) -> CommandResult:
        """Discover endpoint models and apply one selected by the user."""
        if chooser is None:
            return CommandResult(
                messages=(
                    "Use /model <name> when interactive selection is unavailable.",
                )
            )

        discovery_messages = await self._discover_models()
        selected = await chooser.choose(
            ChoicePrompt(
                f"Models ({provider_label(self.runtime)}):",
                model_options(self.runtime.settings.model),
            )
        )
        if selected is None:
            return CommandResult(messages=tuple(discovery_messages))
        applied = await self.set_model(selected.value)
        return _combine(tuple(discovery_messages), applied)

    async def choose_role(
        self,
        chooser: ChoiceProvider | None,
    ) -> CommandResult:
        """Ask the user to choose an assistant role."""
        if chooser is None:
            return CommandResult(
                messages=(
                    "Use /role <role> when interactive selection is unavailable.",
                )
            )
        selected = await chooser.choose(ChoicePrompt("Roles:", role_options()))
        if selected is None:
            return CommandResult()
        return await self.set_role(selected.value)

    async def choose_thinking(
        self,
        chooser: ChoiceProvider | None,
    ) -> CommandResult:
        """Ask the user to choose a thinking level."""
        if chooser is None:
            return CommandResult(
                messages=(
                    "Use /thinking <level> when interactive selection is unavailable.",
                )
            )
        notes: list[str] = []
        display = thinking_display(
            self.runtime.settings.model,
            self.runtime.settings.thinking_level,
        )
        if display == "n/a":
            notes.append(
                "Current model does not support thinking levels; "
                "the choice will be saved for supported models."
            )
        selected = await chooser.choose(
            ChoicePrompt("Thinking level:", thinking_options())
        )
        if selected is None:
            return CommandResult(messages=tuple(notes))
        applied = await self.set_thinking(selected.value)
        return _combine(tuple(notes), applied)

    async def _discover_models(self) -> list[str]:
        """Refresh model metadata without making discovery failures fatal."""
        messages: list[str] = []
        try:
            discovered = await self.runtime.client.list_available_models()
        except LLMError as exc:
            messages.append(
                f"Could not discover models from "
                f"{self.runtime.settings.base_url}: {exc}"
            )
        else:
            messages.append(discovery_summary(self.runtime, len(discovered)))
            if not is_model_supported(self.runtime.settings.model):
                messages.append(
                    f"Note: {self.runtime.settings.model} is not offered by "
                    f"{self.runtime.settings.base_url}."
                )
        return messages

    async def _replace(
        self,
        messages: list[str],
        *,
        model: str | None = None,
        role: str | None = None,
        thinking: str | None = None,
    ) -> bool:
        """Build a replacement runtime and keep the old one on failure."""
        try:
            replacement = await build_runtime(
                self.runtime.settings,
                model=model,
                role=role,
                thinking=thinking,
                approval_callback=self._approval_callback,
            )
        except (
            AuthenticationError,
            CredentialStoreError,
            UnknownModelError,
            PromptError,
        ) as exc:
            messages.append(f"Error: {exc}")
            return False

        await self.runtime.close()
        self.runtime = replacement
        self.session.model = replacement.settings.model
        self.session.role = replacement.settings.role
        return True

    def _append_notices(
        self,
        messages: list[str],
        *,
        check_thinking: bool = False,
    ) -> None:
        if check_thinking:
            notice = thinking_unavailable_notice(
                self.runtime.settings.model,
                self.runtime.settings.thinking_level,
            )
            if notice is not None:
                messages.append(notice)


__all__ = [
    "ChoicePrompt",
    "ChoiceProvider",
    "CommandResult",
    "SessionController",
    "persist_env_choice",
]
