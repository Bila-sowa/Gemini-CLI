"""Shared slash-command registry, parsing, and resolution.

Both the full-screen Textual application and the plain line fallback use this
module, so a command spelling only needs to be declared once. Resolution is
deliberately conservative: exact names and aliases win, a unique prefix is
accepted, and ambiguous or misspelled input is reported without executing.
"""

from __future__ import annotations

import difflib
from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum

from gemini_cli.config.defaults import AVAILABLE_THINKING_LEVELS


class CommandAvailability(StrEnum):
    """Interfaces in which a command can be invoked."""

    ANY = "any"
    FULLSCREEN = "fullscreen"


class CommandAction(StrEnum):
    """Canonical behaviours a slash command can trigger."""

    HELP = "help"
    CLEAR = "clear"
    ROLE = "role"
    THINKING = "thinking"
    MODEL = "model"
    AUTH = "auth"
    RESET = "reset"
    CONTEXT = "context"
    STATS = "stats"
    THEME = "theme"
    EXIT = "exit"


@dataclass(frozen=True, slots=True)
class CommandSpec:
    """One slash command and every spelling that resolves to it."""

    action: CommandAction
    name: str
    aliases: tuple[str, ...] = ()
    description: str = ""
    availability: CommandAvailability = CommandAvailability.ANY
    argument_name: str | None = None
    argument_required: bool = False
    argument_choices: tuple[str, ...] = ()

    @property
    def spellings(self) -> tuple[str, ...]:
        """Return the canonical name followed by its aliases."""
        return (self.name, *self.aliases)

    @property
    def display_name(self) -> str:
        """Return the canonical command with its leading slash."""
        return f"/{self.name}"

    @property
    def usage(self) -> str:
        """Return the command usage shown in help output."""
        if self.argument_name is None:
            return self.display_name
        value = (
            "|".join(self.argument_choices)
            if self.argument_choices
            else self.argument_name
        )
        brackets = ("<", ">") if self.argument_required else ("[", "]")
        return f"{self.display_name} {brackets[0]}{value}{brackets[1]}"


COMMANDS: tuple[CommandSpec, ...] = (
    CommandSpec(
        CommandAction.HELP,
        "help",
        ("h", "?", "commands"),
        "Show available commands.",
        argument_name="command",
    ),
    CommandSpec(
        CommandAction.MODEL,
        "model",
        ("models", "m"),
        "Change the model.",
        argument_name="name",
    ),
    CommandSpec(
        CommandAction.ROLE,
        "role",
        ("roles",),
        "Change the assistant role.",
        argument_name="role",
    ),
    CommandSpec(
        CommandAction.THINKING,
        "thinking",
        ("think",),
        "Set the model thinking level.",
        argument_name="level",
        argument_choices=AVAILABLE_THINKING_LEVELS,
    ),
    CommandSpec(
        CommandAction.AUTH,
        "auth",
        ("authentication",),
        "Show authentication methods.",
    ),
    CommandSpec(
        CommandAction.CONTEXT,
        "context",
        ("ctx", "window"),
        "Show the context window panel.",
    ),
    CommandSpec(
        CommandAction.STATS,
        "stats",
        ("stat",),
        "Toggle or show session statistics.",
    ),
    CommandSpec(
        CommandAction.THEME,
        "theme",
        ("themes", "t"),
        "Switch the color theme.",
        availability=CommandAvailability.FULLSCREEN,
        argument_name="theme",
        argument_choices=("dark", "light"),
    ),
    CommandSpec(
        CommandAction.CLEAR,
        "clear",
        ("cls", "new"),
        "Clear the conversation.",
    ),
    CommandSpec(
        CommandAction.RESET,
        "reset",
        ("reset-key", "remove-key", "logout"),
        "Remove the stored API key.",
    ),
    CommandSpec(
        CommandAction.EXIT,
        "exit",
        ("quit", "q", "bye"),
        "Exit Gemini CLI.",
    ),
)

# Compatibility view for callers that only need canonical names.
SLASH_COMMANDS: dict[str, str] = {
    spec.display_name: spec.description for spec in COMMANDS
}


@dataclass(frozen=True, slots=True)
class SlashCommand:
    """A parsed slash command before alias resolution."""

    name: str
    argument: str = ""


@dataclass(frozen=True, slots=True)
class SlashCompletion:
    """One autocomplete suggestion for the interactive composer."""

    label: str
    replacement: str
    description: str
    start: int
    end: int


@dataclass(frozen=True, slots=True)
class ResolvedCommand:
    """A slash command that matched exactly one command specification."""

    spec: CommandSpec
    argument: str = ""


@dataclass(frozen=True, slots=True)
class CommandProblem:
    """Input that could not be resolved safely."""

    name: str
    candidates: tuple[CommandSpec, ...] = ()
    suggestion: CommandSpec | None = None


def _normalize(token: str) -> str:
    """Normalize one command spelling for case-insensitive lookup."""
    return token.strip().casefold()


def _build_index(commands: Iterable[CommandSpec]) -> dict[str, CommandSpec]:
    """Build a spelling index and reject duplicate declarations."""
    index: dict[str, CommandSpec] = {}
    for spec in commands:
        for spelling in spec.spellings:
            token = _normalize(spelling)
            if not token:
                msg = f"Command {spec.display_name} has an empty spelling."
                raise ValueError(msg)
            if token in index:
                msg = f"Duplicate slash-command spelling: /{token}"
                raise ValueError(msg)
            index[token] = spec
    return index


def available_commands(fullscreen: bool = True) -> tuple[CommandSpec, ...]:
    """Return commands usable by an interface with the given capabilities."""
    if fullscreen:
        return COMMANDS
    return tuple(
        spec
        for spec in COMMANDS
        if spec.availability is not CommandAvailability.FULLSCREEN
    )


_INDEX: dict[str, CommandSpec] = _build_index(COMMANDS)
_LINE_INDEX: dict[str, CommandSpec] = _build_index(available_commands(False))


def parse_slash_command(text: str) -> SlashCommand | None:
    """Parse a slash command, or return ``None`` for normal input."""
    stripped = text.strip()
    if not stripped.startswith("/"):
        return None
    parts = stripped.split(maxsplit=1)
    name = parts[0].lower()
    argument = parts[1].strip() if len(parts) > 1 else ""
    return SlashCommand(name=name, argument=argument)


def _suggest(
    token: str,
    index: dict[str, CommandSpec],
) -> CommandSpec | None:
    """Return the closest declared spelling without executing anything."""
    matches = difflib.get_close_matches(token, list(index), n=1, cutoff=0.6)
    if not matches:
        return None
    return index[matches[0]]


def resolve_command(
    command: SlashCommand,
    *,
    fullscreen: bool = True,
) -> ResolvedCommand | CommandProblem:
    """Resolve parsed input to one command or a safe problem description.

    Exact canonical names and aliases are matched first. If none match, a
    unique prefix is accepted. Multiple prefix matches are reported as
    ambiguous, and misspelled input gets a suggestion but is never executed.
    Commands unavailable in the active interface are ignored completely.
    """
    index = _INDEX if fullscreen else _LINE_INDEX
    available = available_commands(fullscreen)
    token = _normalize(command.name.removeprefix("/"))
    if not token:
        return CommandProblem(command.name)

    exact = index.get(token)
    if exact is not None:
        return ResolvedCommand(exact, command.argument)

    matched: dict[CommandAction, CommandSpec] = {}
    for spelling, spec in index.items():
        if spelling.startswith(token):
            matched.setdefault(spec.action, spec)

    if len(matched) == 1:
        spec = next(iter(matched.values()))
        return ResolvedCommand(spec, command.argument)

    if matched:
        candidates = tuple(spec for spec in available if spec.action in matched)
        return CommandProblem(command.name, candidates=candidates)

    return CommandProblem(command.name, suggestion=_suggest(token, index))


def format_command_problem(problem: CommandProblem) -> str:
    """Format a user-facing message for an unresolved command."""
    if problem.candidates:
        names = ", ".join(spec.display_name for spec in problem.candidates)
        return (
            f"{problem.name} is ambiguous: {names}. "
            "Type more characters or /help for available commands."
        )
    if problem.suggestion is not None:
        return (
            f"Unknown command {problem.name}. Did you mean "
            f"{problem.suggestion.display_name}? "
            "Type /help for available commands."
        )
    return f"Unknown command {problem.name}. Type /help for available commands."


def resolve_command_name(
    name: str,
    *,
    fullscreen: bool = True,
) -> ResolvedCommand | CommandProblem:
    """Resolve a command name without requiring user input to start with ``/``."""
    token = name.strip()
    if not token:
        return CommandProblem("/help")
    if not token.startswith("/"):
        token = f"/{token}"
    return resolve_command(SlashCommand(token), fullscreen=fullscreen)


def format_unexpected_argument(spec: CommandSpec, argument: str) -> str | None:
    """Return an error when a command that takes no arguments receives one."""
    if argument and spec.argument_name is None:
        return f"{spec.display_name} does not take arguments."
    return None


def _usage_note(spec: CommandSpec) -> str:
    """Return the short hint shown by ``/help <command>``."""
    if spec.action is CommandAction.HELP and spec.argument_name is not None:
        return "Omit the command name to list every command."
    if (
        spec.availability is CommandAvailability.FULLSCREEN
        and spec.argument_name is not None
    ):
        return "Omit the value in the full-screen UI to open the menu."
    if spec.argument_name is not None:
        return (
            "Omit the value to choose from a menu when interactive "
            "selection is available."
        )
    return ""


def render_command_help(spec: CommandSpec) -> str:
    """Return detailed help for one command."""
    lines = [spec.usage]
    if spec.description:
        lines.append(f"  {spec.description}")
    if spec.aliases:
        aliases = ", ".join(f"/{alias}" for alias in spec.aliases)
        lines.append(f"  Aliases: {aliases}")
    note = _usage_note(spec)
    if note:
        lines.append(f"  {note}")
    return "\n".join(lines) + "\n"


def complete_slash(
    text: str,
    *,
    fullscreen: bool = True,
    limit: int = 8,
) -> tuple[SlashCompletion, ...]:
    """Return completion candidates for a single-line slash command.

    Command names and aliases are matched against the shared registry, then
    declarations with static argument choices complete their first argument.
    Multi-line text and inputs that are not slash commands yield no matches.
    """
    if limit <= 0 or not text.startswith("/") or "\n" in text or "\r" in text:
        return ()

    commands = available_commands(fullscreen)
    if not any(character.isspace() for character in text):
        prefix = text[1:].casefold()
        candidates: list[SlashCompletion] = []
        for spec in commands:
            if any(
                spelling.casefold().startswith(prefix) for spelling in spec.spellings
            ):
                replacement = (
                    f"{spec.display_name} "
                    if spec.argument_name is not None
                    else spec.display_name
                )
                candidates.append(
                    SlashCompletion(
                        label=spec.display_name,
                        replacement=replacement,
                        description=spec.description,
                        start=0,
                        end=len(text),
                    )
                )
                if len(candidates) >= limit:
                    break
        return tuple(candidates)

    whitespace = next(
        index for index, character in enumerate(text) if character.isspace()
    )
    command_token = text[:whitespace]
    raw_argument = text[whitespace:].lstrip()
    if any(character.isspace() for character in raw_argument):
        return ()

    resolution = resolve_command(
        SlashCommand(command_token),
        fullscreen=fullscreen,
    )
    if not isinstance(resolution, ResolvedCommand):
        return ()
    spec = resolution.spec
    if not spec.argument_choices:
        return ()

    prefix = raw_argument.casefold()
    start = len(text) - len(raw_argument)
    return tuple(
        SlashCompletion(
            label=choice,
            replacement=choice,
            description=f"for {spec.display_name}",
            start=start,
            end=len(text),
        )
        for choice in spec.argument_choices
        if choice.casefold().startswith(prefix)
    )[:limit]


def render_help(*, fullscreen: bool = True) -> str:
    """Return the slash-command help text for the active interface."""
    commands = available_commands(fullscreen)
    usages = [spec.usage for spec in commands]
    width = max(len(usage) for usage in usages)
    lines = ["Commands:"]
    for spec in commands:
        aliases = ", ".join(f"/{alias}" for alias in spec.aliases)
        suffix = f"  (also {aliases})" if aliases else ""
        lines.append(f"  {spec.usage:<{width}} {spec.description}{suffix}")
    lines.append("")
    lines.append(
        "Commands are case-insensitive; a unique prefix also works (/mod -> /model)."
    )
    return "\n".join(lines) + "\n"


__all__ = [
    "COMMANDS",
    "SLASH_COMMANDS",
    "CommandAction",
    "CommandAvailability",
    "CommandProblem",
    "CommandSpec",
    "ResolvedCommand",
    "SlashCommand",
    "SlashCompletion",
    "available_commands",
    "complete_slash",
    "format_command_problem",
    "format_unexpected_argument",
    "parse_slash_command",
    "render_command_help",
    "render_help",
    "resolve_command",
    "resolve_command_name",
]
