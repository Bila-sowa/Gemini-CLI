"""Typer application and command registration."""

from __future__ import annotations

import typer
from pydantic import ValidationError

from gemini_cli import __version__
from gemini_cli.auth import AuthenticationError, CredentialStoreError
from gemini_cli.cli.commands import auth, chat, config, mcp, providers, run
from gemini_cli.config import Settings
from gemini_cli.llm import UnknownModelError
from gemini_cli.llm.prompts import PromptError
from gemini_cli.telemetry import configure_logging

app = typer.Typer(
    name="gemini-cli-py",
    help="A Gemini-first command-line agent for everyday work.",
    no_args_is_help=True,
)

app.command("chat")(chat.chat)
app.command("run")(run.run)
app.command("login")(auth.login)
app.command("logout")(auth.logout)

auth_app = typer.Typer(
    help="Authentication commands.",
    no_args_is_help=True,
)
auth_app.command("status")(auth.status)
app.add_typer(auth_app, name="auth")

config_app = typer.Typer(
    help="Configuration commands.",
    no_args_is_help=True,
)
config_app.command("show")(config.show)
config_app.command("set")(config.set_value)
app.add_typer(config_app, name="config")

providers_app = typer.Typer(
    help="Provider commands.",
    no_args_is_help=True,
)
providers_app.command("list")(providers.list_providers_command)
providers_app.command("detect")(providers.detect)
app.add_typer(providers_app, name="providers")

mcp_app = typer.Typer(
    help="MCP server commands.",
    no_args_is_help=True,
)
mcp_app.command("list")(mcp.list_servers)
mcp_app.command("add")(mcp.add_server)
mcp_app.command("remove")(mcp.remove_server)
mcp_app.command("test")(mcp.test_server)
app.add_typer(mcp_app, name="mcp")


def version_callback(value: bool) -> None:
    """Print the package version and exit when ``--version`` is used."""
    if value:
        typer.echo(f"v{__version__}")
        raise typer.Exit()


@app.callback()
def main_callback(
    version: bool = typer.Option(
        False,
        "--version",
        "-v",
        help="Show version and exit.",
        callback=version_callback,
        is_eager=True,
    ),
) -> None:
    """Gemini CLI — your daily AI companion in the terminal."""


def main() -> None:
    """Configure logging and run the Typer application."""
    try:
        settings = Settings()
        configure_logging(telemetry_enabled=settings.telemetry_enabled)
        app()
    except ValidationError as exc:
        typer.secho(
            f"Error: invalid configuration: {_first_error(exc)}",
            fg=typer.colors.RED,
            err=True,
        )
        raise SystemExit(1) from exc
    except (
        AuthenticationError,
        CredentialStoreError,
        PromptError,
        UnknownModelError,
    ) as exc:
        typer.secho(f"Error: {exc}", fg=typer.colors.RED, err=True)
        raise SystemExit(1) from exc


def _first_error(exc: ValidationError) -> str:
    """Render the first validation problem without Pydantic's URL noise."""
    errors = exc.errors()
    if not errors:
        return str(exc)
    message = str(errors[0].get("msg", exc))
    return message.removeprefix("Value error, ")


if __name__ == "__main__":
    main()
