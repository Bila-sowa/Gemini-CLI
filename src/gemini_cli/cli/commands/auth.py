"""Authentication commands."""

from __future__ import annotations

import asyncio

import typer

from gemini_cli.auth import (
    AuthenticationError,
    CredentialStoreError,
    ProviderDetectionError,
)
from gemini_cli.auth.api_key import resolve_api_key
from gemini_cli.auth.credentials_store import (
    delete_api_key,
    store_api_key,
    store_provider,
)
from gemini_cli.auth.providers import detect_provider, verify_key
from gemini_cli.config import Settings
from gemini_cli.llm import LLMError
from gemini_cli.llm.providers import (
    ProviderInfo,
    UnknownProviderError,
    default_provider,
    get_provider,
    provider_for_key,
)

_ERROR_COLOR = typer.colors.RED
_WARN_COLOR = typer.colors.YELLOW


# Keep the historical private names as thin wrappers: existing callers and
# tests patch them to exercise login without making network requests.
async def _verify_key(api_key: str, *, provider: ProviderInfo) -> None:
    await verify_key(api_key, provider=provider)


async def _detect_provider(api_key: str) -> ProviderInfo:
    return await detect_provider(api_key, verifier=_verify_key)


def _print_error(message: str) -> None:
    typer.secho(f"Error: {message}", fg=_ERROR_COLOR, err=True)


def _resolve_explicit_provider(provider: str | None) -> ProviderInfo | None:
    """Validate the ``--provider`` option, if given."""
    if not provider:
        return None
    try:
        return get_provider(provider)
    except UnknownProviderError as exc:
        _print_error(str(exc))
        raise typer.Exit(code=1) from exc


def login(
    api_key: str | None = typer.Option(
        None,
        "--api-key",
        help="API key to store. Omit to be prompted.",
    ),
    provider: str | None = typer.Option(
        None,
        "--provider",
        help="Provider id: google, openrouter. Omit to detect it from the key.",
    ),
    verify: bool = typer.Option(
        True,
        "--verify/--no-verify",
        help="Check the key against the provider before storing it.",
    ),
) -> None:
    """Store a Gemini API key in the OS keyring and remember its provider."""
    key = (api_key or "").strip()
    if not key:
        key = typer.prompt("Gemini API key", hide_input=True).strip()
    if not key:
        _print_error("the API key must not be empty.")
        raise typer.Exit(code=1)

    explicit = _resolve_explicit_provider(provider)
    target: ProviderInfo
    if explicit is not None:
        target = explicit
        if verify:
            try:
                asyncio.run(_verify_key(key, provider=target))
            except LLMError as exc:
                _print_error(
                    f"the key could not be verified for {target.display_name}: {exc}"
                )
                raise typer.Exit(code=1) from exc
    elif verify:
        try:
            target = asyncio.run(_detect_provider(key))
        except ProviderDetectionError as exc:
            _print_error(str(exc))
            raise typer.Exit(code=1) from exc
    else:
        target = provider_for_key(key) or default_provider()

    try:
        # Provider metadata first: a failure must not leave a key whose
        # endpoint was never recorded.
        store_provider(target.id)
        store_api_key(key)
    except CredentialStoreError as exc:
        _print_error(str(exc))
        raise typer.Exit(code=1) from exc

    typer.echo(f"API key stored in the OS keyring for {target.display_name}.")
    typer.echo(f"Endpoint: {target.base_url}")


def logout() -> None:
    """Remove the stored Gemini API key and provider metadata."""
    try:
        delete_api_key()
    except CredentialStoreError as exc:
        _print_error(str(exc))
        raise typer.Exit(code=1) from exc

    typer.echo("Stored API key removed.")
    if Settings().api_key.strip():
        typer.secho(
            "Note: GEMINI_API_KEY is still configured and takes precedence.",
            fg=_WARN_COLOR,
            err=True,
        )


def status() -> None:
    """Show the active authentication source and provider."""
    try:
        resolved = resolve_api_key(Settings())
    except CredentialStoreError as exc:
        _print_error(str(exc))
        raise typer.Exit(code=1) from exc
    except AuthenticationError:
        typer.secho("Authentication: not configured", fg=_WARN_COLOR)
        typer.echo("Set GEMINI_API_KEY or run 'gemini-cli-py login' to store a key.")
        raise typer.Exit(code=1) from None

    typer.echo(f"Authentication: {resolved.source}")
    typer.echo("API key: set (value hidden)")
    typer.echo(f"Provider: {resolved.provider.display_name} ({resolved.provider.id})")
    typer.echo(f"Protocol: {resolved.provider.api_style}")
    typer.echo(f"Endpoint: {resolved.endpoint}")


__all__ = ["login", "logout", "status"]
