"""Provider inspection commands."""

from __future__ import annotations

import asyncio
import json

import typer

from gemini_cli.auth import (
    AuthenticationError,
    CredentialStoreError,
    ProviderDetectionError,
)
from gemini_cli.auth.api_key import resolve_api_key
from gemini_cli.auth.providers import detect_provider
from gemini_cli.config import Settings
from gemini_cli.llm.providers import (
    ProviderInfo,
    default_provider,
    list_providers,
    provider_for_key,
)

_ERROR_COLOR = typer.colors.RED


def _print_error(message: str) -> None:
    typer.secho(f"Error: {message}", fg=_ERROR_COLOR, err=True)


def list_providers_command(
    as_json: bool = typer.Option(
        False,
        "--json",
        help="Print the provider registry as JSON.",
    ),
) -> None:
    """List the providers the CLI can talk to."""
    providers = list_providers()
    if as_json:
        payload = [
            {
                "id": provider.id,
                "display_name": provider.display_name,
                "api_style": str(provider.api_style),
                "base_url": provider.base_url,
                "key_prefixes": list(provider.key_prefixes),
                "model_namespace": provider.model_namespace,
            }
            for provider in providers
        ]
        typer.echo(json.dumps(payload, indent=2))
        return

    typer.echo(f"{'id':<12} {'provider':<18} {'protocol':<8} endpoint")
    for provider in providers:
        typer.echo(
            f"{provider.id:<12} {provider.display_name:<18} "
            f"{provider.api_style!s:<8} {provider.base_url}"
        )


def _configured_key() -> tuple[str, ProviderInfo | None]:
    """Resolve the configured key and its provider without storing anything."""
    try:
        resolved = resolve_api_key(Settings())
    except (AuthenticationError, CredentialStoreError) as exc:
        _print_error(str(exc))
        raise typer.Exit(code=1) from exc
    return resolved.key, resolved.provider


def detect(
    api_key: str | None = typer.Option(
        None,
        "--api-key",
        help="API key to inspect. Omit to use the configured key.",
    ),
    verify: bool = typer.Option(
        False,
        "--verify",
        help="Probe the registered endpoints instead of relying on the prefix.",
    ),
) -> None:
    """Show which provider an API key belongs to without storing it."""
    key = (api_key or "").strip()
    configured_provider: ProviderInfo | None = None
    if not key:
        key, configured_provider = _configured_key()

    if verify:
        try:
            provider = asyncio.run(detect_provider(key))
        except ProviderDetectionError as exc:
            _print_error(str(exc))
            raise typer.Exit(code=1) from exc
        detected_by = "probe"
    elif configured_provider is not None:
        provider = configured_provider
        detected_by = "stored provider"
    else:
        hinted = provider_for_key(key)
        provider = hinted or default_provider()
        detected_by = "key prefix" if hinted is not None else "default"

    typer.echo(f"Provider: {provider.display_name} ({provider.id})")
    typer.echo(f"Protocol: {provider.api_style}")
    typer.echo(f"Endpoint: {provider.base_url}")
    typer.echo(f"Detected by: {detected_by}")
    typer.echo(f"Verified: {'yes' if verify else 'no'}")


__all__ = ["detect", "list_providers_command"]
