"""Application runtime assembly for the CLI.

The runtime is built lazily by commands that actually need the agent. Commands
such as ``config show`` or ``--help`` must work before an API key exists, so
credential resolution is deliberately not part of application startup.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

from gemini_cli.auth.api_key import resolve_api_key
from gemini_cli.config import Settings, load_project_context
from gemini_cli.core.agent import Agent
from gemini_cli.core.context_manager import ContextManager
from gemini_cli.core.context_tracker import ContextWindowTracker
from gemini_cli.llm import ApiStyle, GeminiClient, OpenAIClient, resolve_model
from gemini_cli.llm.prompts import build_system_prompt
from gemini_cli.mcp import (
    McpConfigError,
    McpConfigStore,
    McpDiscovery,
    McpRuntime,
)
from gemini_cli.sandbox import (
    ApprovalCallback,
    ApprovalManager,
    SandboxBackend,
    select_backend,
)
from gemini_cli.tools import ToolRegistry
from gemini_cli.tools.code import CodeSearchTool
from gemini_cli.tools.filesystem import (
    EditFileTool,
    FindFilesTool,
    GrepTool,
    ReadFileTool,
    WriteFileTool,
)
from gemini_cli.tools.shell import RunCommandTool
from gemini_cli.tools.web import FetchUrlTool

logger = logging.getLogger(__name__)


@dataclass
class CliRuntime:
    """Everything one CLI invocation needs to talk to the agent."""

    settings: Settings
    system_prompt: str
    client: GeminiClient | OpenAIClient
    registry: ToolRegistry
    approval: ApprovalManager
    context: ContextManager
    context_window: ContextWindowTracker
    agent: Agent
    mcp: McpRuntime
    _closed: bool = field(default=False, init=False, repr=False)

    async def close(self) -> None:
        """Release MCP sessions and the underlying LLM client once."""
        if self._closed:
            return
        self._closed = True
        try:
            await self.mcp.close()
        finally:
            await self.client.aclose()


def register_builtin_tools(
    registry: ToolRegistry,
    settings: Settings,
    backend: SandboxBackend,
) -> None:
    """Register every built-in tool with the given registry."""
    tools = (
        ReadFileTool(settings),
        WriteFileTool(settings),
        EditFileTool(settings),
        FindFilesTool(settings),
        GrepTool(settings),
        FetchUrlTool(),
        CodeSearchTool(settings),
        RunCommandTool(settings, backend),
    )
    for tool in tools:
        registry.register(tool)


def _with_overrides(
    settings: Settings,
    model: str | None,
    role: str | None,
    thinking: str | None,
) -> Settings:
    updates: dict[str, object] = {}
    if model:
        updates["model"] = model
    if role:
        updates["role"] = role.strip().lower()
    if thinking:
        updates["thinking_level"] = thinking.strip().lower()
    if not updates:
        return settings
    return settings.model_copy(update=updates)


def _with_allowed_roots(settings: Settings) -> Settings:
    """Default filesystem access to the working directory.

    A configured list is never widened: only an empty list is replaced.
    """
    if settings.allowed_roots:
        return settings
    return settings.model_copy(update={"allowed_roots": [Path.cwd()]})


async def build_runtime(
    settings: Settings,
    *,
    model: str | None = None,
    role: str | None = None,
    thinking: str | None = None,
    approval_callback: ApprovalCallback | None = None,
) -> CliRuntime:
    """Resolve credentials and assemble the agent runtime."""
    resolved = _with_allowed_roots(_with_overrides(settings, model, role, thinking))
    resolved_key = resolve_api_key(resolved)
    # The endpoint may come from GEMINI_BASE_URL, the provider stored with the
    # key, or key-prefix detection; downstream code only needs the final value.
    resolved = resolved.model_copy(update={"base_url": resolved_key.endpoint})

    project = load_project_context(Path.cwd())
    backend = await select_backend(resolved)

    registry = ToolRegistry()
    register_builtin_tools(registry, resolved, backend)

    mcp = await _build_mcp_runtime(resolved, registry)

    try:
        system_prompt = build_system_prompt(
            resolved.role,
            project.instructions,
            [tool.name for tool in registry.list_tools()],
        )

        model_info = resolve_model(resolved.model)
        context = ContextManager(
            max_tokens=max(
                1,
                model_info.context_window - resolved.max_output_tokens,
            ),
        )
        context_window = ContextWindowTracker(
            window_tokens=model_info.context_window,
            reserved_output_tokens=resolved.max_output_tokens,
        )
        client: GeminiClient | OpenAIClient
        if resolved_key.provider.api_style is ApiStyle.OPENAI:
            client = OpenAIClient(
                resolved,
                api_key=resolved_key.key,
                provider=resolved_key.provider,
            )
        else:
            client = GeminiClient(resolved, api_key=resolved_key.key)
        approval = ApprovalManager(approval_callback)
        agent = Agent(
            client,
            registry,
            approval,
            context,
            context_window,
            resolved,
            system_prompt,
        )

        return CliRuntime(
            settings=resolved,
            system_prompt=system_prompt,
            client=client,
            registry=registry,
            approval=approval,
            context=context,
            context_window=context_window,
            agent=agent,
            mcp=mcp,
        )
    except BaseException:
        await mcp.close()
        raise


async def _build_mcp_runtime(
    settings: Settings,
    registry: ToolRegistry,
) -> McpRuntime:
    """Load MCP configuration and register available external tools."""
    if not settings.mcp_enabled:
        logger.debug("MCP integration is disabled by configuration.")
        return McpRuntime()

    config_path = (
        Path(settings.mcp_config_path).expanduser()
        if settings.mcp_config_path.strip()
        else None
    )
    try:
        configs = McpConfigStore(config_path).load()
    except McpConfigError as exc:
        logger.warning("MCP configuration could not be loaded: %s", exc)
        return McpRuntime()

    if not configs:
        return McpRuntime()

    discovery = McpDiscovery(
        startup_timeout_seconds=settings.mcp_startup_timeout_seconds,
        max_output_bytes=settings.mcp_max_output_bytes,
        max_tools_per_server=settings.mcp_max_tools_per_server,
    )
    return await discovery.discover_and_register(configs, registry)


__all__ = ["CliRuntime", "build_runtime", "register_builtin_tools"]
