"""End-to-end one-shot run with a read-only MCP tool."""

from __future__ import annotations

from mcp import types
from typer.testing import CliRunner

from gemini_cli.cli.app import app
from gemini_cli.cli.runtime import CliRuntime
from gemini_cli.config import Settings
from gemini_cli.core.agent import Agent
from gemini_cli.core.context_manager import ContextManager
from gemini_cli.core.context_tracker import ContextWindowTracker
from gemini_cli.llm import ToolCallRequest
from gemini_cli.mcp.adapter import McpToolAdapter
from gemini_cli.mcp.client import McpClient
from gemini_cli.mcp.discovery import McpRuntime
from gemini_cli.mcp.server_config import McpServerConfig, TransportType
from gemini_cli.sandbox.approval import ApprovalManager
from gemini_cli.tools import ToolRegistry
from tests.fixtures.fake_llm import FakeLLMClient, text_response, tool_call_response
from tests.fixtures.mcp_servers import build_tool_server, transport_factory

runner = CliRunner()


class ClosingFakeLLM(FakeLLMClient):
    """Fake model with the close method ``CliRuntime`` expects."""

    async def aclose(self) -> None:
        return None


def install_runtime(
    monkeypatch,
    *,
    annotations: types.ToolAnnotations | None,
    captured: dict[str, object],
) -> None:
    """Install a runtime builder that connects MCP inside the command loop."""

    async def fake_build_runtime(*args: object, **kwargs: object) -> CliRuntime:
        del args, kwargs
        settings = Settings(_env_file=None)
        builder = build_tool_server(annotations=annotations)
        mcp_client = McpClient(transport_factory=transport_factory(builder))
        config = McpServerConfig(
            name="test",
            transport=TransportType.STDIO,
            command="in-memory",
        )
        await mcp_client.connect(config)
        tools = await mcp_client.list_tools()

        registry = ToolRegistry()
        registry.register(McpToolAdapter(tools[0], mcp_client, config))

        call = ToolCallRequest(
            id="call-1",
            name="echo",
            arguments={"text": "hello"},
        )
        fake_llm = ClosingFakeLLM(
            [
                tool_call_response([call]),
                text_response("finished"),
            ]
        )
        agent = Agent(
            fake_llm,
            registry,
            ApprovalManager(),
            ContextManager(50_000),
            ContextWindowTracker(window_tokens=50_000),
            settings,
            "You are a test agent.",
        )
        captured["llm"] = fake_llm
        return CliRuntime(
            settings=settings,
            system_prompt="You are a test agent.",
            client=fake_llm,  # type: ignore[arg-type]
            registry=registry,
            approval=ApprovalManager(),
            context=ContextManager(50_000),
            context_window=ContextWindowTracker(window_tokens=50_000),
            agent=agent,
            mcp=McpRuntime(clients=[mcp_client]),
        )

    monkeypatch.setattr(
        "gemini_cli.cli.commands.run.build_runtime",
        fake_build_runtime,
    )


def test_run_executes_a_read_only_mcp_tool(monkeypatch) -> None:
    captured: dict[str, object] = {}
    install_runtime(
        monkeypatch,
        annotations=types.ToolAnnotations(read_only_hint=True),
        captured=captured,
    )

    result = runner.invoke(app, ["run", "echo something"])

    assert result.exit_code == 0, result.stderr
    assert "finished" in result.stdout
    fake_llm = captured["llm"]
    assert isinstance(fake_llm, FakeLLMClient)
    assert fake_llm.calls[0]["tools"]
    observation = fake_llm.calls[1]["messages"][-1]
    assert observation.role == "tool"
    assert observation.content == "echo: hello"


def test_run_fails_closed_without_mcp_approval(monkeypatch) -> None:
    captured: dict[str, object] = {}
    install_runtime(
        monkeypatch,
        annotations=None,  # Unannotated: treated as a write.
        captured=captured,
    )

    result = runner.invoke(app, ["run", "echo something"])

    assert result.exit_code == 0, result.stderr
    fake_llm = captured["llm"]
    assert isinstance(fake_llm, FakeLLMClient)
    observation = fake_llm.calls[1]["messages"][-1]
    assert observation.role == "tool"
    assert "requires approval" in observation.content
