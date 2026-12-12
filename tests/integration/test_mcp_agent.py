"""End-to-end agent loop with an in-process MCP tool."""

from __future__ import annotations

from mcp import types

from gemini_cli.config import Settings
from gemini_cli.core.agent import Agent
from gemini_cli.core.context_manager import ContextManager
from gemini_cli.core.context_tracker import ContextWindowTracker
from gemini_cli.core.session import Session
from gemini_cli.core.streaming import AgentEventType
from gemini_cli.llm import ToolCallRequest
from gemini_cli.mcp.adapter import McpToolAdapter
from gemini_cli.mcp.client import McpClient
from gemini_cli.mcp.server_config import McpServerConfig, TransportType
from gemini_cli.sandbox.approval import ApprovalManager
from gemini_cli.tools import ToolRegistry
from tests.fixtures.fake_llm import FakeLLMClient, text_response, tool_call_response
from tests.fixtures.mcp_servers import build_tool_server, transport_factory


async def test_agent_executes_a_read_only_mcp_tool() -> None:
    builder = build_tool_server(annotations=types.ToolAnnotations(read_only_hint=True))
    client = McpClient(transport_factory=transport_factory(builder))
    config = McpServerConfig(
        name="test",
        transport=TransportType.STDIO,
        command="in-memory",
    )
    await client.connect(config)
    try:
        tools = await client.list_tools()
        adapter = McpToolAdapter(tools[0], client, config)
        registry = ToolRegistry()
        registry.register(adapter)

        call = ToolCallRequest(
            id="call-1",
            name="echo",
            arguments={"text": "hello"},
        )
        fake_llm = FakeLLMClient(
            [
                tool_call_response([call]),
                text_response("finished"),
            ]
        )
        settings = Settings(_env_file=None)
        agent = Agent(
            fake_llm,
            registry,
            ApprovalManager(),
            ContextManager(50_000),
            ContextWindowTracker(window_tokens=50_000),
            settings,
            "You are a test agent.",
        )
        session = Session(model="fake", role="basic")

        event_types: list[AgentEventType] = []
        text: list[str] = []
        async for event in agent.run(session, "echo something"):
            event_types.append(event.event_type)
            if event.event_type is AgentEventType.TEXT_CHUNK:
                text.append(str(event.data))

        assert AgentEventType.TOOL_CALL_START in event_types
        assert AgentEventType.TOOL_CALL_END in event_types
        assert "".join(text) == "finished"
        observations = [
            message.content for message in session.messages if message.role == "tool"
        ]
        assert observations == ["echo: hello"]
    finally:
        await client.disconnect()
