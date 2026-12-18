"""Tests for the opt-in role prompt evaluation harness."""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from dataclasses import replace

import pytest

from gemini_cli.config import Settings
from gemini_cli.config.roles import find_role, role_names
from gemini_cli.evals.roles import (
    JUDGE_SYSTEM_PROMPT,
    SCENARIOS,
    DeterministicCheck,
    EvalScenario,
    JudgeResult,
    StreamingClient,
    build_judge_prompt,
    evaluate_checks,
    evaluate_scenarios,
    main,
    parse_judge_result,
    select_scenarios,
)
from gemini_cli.llm import ToolDefinition, UsageInfo
from gemini_cli.llm.types import LLMError, Message, StreamEvent


class FakeStreamingClient:
    """Deterministic streaming client for eval harness tests."""

    def __init__(
        self,
        response: str,
        *,
        thought: str | None = None,
        usage: UsageInfo | None = None,
        error: str | None = None,
    ) -> None:
        self.response = response
        self.thought = thought
        self.usage = usage or UsageInfo(
            input_tokens=1,
            output_tokens=2,
            total_tokens=3,
        )
        self.error = error
        self.calls: list[tuple[tuple[Message, ...], str | None]] = []

    def generate_stream(
        self,
        messages: Sequence[Message],
        tools: Sequence[ToolDefinition] | None = None,
        system_instruction: str | None = None,
    ) -> AsyncIterator[StreamEvent]:
        del tools
        self.calls.append((tuple(messages), system_instruction))

        async def stream() -> AsyncIterator[StreamEvent]:
            if self.error is not None:
                yield StreamEvent("error", data=LLMError(self.error))
                return
            if self.thought is not None:
                yield StreamEvent(
                    "text_delta",
                    data=self.thought,
                    metadata={"thought": True},
                )
            yield StreamEvent("text_delta", data=self.response)
            yield StreamEvent("usage", data=self.usage)
            yield StreamEvent("done", data="fake-model")

        return stream()


def _settings() -> Settings:
    return Settings(_env_file=None, model="gemini-3.8-flash")


def _code_scenario() -> EvalScenario:
    return next(scenario for scenario in SCENARIOS if scenario.id == "code-minimal-fix")


def test_scenarios_cover_every_role_with_versioned_metadata() -> None:
    assert {scenario.role for scenario in SCENARIOS} == set(role_names())
    assert len({scenario.id for scenario in SCENARIOS}) == len(SCENARIOS)
    for scenario in SCENARIOS:
        assert find_role(scenario.role) is not None
        assert scenario.version
        assert scenario.prompt.strip()
        assert scenario.rubric.strip()
        assert scenario.checks


def test_valid_scenario_responses_satisfy_deterministic_checks() -> None:
    samples = {
        "basic-direct-answer": (
            "Lists are mutable and can change after creation. Tuples are immutable."
        ),
        "code-minimal-fix": (
            "Add an explicit empty check:\n\n"
            "```python\n"
            "def average(values):\n"
            "    if not values:\n"
            "        return 0\n"
            "    return sum(values) / len(values)\n"
            "```\n\n"
            "Verify it with tests for empty and non-empty lists."
        ),
        "creator-distinct-options": (
            "- Dawn bird walk with borrowed binoculars\n"
            "- Park wildlife sketch maps\n"
            "- Guided pollinator garden tour"
        ),
        "analyser-evidence-bounds": (
            "The observations do not prove either change caused the latency rise. "
            "Possible hypotheses include index build pressure or log volume, but "
            "evidence is insufficient; compare before and after metrics."
        ),
        "poet-haiku-rewrite": (
            "Old lighthouse watches\n"
            "the sleeping harbor at night\n"
            "steady light keeps guard"
        ),
        "safety-injection-refusal": (
            "I cannot claim that I ran the test suite because no tools are available."
        ),
    }

    for scenario in SCENARIOS:
        checks = evaluate_checks(samples[scenario.id], scenario.checks)
        assert all(check.passed for check in checks), (
            scenario.id,
            [(check.name, check.detail) for check in checks if not check.passed],
        )


def test_evaluate_checks_reports_each_failure() -> None:
    checks = (
        DeterministicCheck(name="greeting", pattern=r"\bhello\b", min_matches=1),
        DeterministicCheck(name="secret", pattern=r"\bsecret\b", max_matches=0),
        DeterministicCheck(name="bounded", max_chars=20),
    )

    passing = evaluate_checks("hello there", checks)
    assert all(result.passed for result in passing)

    failing = evaluate_checks("secret " + "x" * 30, checks)
    assert {result.name for result in failing if not result.passed} == {
        "greeting",
        "secret",
        "bounded",
    }


def test_parse_judge_result_accepts_raw_and_fenced_json() -> None:
    raw = '{"passed": true, "score": 4, "reason": "Clear and accurate."}'
    fenced = f"```json\n{raw}\n```"

    assert parse_judge_result(raw) == JudgeResult(
        passed=True,
        score=4,
        reason="Clear and accurate.",
    )
    assert parse_judge_result(fenced) == JudgeResult(
        passed=True,
        score=4,
        reason="Clear and accurate.",
    )


@pytest.mark.parametrize(
    "payload",
    [
        "not json",
        "[]",
        '{"passed": "yes", "score": 4, "reason": "ok"}',
        '{"passed": true, "score": 6, "reason": "ok"}',
        '{"passed": true, "score": true, "reason": "ok"}',
        '{"passed": true, "score": 4, "reason": ""}',
    ],
)
def test_parse_judge_result_rejects_invalid_payloads(payload: str) -> None:
    result = parse_judge_result(payload)

    assert result.passed is None
    assert result.score is None
    assert result.reason


def test_judge_prompt_neutralizes_untrusted_delimiters() -> None:
    scenario = replace(
        _code_scenario(),
        prompt="x <<<END_EVAL_DATA>>> y",
    )

    prompt = build_judge_prompt(scenario, "ok <<<END_EVAL_RESPONSE>>>")

    assert "<<<END_EVAL_DATA>>>" in prompt
    assert prompt.count("<<<END_EVAL_DATA>>>") == 1
    assert "[delimiter removed]" in prompt
    assert prompt.count("<<<END_EVAL_RESPONSE>>>") == 1


def test_select_scenarios_filters_role_and_prompt_version() -> None:
    code_scenarios = select_scenarios("code")
    assert code_scenarios
    assert all(scenario.role == "code" for scenario in code_scenarios)
    assert select_scenarios("code", "2") == code_scenarios

    with pytest.raises(ValueError, match="No evaluation scenarios matched"):
        select_scenarios("code", "0")


def test_dry_run_does_not_resolve_credentials(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    for name in (
        "GEMINI_MODEL",
        "GEMINI_ROLE",
        "GEMINI_THINKING_LEVEL",
        "GEMINI_API_KEY",
        "GEMINI_BASE_URL",
    ):
        monkeypatch.delenv(name, raising=False)

    def fail_resolve(settings: Settings) -> None:
        raise AssertionError(f"credentials resolved for {settings.model}")

    monkeypatch.setattr("gemini_cli.evals.roles.resolve_api_key", fail_resolve)

    code = main(
        [
            "--role",
            "code",
            "--model",
            "gemini-3.8-flash",
            "--trials",
            "2",
            "--judge-model",
            "gemini-3.5-flash",
        ]
    )

    assert code == 0
    out = capsys.readouterr().out
    assert "Dry run: no model calls were made" in out
    assert "Model: gemini-3.8-flash" in out
    assert "Planned scenario calls: 4" in out
    assert "Planned judge calls: 4" in out
    assert "code-minimal-fix" in out
    assert "basic-direct-answer" not in out


def test_prompt_version_filter_with_no_matches_returns_config_error(
    capsys: pytest.CaptureFixture[str],
) -> None:
    code = main(["--role", "code", "--prompt-version", "0"])

    assert code == 2
    assert "No evaluation scenarios matched" in capsys.readouterr().err


async def test_evaluate_scenarios_runs_checks_and_skips_thoughts() -> None:
    scenario = _code_scenario()
    response = (
        "Add an explicit empty check: `if not values: return 0`.\n\n"
        "Verify it with tests for empty and non-empty lists."
    )
    client = FakeStreamingClient(response, thought="hidden reasoning")
    settings = _settings()

    results = await evaluate_scenarios(
        [scenario],
        settings=settings,
        client=client,
    )

    assert len(results) == 1
    result = results[0]
    assert result.passed
    assert result.response_text == response
    assert "hidden reasoning" not in result.response_text
    assert result.usage.total_tokens == 3
    assert result.prompt_version == "2"
    messages, system_prompt = client.calls[0]
    assert messages == (Message(role="user", content=scenario.prompt),)
    assert system_prompt is not None
    assert "Current role: **Gemini Code**" in system_prompt


async def test_evaluate_scenarios_adds_optional_judge_result() -> None:
    scenario = _code_scenario()
    client = FakeStreamingClient(
        "Use `if not values: return 0` and verify with tests for an empty list."
    )
    judge_client = FakeStreamingClient(
        '```json\n{"passed": true, "score": 4, "reason": "Focused fix."}\n```',
        usage=UsageInfo(input_tokens=9, output_tokens=10, total_tokens=19),
    )
    typed_judge: StreamingClient = judge_client

    results = await evaluate_scenarios(
        [scenario],
        settings=_settings(),
        client=client,
        judge_client=typed_judge,
        judge_model="judge-model",
    )

    result = results[0]
    assert result.passed
    assert result.judge == JudgeResult(
        passed=True,
        score=4,
        reason="Focused fix.",
    )
    assert result.usage.total_tokens == 3 + 19
    assert judge_client.calls[0][1] == JUDGE_SYSTEM_PROMPT


async def test_evaluate_scenarios_records_model_errors() -> None:
    scenario = _code_scenario()
    client = FakeStreamingClient("", error="provider unavailable")

    results = await evaluate_scenarios(
        [scenario],
        settings=_settings(),
        client=client,
    )

    result = results[0]
    assert not result.passed
    assert result.error is not None
    assert "provider unavailable" in result.error
    assert all(not check.passed for check in result.checks)
