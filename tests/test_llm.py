"""AnthropicLLM's contract with the SDK: what it sends, and how it turns responses into results or errors."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from ai_council.llm import AnthropicLLM, CouncilLLMError
from ai_council.schemas import ProblemFrame

FRAME = ProblemFrame(
    decision_statement="d",
    options=[],
    key_questions=[],
    stakeholders=[],
    embedded_assumptions=[],
    information_gaps=[],
    success_criteria=[],
)


class FakeMessages:
    def __init__(self, response):
        self.response = response
        self.kwargs = None

    def parse(self, **kwargs):
        self.kwargs = kwargs
        return self.response


def make_client(*, stop_reason="end_turn", parsed=FRAME, model="claude-opus-5-5"):
    response = SimpleNamespace(
        stop_reason=stop_reason,
        stop_details=SimpleNamespace(category="cyber") if stop_reason == "refusal" else None,
        parsed_output=parsed,
        model=model,
        usage=SimpleNamespace(input_tokens=1_000_000, output_tokens=100_000, cache_read_input_tokens=0),
        _request_id="req_123",
    )
    messages = FakeMessages(response)
    return SimpleNamespace(beta=SimpleNamespace(messages=messages)), messages


def generate(llm):
    return llm.generate(system="sys", prompt="p", schema=ProblemFrame, effort="high", node="frame_problem")


def test_sends_schema_effort_and_fallbacks_and_reports_telemetry():
    client, messages = make_client(model="claude-opus-4-8")  # served by the fallback model
    llm = AnthropicLLM("claude-opus-5-5", client=client)

    result = generate(llm)

    assert result.output == FRAME
    sent = messages.kwargs
    assert sent["model"] == "claude-opus-5-5"
    assert sent["output_format"] is ProblemFrame
    assert sent["output_config"] == {"effort": "high"}
    assert sent["fallbacks"] == "default" and sent["betas"] == [AnthropicLLM.FALLBACK_BETA]
    assert "thinking" not in sent  # Opus 5.5 rejects disabled thinking; effort is the control

    # Cost is priced on the model that actually served the request: 1M in x $5 + 0.1M out x $25.
    assert result.call.model == "claude-opus-4-8"
    assert result.call.cost_usd == pytest.approx(7.5)
    assert result.call.request_id == "req_123"


def test_fallbacks_can_be_disabled():
    client, messages = make_client()
    generate(AnthropicLLM(client=client, use_fallbacks=False))
    assert "fallbacks" not in messages.kwargs and "betas" not in messages.kwargs


@pytest.mark.parametrize(
    ("stop_reason", "parsed", "message"),
    [
        ("refusal", None, "declined"),
        ("max_tokens", None, "max_tokens"),
        ("end_turn", None, "parsable ProblemFrame"),
    ],
)
def test_unusable_responses_raise_council_error(stop_reason, parsed, message):
    client, _ = make_client(stop_reason=stop_reason, parsed=parsed)
    with pytest.raises(CouncilLLMError, match=message):
        generate(AnthropicLLM(client=client))
