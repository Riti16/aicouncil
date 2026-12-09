"""GeminiLLM's contract with the google-genai SDK, and provider selection."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from google.genai import errors, types

from ai_council.llm import CouncilLLMError, GeminiLLM, RateLimiter, detect_provider
from ai_council.schemas import AssessmentOutput, ClaimType, Stance

ASSESSMENT = AssessmentOutput(
    thesis="t",
    stance=Stance.OPPOSE,
    confidence=0.7,
    claims=[{"statement": "s", "claim_type": ClaimType.FACT, "basis": "b", "evidence_ids": [], "source": None, "confidence": 0.4}],
    risks=[],
    conditions=[],
    would_change_my_mind=[],
    open_questions=[],
    recommendation="r",
    estimates=[],
)


def response(*, text=ASSESSMENT.model_dump_json(), finish=types.FinishReason.STOP, block_reason=None):
    return SimpleNamespace(
        prompt_feedback=SimpleNamespace(block_reason=block_reason) if block_reason else None,
        candidates=[SimpleNamespace(finish_reason=finish)],
        text=text,
        usage_metadata=SimpleNamespace(
            prompt_token_count=1_000_000,
            cached_content_token_count=0,
            candidates_token_count=60_000,
            thoughts_token_count=40_000,
        ),
        model_version="gemini-4-hydrogen",
        response_id="resp_1",
    )


def api_error(code: int, message: str) -> errors.ClientError:
    return errors.ClientError(code, {"error": {"code": code, "message": message, "status": "X"}})


class FakeModels:
    """Replays queued responses (or raises queued errors) and records each request."""

    def __init__(self, *outcomes):
        self.outcomes = list(outcomes)
        self.requests = []

    def generate_content(self, *, model, contents, config):
        self.requests.append({"model": model, "contents": contents, "config": config})
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def make_llm(*outcomes):
    models = FakeModels(*outcomes)
    return GeminiLLM("gemini-4-hydrogen", client=SimpleNamespace(models=models)), models


def generate(llm, effort="high"):
    return llm.generate(
        system="sys", prompt="p", schema=AssessmentOutput, effort=effort, node="opening_statement", agent_id="skeptic"
    )


def test_sends_inlined_json_schema_and_thinking_level_and_reports_telemetry():
    llm, models = make_llm(response())

    result = generate(llm, effort="xhigh")

    assert result.output == ASSESSMENT
    (req,) = models.requests
    cfg = req["config"]
    assert req["model"] == "gemini-4-hydrogen" and req["contents"] == "p"
    assert cfg["system_instruction"] == "sys"
    assert cfg["response_mime_type"] == "application/json"
    assert cfg["thinking_config"] == {"thinking_level": "XHIGH"}
    schema_text = json.dumps(cfg["response_json_schema"])
    assert "$ref" not in schema_text and "$defs" not in schema_text
    claim_schema = cfg["response_json_schema"]["properties"]["claims"]["items"]
    assert set(claim_schema["required"]) == {"statement", "claim_type", "basis", "evidence_ids", "source", "confidence"}

    # Thinking tokens bill as output: 1M in x $1.50 + (60k + 40k) out x $7.50.
    assert result.call.output_tokens == 100_000
    assert result.call.cost_usd == pytest.approx(2.25)
    assert result.call.request_id == "resp_1"


def test_model_that_rejects_thinking_config_is_retried_without_it_for_the_rest_of_the_run():
    llm, models = make_llm(
        api_error(400, "thinking_level is not supported for this model"), response(), response()
    )

    generate(llm)
    generate(llm)

    assert ["thinking_config" in r["config"] for r in models.requests] == [True, False, False]


@pytest.mark.parametrize(
    ("outcome", "message"),
    [
        (response(finish=types.FinishReason.SAFETY), "declined"),
        (response(block_reason=types.BlockedReason.SAFETY), "prompt blocked"),
        (response(finish=types.FinishReason.MAX_TOKENS), "max_output_tokens"),
        (response(text='{"thesis": "cut off'), "did not match AssessmentOutput"),
        (api_error(404, "models/gemini-9 is not found"), "--list-models"),
        (api_error(400, "API key not valid. Please pass a valid API key."), "GEMINI_API_KEY"),
    ],
    ids=["safety-finish", "prompt-blocked", "max-tokens", "invalid-json", "unknown-model", "bad-key"],
)
def test_unusable_responses_raise_council_error(outcome, message):
    llm, _ = make_llm(outcome)
    with pytest.raises(CouncilLLMError, match=message):
        generate(llm)


@pytest.mark.parametrize(
    ("env", "expected"),
    [
        ({"GEMINI_API_KEY": "g"}, "gemini"),
        ({"GOOGLE_API_KEY": "g", "ANTHROPIC_API_KEY": "a"}, "gemini"),
        ({"ANTHROPIC_API_KEY": "a"}, "anthropic"),
    ],
)
def test_provider_follows_available_key(env, expected):
    assert detect_provider(env) == expected


def test_no_key_is_an_actionable_error():
    with pytest.raises(CouncilLLMError, match="GEMINI_API_KEY"):
        detect_provider({})


def rate_limited(message: str, retry_delay: str | None = None) -> errors.ClientError:
    details = [{"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": retry_delay}] if retry_delay else []
    return errors.ClientError(
        429, {"error": {"code": 429, "message": message, "status": "RESOURCE_EXHAUSTED", "details": details}}
    )


@pytest.mark.parametrize(
    ("error", "expected_sleeps"),
    [
        (rate_limited("Requests per minute limit exceeded on Free Tier.", retry_delay="30s"), [31.0]),
        (rate_limited("Requests per minute limit exceeded. Please retry in 12.5s."), [13.5]),
        (rate_limited("Requests per minute limit exceeded. Please retry in 1m5s."), [66.0]),
    ],
    ids=["retry-info", "retry-hint-in-message", "retry-hint-minutes"],
)
def test_per_minute_rate_limit_waits_as_long_as_the_server_asks(monkeypatch, error, expected_sleeps):
    sleeps = []
    monkeypatch.setattr("ai_council.llm.gemini.time.sleep", sleeps.append)
    llm, models = make_llm(error, response())

    result = generate(llm)

    assert result.output == ASSESSMENT
    assert sleeps == expected_sleeps
    assert len(models.requests) == 2


@pytest.mark.parametrize(
    "error",
    [
        rate_limited("Quota exceeded: generate_content_free_tier_requests per day."),
        rate_limited("You exceeded your current quota.", retry_delay="41918s"),
        rate_limited("You exceeded your current quota. Please retry in 11h38.7s."),
    ],
    ids=["daily-metric", "long-retry-info", "long-retry-hint"],
)
def test_exhausted_quota_fails_at_once_and_says_so(monkeypatch, error):
    monkeypatch.setattr("ai_council.llm.gemini.time.sleep", lambda s: pytest.fail("should not wait"))
    llm, models = make_llm(error)

    with pytest.raises(CouncilLLMError, match="quota for this model is used up") as info:
        generate(llm)
    assert info.value.quota_exhausted
    assert len(models.requests) == 1


def test_rate_limiter_spaces_calls_beyond_the_per_minute_cap(monkeypatch):
    clock = [0.0]

    def sleep(seconds):
        clock[0] += seconds

    monkeypatch.setattr("ai_council.llm.base.time.monotonic", lambda: clock[0])
    monkeypatch.setattr("ai_council.llm.base.time.sleep", sleep)
    limiter = RateLimiter(per_minute=3)

    waits = [limiter.acquire() for _ in range(7)]

    # Three start at once; each later call waits until a slot from 60s earlier frees up.
    assert waits == [0, 0, 0, 60, 0, 0, 60]


def grounded_response():
    web = lambda title, uri: SimpleNamespace(web=SimpleNamespace(title=title, uri=uri, domain=title))
    metadata = SimpleNamespace(
        grounding_chunks=[web("statista.com", "https://r/1"), web("a16z.com", "https://r/2")],
        grounding_supports=[
            SimpleNamespace(segment=SimpleNamespace(text="Median AI app churn is 8% monthly."), grounding_chunk_indices=[0, 1]),
            SimpleNamespace(segment=SimpleNamespace(text="Median AI app churn is 8% monthly."), grounding_chunk_indices=[1]),
            SimpleNamespace(segment=SimpleNamespace(text="Unsupported sentence."), grounding_chunk_indices=[7]),
        ],
    )
    r = response(text="Median AI app churn is 8% monthly. Unsupported sentence.")
    r.candidates[0].grounding_metadata = metadata
    return r


def test_research_uses_search_grounding_and_keeps_only_sourced_statements():
    llm, models = make_llm(grounded_response())

    result = llm.research(system="sys", prompt="p", effort="low", node="research")

    cfg = models.requests[0]["config"]
    assert cfg["tools"] == [{"google_search": {}}] and "response_json_schema" not in cfg
    (finding,) = result.findings
    assert finding.statement == "Median AI app churn is 8% monthly."
    assert [s.title for s in finding.sources] == ["statista.com", "a16z.com"]  # merged, no duplicates


class ReadTimeout(Exception):
    """Stands in for httpx/httpx2.ReadTimeout, which is what a hung request raises."""


def test_a_hung_request_fails_with_a_clear_error_instead_of_freezing_the_run():
    llm, _ = make_llm(ReadTimeout("timed out"))
    with pytest.raises(CouncilLLMError, match="did not answer within"):
        generate(llm)
