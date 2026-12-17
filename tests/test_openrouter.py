"""OpenRouterLLM's HTTP contract, exercised against httpx.MockTransport (no network, no quota)."""

from __future__ import annotations

import json
import time

import httpx
import pytest

from ai_council import CouncilConfig, run_council
from ai_council.llm import CouncilLLMError, FallbackLLM, OpenRouterLLM, detect_provider
from ai_council.schemas import ProblemFrame
from conftest import ScriptedLLM

FRAME = ProblemFrame(
    decision_statement="d",
    options=["a"],
    key_questions=[],
    stakeholders=[],
    embedded_assumptions=[],
    information_gaps=[],
    success_criteria=[],
)

MODELS = {
    "data": [
        {
            "id": "strict/model:free",
            "supported_parameters": ["max_tokens", "reasoning", "response_format", "structured_outputs"],
            "top_provider": {"max_completion_tokens": 8000},
            "pricing": {"prompt": "0", "completion": "0"},
        },
        {
            "id": "loose/model:free",
            "supported_parameters": ["max_tokens", "response_format"],
            "top_provider": {},
            "pricing": {"prompt": "0", "completion": "0"},
        },
        {
            "id": "plain/model:free",
            "supported_parameters": ["max_tokens"],
            "top_provider": {},
            "pricing": {"prompt": "0", "completion": "0"},
        },
        {"id": "paid/model", "supported_parameters": ["structured_outputs"], "pricing": {"prompt": "0.000001", "completion": "0.000002"}},
        {
            "id": "music/model",
            "supported_parameters": ["response_format"],
            "architecture": {"output_modalities": ["text", "audio"]},
            "pricing": {"prompt": "0", "completion": "0"},
        },
    ]
}


def completion(content: str, *, finish="stop", usage=None):
    return {
        "id": "gen-1",
        "model": "strict/model:free",
        "choices": [{"finish_reason": finish, "message": {"role": "assistant", "content": content}}],
        "usage": usage or {"prompt_tokens": 100, "completion_tokens": 50, "cost": 0},
    }


class FakeOpenRouter:
    """Serves the model list and replays queued chat-completion responses, recording requests."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.chat_requests: list[httpx.Request] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json=MODELS)
        if request.url.path.endswith("/key"):
            return httpx.Response(200, json={"data": {"free_model_daily_requests": {"used": 38, "limit": 50, "remaining": 12}}})
        self.chat_requests.append(request)
        reply = self.replies.pop(0)
        return reply if isinstance(reply, httpx.Response) else httpx.Response(200, json=reply)

    def body(self, i: int) -> dict:
        return json.loads(self.chat_requests[i].content)


def make_llm(model: str, *replies) -> tuple[OpenRouterLLM, FakeOpenRouter]:
    server = FakeOpenRouter(*replies)
    client = httpx.Client(transport=httpx.MockTransport(server.handler))
    return OpenRouterLLM(model, api_key="test-key", http_client=client, requests_per_minute=1000), server


def generate(llm, effort="high"):
    return llm.generate(system="sys", prompt="p", schema=ProblemFrame, effort=effort, node="frame_problem")


def test_strict_schema_model_gets_json_schema_routing_and_reasoning_effort():
    llm, server = make_llm("strict/model:free", completion(FRAME.model_dump_json()))

    result = generate(llm, effort="xhigh")

    assert result.output == FRAME
    body = server.body(0)
    assert body["model"] == "strict/model:free"
    assert body["response_format"]["type"] == "json_schema"
    assert body["response_format"]["json_schema"]["strict"] is True
    assert "$ref" not in json.dumps(body["response_format"]["json_schema"]["schema"])
    assert body["provider"] == {"require_parameters": True}
    assert body["reasoning"] == {"effort": "high"}
    assert body["max_tokens"] == 8000  # capped at the provider's output limit
    assert body["messages"][0] == {"role": "system", "content": "sys"}
    assert body["messages"][1]["content"] == "p"  # no schema text needed in the prompt

    headers = server.chat_requests[0].headers
    assert headers["authorization"] == "Bearer test-key"
    assert "x-title" not in headers and "http-referer" not in headers  # nothing identifying the user or project
    assert result.call.cost_usd == 0 and result.call.output_tokens == 50


@pytest.mark.parametrize(
    ("model", "expected_format"),
    [("loose/model:free", {"type": "json_object"}), ("plain/model:free", None)],
    ids=["json-mode", "prompt-only"],
)
def test_models_without_strict_schemas_get_the_schema_in_the_prompt(model, expected_format):
    fenced = f"Here you go:\n```json\n{FRAME.model_dump_json()}\n```"
    llm, server = make_llm(model, completion(fenced))

    result = generate(llm)

    assert result.output == FRAME
    body = server.body(0)
    assert body.get("response_format") == expected_format
    assert "reasoning" not in body  # not supported, so not sent (require_parameters would exclude every provider)
    assert '"decision_statement"' in body["messages"][1]["content"]  # schema appended to the prompt


def test_invalid_json_gets_one_repair_attempt_with_the_error_quoted():
    llm, server = make_llm(
        "loose/model:free",
        completion('{"decision_statement": "d"}'),  # missing required fields
        completion(FRAME.model_dump_json()),
    )

    result = generate(llm)

    assert result.output == FRAME
    repair = server.body(1)["messages"]
    assert repair[-2]["role"] == "assistant" and repair[-1]["role"] == "user"
    assert "did not conform" in repair[-1]["content"] and "options" in repair[-1]["content"]
    assert result.call.input_tokens == 200  # both attempts are counted


def test_repair_that_still_fails_raises():
    llm, _ = make_llm("loose/model:free", completion("not json"), completion("still not json"))
    with pytest.raises(CouncilLLMError, match="after a repair attempt"):
        generate(llm)


def test_short_rate_limit_waits_then_succeeds(monkeypatch):
    sleeps = []
    monkeypatch.setattr("ai_council.llm.openrouter.time.sleep", sleeps.append)
    limited = httpx.Response(429, headers={"retry-after": "7"}, json={"error": {"code": 429, "message": "Rate limit exceeded"}})
    llm, server = make_llm("strict/model:free", limited, completion(FRAME.model_dump_json()))

    assert generate(llm).output == FRAME
    assert sleeps == [8.0] and len(server.chat_requests) == 2


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(429, json={"error": {"code": 429, "message": "Rate limit exceeded: free-models-per-day"}}),
        httpx.Response(
            429,
            headers={"x-ratelimit-reset": str(int((time.time() + 6 * 3600) * 1000))},
            json={"error": {"code": 429, "message": "Rate limit exceeded"}},
        ),
    ],
    ids=["daily-message", "reset-hours-away"],
)
def test_exhausted_daily_quota_fails_at_once(monkeypatch, response):
    monkeypatch.setattr("ai_council.llm.openrouter.time.sleep", lambda s: pytest.fail("should not wait"))
    llm, server = make_llm("strict/model:free", response)

    with pytest.raises(CouncilLLMError, match="used up.*reset at midnight UTC, in ") as info:
        generate(llm)
    assert info.value.quota_exhausted and len(server.chat_requests) == 1


@pytest.mark.parametrize(
    ("reply", "message"),
    [
        (httpx.Response(401, json={"error": {"code": 401, "message": "No auth credentials found"}}), "OPENROUTER_API_KEY"),
        (completion("{}", finish="length"), "token limit"),
        (completion("{}", finish="content_filter"), "declined"),
        ({"error": {"code": 400, "message": "Provider returned error"}}, "Provider returned error"),  # error inside HTTP 200
    ],
    ids=["bad-key", "truncated", "filtered", "error-in-200-body"],
)
def test_unusable_responses_raise_council_error(reply, message):
    llm, _ = make_llm("strict/model:free", reply)
    with pytest.raises(CouncilLLMError, match=message):
        generate(llm)


def test_unknown_model_points_to_the_model_list():
    llm, _ = make_llm("no/such-model:free")
    with pytest.raises(CouncilLLMError, match="--list-models"):
        generate(llm)


def test_model_list_shows_free_models_with_their_json_support():
    llm, _ = make_llm("strict/model:free")
    rows = llm.list_models()
    assert [r.split()[0] for r in rows] == ["strict/model:free", "loose/model:free", "plain/model:free"]
    assert rows[0].split()[1] == "json-schema" and rows[2].split()[1] == "prompt-json"


def test_reports_free_requests_left_today():
    llm, _ = make_llm("strict/model:free")
    assert llm.free_requests_remaining() == 12


def test_openrouter_key_takes_priority_for_auto_detection():
    assert detect_provider({"OPENROUTER_API_KEY": "o", "GEMINI_API_KEY": "g"}) == "openrouter"


def test_research_can_run_on_a_different_provider_from_the_members():
    members = ScriptedLLM(research_error=CouncilLLMError("members' provider cannot search"))
    researcher = ScriptedLLM()
    result = run_council("Should I launch?", llm=members, research_llm=researcher, config=CouncilConfig(max_rounds=0))

    assert [e.id for e in result.evidence] == ["E-1"]
    assert [c.node for c in researcher.calls] == ["research"]
    assert "research" not in [c.node for c in members.calls]


def test_exhausted_quota_on_a_separate_research_provider_does_not_stop_the_council():
    members = ScriptedLLM()
    researcher = ScriptedLLM(research_error=CouncilLLMError("gemini daily quota", quota_exhausted=True))
    result = run_council("Should I launch?", llm=members, research_llm=researcher, config=CouncilConfig(max_rounds=0))

    assert result.evidence == [] and "gemini daily quota" in result.research_note
    assert result.verdict is not None


def test_judge_can_use_its_own_model():
    members, judge = ScriptedLLM(), ScriptedLLM()
    run_council("Should I launch?", llm=members, judge_llm=judge, config=CouncilConfig(max_rounds=0))
    assert [c.node for c in judge.calls] == ["judge"]
    assert "judge" not in [c.node for c in members.calls]


def test_free_requests_reset_at_midnight_utc():
    from datetime import datetime, timezone

    from ai_council.llm import free_quota_reset, until_reset

    now = datetime(2026, 12, 15, 17, 48, 30, tzinfo=timezone.utc)
    assert free_quota_reset(now) == datetime(2026, 12, 16, tzinfo=timezone.utc)
    assert until_reset(now) == "6 h 12 min"
    assert until_reset(datetime(2026, 12, 15, 23, 59, 30, tzinfo=timezone.utc)) == "1 min"


def test_only_free_models_are_picked_or_allowed():
    from ai_council.config import MIXED_MEMBER_MODELS
    from ai_council.eval.live import GRADER_MODELS
    from ai_council.llm import is_free_model

    assert all(is_free_model(m) for models in MIXED_MEMBER_MODELS.values() for m in models)
    assert all(is_free_model(m) for m in GRADER_MODELS)

    llm, _ = make_llm("strict/model:free", completion("{}"))
    llm._models = [{"id": "paid/model"}, {"id": "other/model:free"}]
    assert llm.pick_model(["paid/model", "other/model:free"]) == "other/model:free"
    with pytest.raises(CouncilLLMError, match="not a free model"):
        llm.with_model("paid/model")
    assert llm.with_model("other/model:free", attempts=2).attempts == 2 and llm.attempts == 5


@pytest.mark.parametrize(
    "reply",
    [
        '{"a": {"b": 2}}',
        'Here is my answer:\n```json\n{"a": {"b": 2}}\n```\nHope it helps.',
        '<think>Cost is {price} times {units}, so {"a": 1} is wrong.</think>\n{"a": {"b": 2}}',
        'I worked out {x}. Final answer: {"a": {"b": 2}} as asked.',
        '{"note": "a } inside a string", "a": {"b": 2}}',
    ],
)
def test_the_json_is_found_around_a_models_thinking_and_chatter(reply):
    from ai_council.llm.openrouter import extract_json

    assert json.loads(extract_json(reply))["a"] == {"b": 2}


def test_errors_include_the_providers_own_reason():
    # OpenRouter often says only "Provider returned error"; the real reason is in the metadata.
    raw = {"error": {"message": "Invalid JSON schema: unsupported keyword"}}
    reply = httpx.Response(
        400,
        json={"error": {"code": 400, "message": "Provider returned error", "metadata": {"provider_name": "Google", "raw": json.dumps(raw)}}},
    )
    llm, _ = make_llm("strict/model:free", reply)
    with pytest.raises(CouncilLLMError, match=r"Provider returned error \(Google: .*Invalid JSON schema"):
        generate(llm)


class _Client:
    def __init__(self, model, error=None):
        self.model, self.error, self.calls = model, error, 0

    def generate(self, **kw):
        self.calls += 1
        if self.error:
            raise self.error
        return f"answer from {self.model}"


def test_a_failing_model_hands_over_to_the_next_for_the_rest_of_the_session():
    busy = _Client("busy:free", CouncilLLMError("OpenRouter error 429: Provider returned error"))
    spare = _Client("spare:free")
    chain = FallbackLLM([busy, spare], name="The Optimist")
    assert chain.model == "busy:free"
    assert chain.generate(node="x") == "answer from spare:free"
    assert chain.model == "spare:free"
    assert chain.generate(node="x") == "answer from spare:free" and busy.calls == 1  # not tried again

    # The last model's failure is raised; so is a used-up daily quota, at once.
    with pytest.raises(CouncilLLMError):
        FallbackLLM([busy, _Client("also-busy:free", CouncilLLMError("down"))]).generate(node="x")
    out_of_quota = _Client("first:free", CouncilLLMError("used up", quota_exhausted=True))
    untouched = _Client("second:free")
    with pytest.raises(CouncilLLMError, match="used up"):
        FallbackLLM([out_of_quota, untouched]).generate(node="x")
    assert untouched.calls == 0


def test_strict_schemas_close_every_object():
    # Some providers refuse a strict schema whose objects do not say additionalProperties: false.
    llm, server = make_llm("strict/model:free", completion(FRAME.model_dump_json()))
    generate(llm)
    schema = server.body(0)["response_format"]["json_schema"]["schema"]

    def objects(node):
        if isinstance(node, dict):
            if "properties" in node:
                yield node
            for v in node.values():
                yield from objects(v)
        elif isinstance(node, list):
            for v in node:
                yield from objects(v)

    found = list(objects(schema))
    assert found and all(o["additionalProperties"] is False for o in found)


def test_a_request_that_never_finishes_is_given_up(monkeypatch):
    # OpenRouter pads a slow reply with blank space to keep the connection open, so only a
    # limit on the whole request catches a model that never finishes.
    from ai_council.llm import openrouter

    monkeypatch.setattr(openrouter, "REQUEST_DEADLINE_S", 0.05)

    class Padding(httpx.SyncByteStream):
        def __iter__(self):
            for _ in range(1000):
                time.sleep(0.01)
                yield b" "

    def handler(request):
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json=MODELS)
        return httpx.Response(200, stream=Padding())

    llm = OpenRouterLLM("strict/model:free", api_key="k", http_client=httpx.Client(transport=httpx.MockTransport(handler)), requests_per_minute=1000)
    with pytest.raises(CouncilLLMError, match="did not finish in time"):
        generate(llm)


def test_recent_uptime_decides_whether_a_provider_is_down():
    from ai_council.llm.openrouter import _endpoint_down

    assert not _endpoint_down({"status": -2, "uptime_last_5m": 100})  # seen live: answering despite the status
    assert _endpoint_down({"status": 0, "uptime_last_5m": 0})
    assert _endpoint_down({"status": -5, "uptime_last_5m": None})  # no recent uptime: the status decides
    assert not _endpoint_down({"status": 0})
