"""A whole graded session through the real OpenRouter client, against a fake OpenRouter that
fails the way the free tier did in live sessions:

- Gemma (both sizes) and GLM: "temporarily rate-limited upstream" (429) on every request.
- Nemotron Ultra: reported down on OpenRouter's status page.
- Muse Ember: refuses a strict schema whose objects do not say additionalProperties: false,
  answers its first opening statement with a question instead of a position, and stalls on
  its first grading request (blank padding, no reply).
- Nemotron Lightning: no strict schema support, wraps its JSON in prose, and runs out of
  output tokens on its first request.
- Nemotron Super (the main model): one 504, and every Judge request rate-limited.

The session must still finish, every member must take part, and the grading must complete.
"""

from __future__ import annotations

import json
import threading
import time
from collections import Counter

import httpx
import pytest
from fastapi.testclient import TestClient

from ai_council.agents.specs import COUNCIL_MEMBERS
from ai_council.eval.arms import SingleAnalysis
from ai_council.eval.grading import GradeOutput, PairwiseOutput
from ai_council.eval.live import ReferenceOutput
from ai_council.llm import OpenRouterLLM, openrouter
from ai_council.prompts import member_system_prompt
from ai_council.schemas import (
    AssessmentOutput,
    CrossExaminationOutput,
    FrameOutput,
    RevisionFollowUp,
    RevisionOutput,
    Verdict,
)
from ai_council.web.server import create_app
from conftest import ScriptedLLM
from test_web import events

MAIN = "nvidia/nemotron-3.5-super-vl:free"
LIGHTNING = "nvidia/nemotron-3.5-lightning:free"
ULTRA = "nvidia/nemotron-3-ultra-550b-a55b:free"
MUSE = "meta/muse-ember-1.1:free"
GLM = "z-ai/glm-5.3:free"
GEMMA_31 = "google/gemma-4-31b-it:free"
GEMMA_26 = "google/gemma-4-26b-a4b-it:free"

STRICT = ["structured_outputs", "response_format", "reasoning"]
MODELS = {
    MAIN: STRICT,
    MUSE: STRICT,
    GLM: STRICT,
    GEMMA_31: ["response_format", "reasoning"],
    GEMMA_26: ["response_format", "reasoning"],
    LIGHTNING: ["reasoning"],
    ULTRA: ["reasoning"],
}
SCHEMAS = {
    s.__name__: s
    for s in (
        FrameOutput, AssessmentOutput, CrossExaminationOutput, RevisionOutput, RevisionFollowUp, Verdict,
        SingleAnalysis, ReferenceOutput, GradeOutput, PairwiseOutput,
    )
}
MEMBER_BY_PROMPT = {member_system_prompt(m): m.id for m in COUNCIL_MEMBERS}


def busy(provider: str) -> httpx.Response:
    raw = "is temporarily rate-limited upstream. Please retry shortly."
    return httpx.Response(
        429,
        headers={"retry-after": "0"},
        json={"error": {"code": 429, "message": "Provider returned error", "metadata": {"provider_name": provider, "raw": raw}}},
    )


def open_objects(node) -> bool:
    """True if any object in the schema leaves additionalProperties unset or true."""
    if isinstance(node, dict):
        if "properties" in node and node.get("additionalProperties") is not False:
            return True
        return any(open_objects(v) for v in node.values())
    if isinstance(node, list):
        return any(open_objects(v) for v in node)
    return False


class Padding(httpx.SyncByteStream):
    """What OpenRouter sends while a model is still working: blank space, and no reply."""

    def __iter__(self):
        for _ in range(200):
            time.sleep(0.02)
            yield b" "


class FakeOpenRouter:
    def __init__(self, free_left: int = 50) -> None:
        self.free_left = free_left
        self.scripted = ScriptedLLM()
        self.requests: Counter = Counter()  # chat requests per model, failed or not
        self.counted = 0  # requests that reached a model, which use up a free request
        self.seen: Counter = Counter()
        self.lock = threading.Lock()

    def once(self, key: str) -> bool:
        with self.lock:
            self.seen[key] += 1
            return self.seen[key] == 1

    def reply(self, content: str, finish: str = "stop") -> httpx.Response:
        with self.lock:
            self.counted += 1
            self.free_left -= 1
        return httpx.Response(200, json={
            "id": "gen", "choices": [{"finish_reason": finish, "message": {"content": content}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 10},
        })

    def __call__(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.endswith("/models"):
            data = [{"id": m, "supported_parameters": p, "top_provider": {"max_completion_tokens": 65536}} for m, p in MODELS.items()]
            return httpx.Response(200, json={"data": data})
        if path.endswith("/endpoints"):
            model = path.split("/models/", 1)[1].rsplit("/endpoints", 1)[0].replace("%3A", ":")
            down = model == ULTRA
            endpoint = {"provider_name": "P", "status": -5 if down else 0, "uptime_last_5m": 0 if down else 100}
            return httpx.Response(200, json={"data": {"id": model, "endpoints": [endpoint]}})
        if path.endswith("/key"):
            return httpx.Response(200, json={"data": {"free_model_daily_requests": {"remaining": self.free_left}}})
        assert path.endswith("/chat/completions"), path
        return self.chat(json.loads(request.content))

    def chat(self, body: dict) -> httpx.Response:
        model = body["model"]
        with self.lock:
            self.requests[model] += 1
        messages = body["messages"]
        system, prompt = messages[0]["content"], messages[1]["content"]
        rf = body.get("response_format") or {}
        if rf.get("type") == "json_schema":
            name = rf["json_schema"]["name"]
        else:
            name = json.loads(prompt.rsplit("(no prose, no code fences):\n", 1)[1])["title"]
        schema = SCHEMAS[name]
        repair = len(messages) > 2

        if model in (GEMMA_31, GEMMA_26):
            return busy("Google AI Studio")
        if model == GLM:
            return busy("Decart")
        if model == ULTRA:
            return httpx.Response(504, json={"error": {"code": 504, "message": "The operation was aborted"}})
        if model == MUSE:
            if open_objects(rf["json_schema"]["schema"]):
                raw = "'additionalProperties' is required to be supplied and to be false."
                return httpx.Response(400, json={"error": {"code": 400, "message": "Provider returned error", "metadata": {"provider_name": "Google", "raw": raw}}})
            if name == "ReferenceOutput" and self.once("muse stalls"):
                with self.lock:
                    self.counted += 1
                return httpx.Response(200, stream=Padding())
            if name == "AssessmentOutput" and not repair and self.once("muse asks a question"):
                answer = json.loads(self.answer(system, prompt, schema))
                answer["thesis"] = "Should we replace humans with AI?"
                return self.reply(json.dumps(answer))
        if model == LIGHTNING:
            if self.once("lightning runs out of tokens"):
                return self.reply('{"thesis": "half a rep', finish="length")
            return self.reply("Here is my answer:\n```json\n" + self.answer(system, prompt, schema) + "\n```")
        if model == MAIN:
            if self.once("main 504"):
                return httpx.Response(504, json={"error": {"code": 504, "message": "Gateway timeout"}})
            if name == "Verdict":
                return busy("Nvidia")
        return self.reply(self.answer(system, prompt, schema))

    def answer(self, system: str, prompt: str, schema) -> str:
        result = self.scripted.generate(
            system=system, prompt=prompt, schema=schema, effort="high", node="fake", agent_id=MEMBER_BY_PROMPT.get(system)
        )
        return result.output.model_dump_json()


@pytest.fixture
def fake(monkeypatch):
    monkeypatch.setattr(openrouter, "MAX_RATE_LIMIT_WAIT_S", 0.0)  # do not wait between retries
    monkeypatch.setattr(openrouter, "_backoff", lambda attempt: 0.0)
    monkeypatch.setattr(openrouter, "REQUEST_DEADLINE_S", 0.5)
    return FakeOpenRouter()


def test_a_graded_session_survives_every_failure_seen_on_the_free_tier(tmp_path, fake):
    http = httpx.Client(transport=httpx.MockTransport(fake))
    llm = OpenRouterLLM(MAIN, api_key="k", http_client=http, requests_per_minute=10_000)
    app = create_app(tmp_path, llm_factory=lambda keys: (llm, None), replay_speed=0, samples_dir=None)
    client = TestClient(app)

    started = client.post("/api/runs", json={"question": "Should we replace first-line support with AI?", "rounds": 1, "compare": True, "mix_models": True})
    assert started.status_code == 200, started.text
    stream = events(client, f"/api/runs/{started.json()['id']}/events")
    logs = [e["message"] for e in stream if e["type"] == "log"]

    assert not [e for e in stream if e["type"] == "error"], logs
    done = next(e for e in stream if e["type"] == "done")
    # Each member got a model of its own; the Economist's was down, so it never got a request.
    assert stream[0]["planned_models"] == {"optimist": GEMMA_31, "skeptic": GLM, "economist": LIGHTNING, "customer": MUSE}
    assert fake.requests[ULTRA] == 0

    saved = json.loads((tmp_path / "sessions" / f"{done['saved_as']}.json").read_text())
    assert saved["absences"] == []  # every member took part in every step
    assert saved["verdict"]["label"]
    judge = next(c for c in saved["calls"] if c["node"] == "judge")
    assert judge["model"] != MAIN  # the main model was rate-limited for the Judge, so a backup ruled

    comparison = [e for e in stream if e["type"] == "compare"][-1]["comparison"]
    assert comparison["stage"] == "done" and comparison["error"] is None, comparison["error"]
    assert comparison["head_to_head"] and set(comparison["grades"]) == {"single", "council", "council_before"}

    # What the failures cost: free requests used beyond the 24 a graded session plans for.
    assert fake.counted <= 24 + 4, (fake.counted, fake.requests)
    assert any("failed" in m and "using" in m for m in logs)
