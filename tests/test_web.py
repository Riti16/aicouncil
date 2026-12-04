"""The web API: live sessions over server-sent events, replays, evaluations, and quota guards."""

from __future__ import annotations

import json
import threading

import httpx
import pytest
from fastapi.testclient import TestClient

from ai_council import CouncilConfig, run_council
from ai_council.eval import EvalStore, grade_outputs, run_eval
from ai_council.llm import OpenRouterLLM
from ai_council.web.server import create_app
from conftest import ScriptedLLM
from test_eval import SCENARIO


def events(client: TestClient, url: str) -> list[dict]:
    with client.stream("GET", url) as response:
        assert response.status_code == 200
        return [json.loads(line[len("data: "):]) for line in response.iter_lines() if line.startswith("data: ")]


def scripted_app(tmp_path, llm=None, **kw):
    llm = llm or ScriptedLLM()
    kw.setdefault("samples_dir", None)
    return create_app(tmp_path, llm_factory=lambda keys: (llm, None), replay_speed=0, **kw), llm


def test_live_session_streams_every_step_and_is_saved(tmp_path):
    app, _ = scripted_app(tmp_path)
    client = TestClient(app)

    run_id = client.post("/api/runs", json={"question": "Should I launch?", "rounds": 1}).json()["id"]
    stream = events(client, f"/api/runs/{run_id}/events")

    types = [e["type"] for e in stream]
    assert types[0] == "started" and types[-1] == "done"
    assert types.index("frame") < types.index("research") < types.index("position") < types.index("challenges")
    assert types.index("responses") < types.index("verdict")
    positions = {(e["assessment"]["agent_id"], e["assessment"]["round"]) for e in stream if e["type"] == "position"}
    assert positions == {(m, r) for m in ("optimist", "skeptic", "economist", "customer") for r in (0, 1)}

    saved = stream[-1]["saved_as"]
    assert (tmp_path / "sessions" / f"{saved}.json").exists()
    assert saved in [s["name"] for s in client.get("/api/saved").json()]


def test_only_one_live_session_at_a_time(tmp_path):
    release = threading.Event()

    class Slow(ScriptedLLM):
        def generate(self, **kw):
            release.wait(5)
            return super().generate(**kw)

    app, _ = scripted_app(tmp_path, Slow())
    client = TestClient(app)
    first = client.post("/api/runs", json={"question": "Should I launch?", "rounds": 0})
    assert first.status_code == 200
    assert client.post("/api/runs", json={"question": "Another?", "rounds": 0}).status_code == 409
    assert client.get("/api/status").json()["busy"] is True
    release.set()
    assert events(client, f"/api/runs/{first.json()['id']}/events")[-1]["type"] == "done"
    assert client.post("/api/runs", json={"question": "Another?", "rounds": 0}).status_code == 200


def test_replay_reenacts_a_saved_session_in_order(tmp_path):
    result = run_council("Should I launch?", llm=ScriptedLLM(), config=CouncilConfig(max_rounds=1))
    (tmp_path / "session-a.json").write_text(result.model_dump_json())
    (tmp_path / "not-a-session.json").write_text(json.dumps({"hello": "world"}))
    app, _ = scripted_app(tmp_path)
    client = TestClient(app)

    assert [s["name"] for s in client.get("/api/saved").json()] == ["session-a"]  # other JSON is ignored
    stream = events(client, "/api/saved/session-a/events")

    types = [e["type"] for e in stream]
    assert types[0] == "started" and stream[0]["replay"] == "session-a" and types[-1] == "done"
    first_challenge = types.index("challenges")
    assert all(e["assessment"]["round"] == 0 for e in stream[:first_challenge] if e["type"] == "position")
    assert sum(len(e["challenges"]) for e in stream if e["type"] == "challenges") == len(result.challenges)
    assert stream[types.index("verdict")]["verdict"]["label"] == result.verdict.label.value


@pytest.mark.parametrize("name", ["..%2F..%2Fetc%2Fpasswd", "missing"])
def test_unknown_or_unsafe_saved_names_are_refused(tmp_path, name):
    app, _ = scripted_app(tmp_path)
    assert TestClient(app).get(f"/api/saved/{name}/events").status_code == 404


def test_evaluation_endpoint_summarises_a_stored_eval(tmp_path):
    store = EvalStore(tmp_path / "eval" / "pilot")
    run_eval(store, [SCENARIO], ["single", "council_no_debate"], ScriptedLLM())
    grade_outputs(store, [SCENARIO], ScriptedLLM())

    import ai_council.web.server as server

    original = server.load_scenarios
    server.load_scenarios = lambda: [SCENARIO]
    try:
        app, _ = scripted_app(tmp_path)
        client = TestClient(app)
        assert client.get("/api/evals").json() == ["pilot"]
        data = client.get("/api/evals/pilot").json()
    finally:
        server.load_scenarios = original

    assert set(data["summary"]["arms"]) == {"single", "council_no_debate"}
    (row,) = data["scenarios"]
    assert row["id"] == "t1" and set(row["arms"]) == {"single", "council_no_debate"}


def test_live_session_is_refused_when_the_free_quota_cannot_cover_it(tmp_path):
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/key"):
            return httpx.Response(200, json={"data": {"free_model_daily_requests": {"remaining": 5}}})
        raise AssertionError("no model calls should be made")

    llm = OpenRouterLLM("some/model:free", api_key="k", http_client=httpx.Client(transport=httpx.MockTransport(handler)))
    app = create_app(tmp_path, llm_factory=lambda keys: (llm, None), replay_speed=0, samples_dir=None)
    response = TestClient(app).post("/api/runs", json={"question": "Should I launch?", "rounds": 1})
    assert response.status_code == 429 and "Only 5 free" in response.json()["detail"]


def test_page_and_status_are_served(tmp_path):
    app, _ = scripted_app(tmp_path)
    client = TestClient(app)
    assert "AI Council" in client.get("/").text
    script = client.get("/static/app.js")
    assert script.status_code == 200 and script.headers["cache-control"] == "no-cache"
    status = client.get("/api/status").json()
    assert status["model"] == "scripted" and [m["id"] for m in status["members"]] == ["optimist", "skeptic", "economist", "customer"]


def test_sessions_saved_by_earlier_versions_can_still_be_replayed(tmp_path):
    result = run_council("Should I launch?", llm=ScriptedLLM(), config=CouncilConfig(max_rounds=1))
    old = json.loads(result.model_dump_json())
    for a in old["assessments"]:  # Phase 1 files had no evidence citations or debate stats
        for c in a["claims"]:
            del c["evidence_ids"]
    del old["debate"]
    old["verdict"]["claim_rulings"] = [{"claim_id": "OPT-1", "ruling": "amended/weakened", "reason": "r"}]
    (tmp_path / "old-session.json").write_text(json.dumps(old))
    app, _ = scripted_app(tmp_path)
    client = TestClient(app)

    assert [s["name"] for s in client.get("/api/saved").json()] == ["old-session"]
    stream = events(client, "/api/saved/old-session/events")
    verdict = next(e for e in stream if e["type"] == "verdict")["verdict"]
    assert verdict["claim_rulings"][0]["ruling"] == "discounted"
    assert stream[-1]["debate"]["challenges"] == len(result.challenges)


def test_bundled_sample_works_with_no_key(tmp_path):
    def no_key(keys):
        from ai_council.llm import detect_provider

        detect_provider({})  # raises: nothing configured
        raise AssertionError("unreachable")

    client = TestClient(create_app(tmp_path, llm_factory=no_key, replay_speed=0))
    status = client.get("/api/status").json()
    assert status["model"] is None

    samples = [s for s in client.get("/api/saved").json() if s["sample"]]
    assert samples, "the package should ship at least one recorded session"
    stream = events(client, f"/api/saved/{samples[0]['name']}/events")
    assert stream[-1]["type"] == "done" and any(e["type"] == "challenges" for e in stream)
    assert any(name.startswith("sample-") for name in client.get("/api/evals").json())


def test_keys_pasted_into_the_page_are_checked_used_and_never_returned(tmp_path):
    seen = []
    checked = []

    def factory(keys):
        seen.append(dict(keys))
        return ScriptedLLM(), None

    def checker(provider, key):
        checked.append((provider, key))
        return None if key.startswith("good") else "OpenRouter did not accept this key."

    client = TestClient(create_app(tmp_path, llm_factory=factory, key_checker=checker, samples_dir=None, replay_speed=0))

    bad = client.post("/api/keys", json={"provider": "openrouter", "key": "bad-key-123"})
    assert bad.status_code == 400 and "did not accept" in bad.json()["detail"]

    assert client.post("/api/keys", json={"provider": "openrouter", "key": "good-key-456"}).status_code == 200
    status = client.get("/api/status")
    assert status.json()["keys"]["openrouter"] == "page"
    assert "good-key-456" not in status.text  # never echoed back
    assert seen[-1]["openrouter"] == "good-key-456"  # used for model calls

    client.delete("/api/keys/openrouter")
    assert client.get("/api/status").json()["keys"]["openrouter"] in (None, "environment")
    assert not list(tmp_path.rglob("*")) or "good-key-456" not in "".join(p.read_text() for p in tmp_path.rglob("*") if p.is_file())


def test_the_page_allows_at_most_one_debate_round(tmp_path):
    app, llm = scripted_app(tmp_path)
    response = TestClient(app).post("/api/runs", json={"question": "Should I launch?", "rounds": 2})
    assert response.status_code == 422 and llm.calls == []
