"""The web API: live sessions over server-sent events, replays, evaluations, and quota guards."""

from __future__ import annotations

import json
import threading

import httpx
import pytest
from fastapi.testclient import TestClient

from ai_council import CouncilConfig, run_council
from ai_council.eval import EvalStore, grade_outputs, run_eval
from ai_council.llm import DEFAULT_OPENROUTER_MODEL, OpenRouterLLM
from ai_council.web.server import create_app, default_grader, default_member_models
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

    run_id = client.post("/api/runs", json={"question": "Should I launch?", "rounds": 1, "compare": False}).json()["id"]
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



def test_live_session_is_graded_against_a_single_ai_and_the_grading_replays(tmp_path):
    app, llm = scripted_app(tmp_path)
    client = TestClient(app)

    run_id = client.post("/api/runs", json={"question": "Should I launch?", "rounds": 1}).json()["id"]
    stream = events(client, f"/api/runs/{run_id}/events")

    # The council finishes first; the grading of both answers follows.
    types = [e["type"] for e in stream]
    assert types.index("done") < len(types) - 1 and types[-1] == "compare"
    final = stream[-1]["comparison"]
    assert final["stage"] == "done" and final["error"] is None
    assert set(final["answers"]) == set(final["grades"]) == {"single", "council", "council_before"}
    assert final["reference"]["must_consider"] == ["demand", "cost", "a cheap test first"]
    # The single AI answers three times; its most common verdict is graded.
    assert final["costs"]["single"]["requests"] == 3 and len(final["single_votes"]) == 3
    grading_nodes = ("single", "reference", "grade", "pairwise", "judge_before_debate")
    assert final["costs"]["council"]["requests"] == len([c for c in llm.calls if c.node not in grading_nodes])
    # The checklist is written from the question alone, never from either answer.
    (reference_call,) = llm.by_node("reference")
    assert "THESIS-OF" not in reference_call.prompt and "Do not do it yet." not in reference_call.prompt
    # The Judge also rules on the opening statements alone, without the debate.
    (before_call,) = llm.by_node("judge_before_debate")
    (after_call,) = llm.by_node("judge")
    assert "<debate_transcript>" in after_call.prompt and "<debate_transcript>" not in before_call.prompt
    assert "THESIS-OF-optimist" in before_call.prompt and "revised thesis" not in before_call.prompt
    assert len(llm.by_node("grade")) == 3 and len(llm.by_node("pairwise")) == 2
    assert len(final["calls"]) == 10  # LIVE_EXTRA_CALLS

    saved = next(e for e in stream if e["type"] == "done")["saved_as"]
    replay = events(client, f"/api/saved/{saved}/events")
    assert replay[-1]["type"] == "compare" and replay[-1]["comparison"]["stage"] == "done"

def test_only_one_live_session_at_a_time(tmp_path):
    release = threading.Event()

    class Slow(ScriptedLLM):
        def generate(self, **kw):
            release.wait(5)
            return super().generate(**kw)

    app, _ = scripted_app(tmp_path, Slow())
    client = TestClient(app)
    first = client.post("/api/runs", json={"question": "Should I launch?", "rounds": 0, "compare": False})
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
    # The page explains the grading with this scenario's own checklist: one mark per item, per system.
    assert row["checklist"] == SCENARIO.must_consider
    assert all(len(g["coverage"]) == len(SCENARIO.must_consider) for g in row["arms"].values())
    # ...and each system's own answer, to read side by side.
    assert set(row["answers"]) == {"single", "council_no_debate"}
    assert row["answers"]["single"]["requests"] == 1 and row["answers"]["single"]["recommendation"]
    assert data["models"]["grader"] == ["scripted"]


def test_live_session_is_refused_when_the_free_quota_cannot_cover_it(tmp_path):
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/key"):
            return httpx.Response(200, json={"data": {"free_model_daily_requests": {"remaining": 5}}})
        raise AssertionError("no model calls should be made")

    llm = OpenRouterLLM("some/model:free", api_key="k", http_client=httpx.Client(transport=httpx.MockTransport(handler)))
    app = create_app(tmp_path, llm_factory=lambda keys: (llm, None), replay_speed=0, samples_dir=None)
    response = TestClient(app).post("/api/runs", json={"question": "Should I launch?", "rounds": 1})
    detail = response.json()["detail"]
    assert response.status_code == 429 and "5 left, and this session needs up to" in detail
    assert "reset at midnight UTC, in " in detail and "replay a saved session" in detail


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


def test_a_member_whose_model_fails_is_shown_as_absent_and_the_session_finishes(tmp_path):
    class CustomerFails(ScriptedLLM):
        def generate(self, **kw):
            if kw.get("agent_id") == "customer" and kw["node"] == "opening_statement":
                from ai_council import CouncilLLMError
                raise CouncilLLMError("provider error")
            return super().generate(**kw)

    app, _ = scripted_app(tmp_path, CustomerFails())
    client = TestClient(app)
    run_id = client.post("/api/runs", json={"question": "Should I launch?", "rounds": 1, "compare": False}).json()["id"]
    stream = events(client, f"/api/runs/{run_id}/events")

    types = [e["type"] for e in stream]
    assert types[-1] == "done" and types.index("absent") < types.index("round_closed")
    (absent,) = [e["absence"] for e in stream if e["type"] == "absent"]
    assert (absent["agent_id"], absent["step"]) == ("customer", "opening")

    replay = events(client, f"/api/saved/{stream[-1]['saved_as']}/events")
    assert [e["absence"]["agent_id"] for e in replay if e["type"] == "absent"] == ["customer"]


def test_members_can_run_on_their_own_models(tmp_path):
    other = ScriptedLLM()
    other.model = "other/model:free"
    app, _ = scripted_app(tmp_path, members_factory=lambda keys, llm: {"skeptic": other})
    client = TestClient(app)

    run_id = client.post("/api/runs", json={"question": "Should I launch?", "rounds": 1, "compare": False}).json()["id"]
    stream = events(client, f"/api/runs/{run_id}/events")
    assert stream[0]["planned_models"] == {"skeptic": "other/model:free"}
    assert stream[0]["models"] == ["other/model:free", "scripted"]
    assert stream[-1]["member_models"]["skeptic"] == ["other/model:free"]
    assert stream[-1]["planned_models"] == {"skeptic": "other/model:free"}
    openings = {e["assessment"]["agent_id"]: e["assessment"]["model"] for e in stream if e["type"] == "position" and e["assessment"]["round"] == 0}
    assert openings["skeptic"] == "other/model:free" and openings["optimist"] == "scripted"

    replay = events(client, f"/api/saved/{stream[-1]['saved_as']}/events")
    assert replay[0]["member_models"]["skeptic"] == ["other/model:free"]
    assert replay[0]["planned_models"] == {"skeptic": "other/model:free"}

    # Unticked, every member uses the main model.
    run_id = client.post("/api/runs", json={"question": "Should I launch?", "rounds": 0, "compare": False, "mix_models": False}).json()["id"]
    assert events(client, f"/api/runs/{run_id}/events")[0]["planned_models"] == {}


def openrouter_listing(listed: list[str], down: tuple[str, ...] = ()) -> OpenRouterLLM:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": m} for m in listed]})
        if request.url.path.endswith("/endpoints"):  # OpenRouter's public status for one model
            model = request.url.path.split("/models/", 1)[1].rsplit("/endpoints", 1)[0].replace("%3A", ":")
            status = -5 if model in down else 0
            return httpx.Response(200, json={"data": {"id": model, "endpoints": [{"provider_name": "P", "status": status}]}})
        raise AssertionError("no model calls should be made")

    return OpenRouterLLM("nvidia/nemotron-3.5-super-vl:free", api_key="k", http_client=httpx.Client(transport=httpx.MockTransport(handler)))


def test_mixed_models_and_the_grader_are_picked_from_todays_free_list():
    llm = openrouter_listing(
        ["nvidia/nemotron-3.5-super-vl:free", "z-ai/glm-5.3:free", "google/gemma-4-26b-a4b-it:free", "nvidia/nemotron-3.5-lightning:free"]
    )
    members = default_member_models({}, llm)
    # The Optimist and the Economist get a later choice; the Customer's models are not listed
    # today or already taken, so it keeps the main one.
    assert {k: m.model for k, m in members.items()} == {
        "optimist": "google/gemma-4-26b-a4b-it:free",
        "skeptic": "z-ai/glm-5.3:free",
        "economist": "nvidia/nemotron-3.5-lightning:free",
    }
    assert members["skeptic"].rate_limiter is llm.rate_limiter
    grader = default_grader({}, llm)
    assert grader.model == "nvidia/nemotron-3.5-lightning:free" and grader.clients[0].rate_limiter is llm.rate_limiter
    assert grader.models == ["nvidia/nemotron-3.5-lightning:free", "z-ai/glm-5.3:free", "google/gemma-4-26b-a4b-it:free"]


def test_no_two_members_and_no_member_and_the_judge_share_a_model():
    from ai_council.config import MIXED_MEMBER_MODELS

    firsts = [models[0] for models in MIXED_MEMBER_MODELS.values()]
    assert len(set(firsts)) == len(firsts) and DEFAULT_OPENROUTER_MODEL not in firsts

    # Lightning is not listed and the Optimist already has the Economist's last choice,
    # so the Economist keeps the main model rather than sharing the Optimist's.
    llm = openrouter_listing(["nvidia/nemotron-3.5-super-vl:free", "google/gemma-4-26b-a4b-it:free"])
    assert {k: m.model for k, m in default_member_models({}, llm).items()} == {"optimist": "google/gemma-4-26b-a4b-it:free"}

    # When it is listed, the Economist gets the strongest free model, which is not the Judge's.
    llm = openrouter_listing(["nvidia/nemotron-3.5-super-vl:free", "nvidia/nemotron-3-ultra-550b-a55b:free", "nvidia/nemotron-3.5-lightning:free"])
    assert default_member_models({}, llm)["economist"].model == "nvidia/nemotron-3-ultra-550b-a55b:free"


def test_a_model_openrouter_reports_down_is_skipped():
    from ai_council.web.server import main_chain

    every = [
        "nvidia/nemotron-3.5-super-vl:free", "nvidia/nemotron-3-ultra-550b-a55b:free", "nvidia/nemotron-3.5-lightning:free",
        "meta/muse-ember-1.1:free", "google/gemma-4-26b-a4b-it:free", "z-ai/glm-5.3:free",
    ]
    assert default_member_models({}, openrouter_listing(every))["economist"].model == "nvidia/nemotron-3-ultra-550b-a55b:free"
    llm = openrouter_listing(every, down=("nvidia/nemotron-3-ultra-550b-a55b:free",))
    assert default_member_models({}, llm)["economist"].model == "nvidia/nemotron-3.5-lightning:free"

    # The main model has backups; one that is down is left out.
    main = main_chain(openrouter_listing(every, down=("nvidia/nemotron-3.5-lightning:free",)))
    assert main.models == ["nvidia/nemotron-3.5-super-vl:free", "meta/muse-ember-1.1:free"]
    main = main_chain(openrouter_listing(every, down=("nvidia/nemotron-3.5-super-vl:free",)))
    assert main.models == ["nvidia/nemotron-3.5-lightning:free", "meta/muse-ember-1.1:free"]


def test_status_shows_which_model_each_member_will_use(tmp_path):
    from ai_council import CouncilLLMError

    def no_key(keys):
        raise CouncilLLMError("no key")

    app = create_app(tmp_path, llm_factory=no_key, replay_speed=0, samples_dir=None)
    status = TestClient(app).get("/api/status").json()
    assert status["model"] is None and status["main_model"] == "nvidia/nemotron-3.5-super-vl:free"
    assert status["mix_plan"]["skeptic"] == "z-ai/glm-5.3:free" and set(status["mix_plan"]) == {"optimist", "skeptic", "economist", "customer"}

    # With a key, the plan is what OpenRouter lists today.
    other = ScriptedLLM()
    other.model = "other/model:free"
    app, _ = scripted_app(tmp_path, members_factory=lambda keys, llm: {"customer": other})
    status = TestClient(app).get("/api/status").json()
    assert status["can_mix"] is False and "mix_plan" not in status  # the scripted model is not OpenRouter



def test_without_a_debate_there_is_no_before_and_after(tmp_path):
    app, llm = scripted_app(tmp_path)
    client = TestClient(app)
    run_id = client.post("/api/runs", json={"question": "Should I launch?", "rounds": 0}).json()["id"]
    final = events(client, f"/api/runs/{run_id}/events")[-1]["comparison"]
    assert set(final["grades"]) == {"single", "council"} and not llm.by_node("judge_before_debate")


@pytest.mark.parametrize(
    ("votes", "picked"),
    [
        (["no_go", "no_go", "go"], "no_go"),  # the most common verdict
        (["go", "conditional_go", "no_go"], "conditional_go"),  # all differ: the middle one
        (["go", "no_go", "insufficient_information"], "insufficient_information"),
        (["go"], "go"),  # only one try came back
    ],
)
def test_the_single_ais_verdict_is_its_most_common_one(votes, picked):
    from ai_council.eval.live import pick_verdict
    from ai_council.schemas import VerdictLabel

    assert pick_verdict([VerdictLabel(v) for v in votes]) == VerdictLabel(picked)


def test_each_member_and_the_grader_fall_back_through_other_free_models():
    from ai_council.config import MIXED_MEMBER_MODELS
    from ai_council.eval.live import GRADER_MODELS
    from ai_council.llm import FallbackLLM

    every = {m for models in MIXED_MEMBER_MODELS.values() for m in models} | set(GRADER_MODELS)
    llm = openrouter_listing(sorted(every))
    members = default_member_models({}, llm)
    own = {k: m.model for k, m in members.items()}
    assert own == {k: models[0] for k, models in MIXED_MEMBER_MODELS.items()}
    for agent_id, member in members.items():
        assert isinstance(member, FallbackLLM)
        # Its own model first, then the rest of its list; never the main model, never another member's own.
        assert member.models[0] == own[agent_id]
        others = set(own.values()) - {own[agent_id]}
        assert len(member.models) > 1 and not (set(member.models[1:]) & (others | {llm.model}))
        assert all(c.attempts == 2 and c.rate_limiter is llm.rate_limiter for c in member.clients)

    grader = default_grader({}, llm)
    assert isinstance(grader, FallbackLLM) and grader.models == [m for m in GRADER_MODELS if m != llm.model]


def test_grading_carries_on_when_the_first_grader_model_fails(tmp_path):
    from ai_council import CouncilLLMError
    from ai_council.llm import FallbackLLM

    class Busy:
        model = "busy/grader:free"

        def generate(self, **kw):
            raise CouncilLLMError("OpenRouter error 429: Provider returned error")

    app, llm = scripted_app(tmp_path, grader_factory=lambda keys, llm: FallbackLLM([Busy(), llm], name="The grader"))
    client = TestClient(app)
    run_id = client.post("/api/runs", json={"question": "Should I launch?", "rounds": 1}).json()["id"]
    stream = events(client, f"/api/runs/{run_id}/events")

    final = stream[-1]["comparison"]
    assert final["stage"] == "done" and final["error"] is None and final["grader_model"] == "scripted"
    assert any("The grader: busy/grader:free failed" in e["message"] for e in stream if e["type"] == "log")


def test_when_every_grader_model_is_busy_the_grading_waits_and_tries_again(tmp_path, monkeypatch):
    from ai_council import CouncilLLMError
    from ai_council.llm import FallbackLLM

    class BusyOnce:
        model = "busy/grader:free"
        calls = 0

        def generate(self, **kw):
            BusyOnce.calls += 1
            if BusyOnce.calls == 1:
                raise CouncilLLMError("OpenRouter error 429: temporarily rate-limited upstream")
            return llm.generate(**kw)

    app, llm = scripted_app(tmp_path, grader_factory=lambda keys, llm: FallbackLLM([BusyOnce()], name="The grader"))
    client = TestClient(app)
    run_id = client.post("/api/runs", json={"question": "Should I launch?", "rounds": 1}).json()["id"]
    stream = events(client, f"/api/runs/{run_id}/events")

    assert stream[-1]["comparison"]["stage"] == "done"
    assert any("every model is busy" in e["message"] for e in stream if e["type"] == "log")
