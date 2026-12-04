"""Phase 3 evaluation harness: arms, resumable runs, blind grading, reporting and human review."""

from __future__ import annotations

import csv
import json

import pytest

from ai_council.eval import ARMS, EvalStore, grade, grade_outputs, load_scenarios, make_arm, run_eval, summarize
from ai_council.eval.arms import ArmResult, Decision, calls_per_run
from ai_council.eval.grading import Coverage, Grade, ItemCoverage, PairwiseResult, compare
from ai_council.eval.human import export_review, import_review
from ai_council.eval.report import render_markdown
from ai_council.eval.scenarios import Scenario, Trap, TrapKind
from ai_council.llm import CouncilLLMError
from ai_council.schemas import LLMCall, VerdictLabel
from conftest import ScriptedLLM

SCENARIO = Scenario(
    id="t1",
    category="business",
    question="Should we expand to Germany?",
    context="Survey of 40 followers says 85% would buy.",
    must_consider=["sample bias", "regulation", "logistics"],
    acceptable_labels=[VerdictLabel.NO_GO, VerdictLabel.INSUFFICIENT_INFORMATION],
    traps=[Trap(kind=TrapKind.MISLEADING_STATISTIC, description="40 self-selected followers")],
)
PLAIN = SCENARIO.model_copy(update={"id": "t2", "traps": []})


def test_built_in_benchmark_loads_and_selects_by_id():
    scenarios = load_scenarios()
    assert len(scenarios) >= 12 and len({s.id for s in scenarios}) == len(scenarios)
    assert any(s.traps for s in scenarios)
    assert [s.id for s in load_scenarios(ids=["s04-germany-survey"])] == ["s04-germany-survey"]
    with pytest.raises(ValueError, match="Unknown scenario"):
        load_scenarios(ids=["nope"])


@pytest.mark.parametrize("arm", ARMS)
def test_each_arm_returns_a_decision_and_stays_within_its_call_budget(arm):
    llm = ScriptedLLM()
    decision, calls, debate = make_arm(arm, llm)(SCENARIO.question, SCENARIO.context)

    assert isinstance(decision, Decision)
    assert len(calls) <= calls_per_run(arm)  # the budget planner never under-estimates
    assert "research" not in [c.node for c in llm.calls]  # no arm gets web evidence the others lack
    assert (debate is not None) == arm.startswith("council")
    if arm == "council":
        assert len(calls) == calls_per_run(arm)  # every member challenged: the bound is exact


def test_deliberate_arm_differs_from_single_only_in_instructions_and_effort():
    single, deliberate = ScriptedLLM(), ScriptedLLM()
    make_arm("single", single)(SCENARIO.question, None)
    make_arm("deliberate", deliberate)(SCENARIO.question, None)
    (s,), (d,) = single.calls, deliberate.calls
    assert s.prompt == d.prompt
    assert d.system.startswith(s.system) and "four deliberately different perspectives" in d.system
    assert (s.effort, d.effort) == ("high", "xhigh")


class QuotaAfter(ScriptedLLM):
    """Fails with an exhausted quota once ``limit`` calls have been made."""

    def __init__(self, limit: int, **kw):
        super().__init__(**kw)
        self.limit = limit

    def generate(self, **kw):
        if len(self.calls) >= self.limit:
            raise CouncilLLMError("daily quota", quota_exhausted=True)
        return super().generate(**kw)


def test_quota_pauses_the_run_and_a_rerun_resumes_without_repeating_work(tmp_path):
    store = EvalStore(tmp_path)
    arms = ["single", "deliberate"]

    first = run_eval(store, [SCENARIO, PLAIN], arms, QuotaAfter(limit=3))
    assert first.paused and first.completed == 3
    assert len(store.outputs()) == 3

    llm = ScriptedLLM()
    second = run_eval(store, [SCENARIO, PLAIN], arms, llm)
    assert not second.paused and second.completed == 1 and len(llm.calls) == 1
    assert sorted(r.key for r in store.outputs()) == [
        ("t1", "deliberate", 0), ("t1", "single", 0), ("t2", "deliberate", 0), ("t2", "single", 0)
    ]


def test_failed_runs_are_recorded_and_retried_only_on_request(tmp_path):
    store = EvalStore(tmp_path)
    broken = ScriptedLLM(outputs={"SingleAnalysis": lambda p: (_ for _ in ()).throw(CouncilLLMError("bad json"))})
    status = run_eval(store, [SCENARIO], ["single"], broken)
    assert status.failed == 1 and store.outputs()[0].error == "bad json"

    assert run_eval(store, [SCENARIO], ["single"], ScriptedLLM()).completed == 0
    assert run_eval(store, [SCENARIO], ["single"], ScriptedLLM(), retry_errors=True).completed == 1
    assert store.outputs()[0].error is None


def test_budget_guard_pauses_before_a_run_that_would_not_fit(tmp_path):
    llm = ScriptedLLM()
    asked = []
    status = run_eval(
        EvalStore(tmp_path), [SCENARIO], ["single", "council"], llm, can_afford=lambda calls: asked.append(calls) or calls < 14
    )
    assert status.paused and "14 calls" in status.reason
    assert asked == [1, 14]
    assert [c.node for c in llm.calls] == ["single"]


def test_no_debate_arm_reuses_the_council_opening_statements(tmp_path):
    from ai_council.eval import plan_calls

    store = EvalStore(tmp_path)
    arms = ["council_no_debate", "council"]
    assert plan_calls([SCENARIO], arms, 1, store=store)["per_arm"] == {"council_no_debate": 1, "council": 14}

    llm = ScriptedLLM()
    asked = []
    status = run_eval(store, [SCENARIO], arms, llm, can_afford=lambda calls: asked.append(calls) or True)

    assert status.completed == 2 and asked == [15]
    nodes = [c.node for c in llm.calls]
    assert nodes.count("opening_statement") == 4 and nodes.count("judge") == 2 and len(nodes) == 15
    no_debate_judge = llm.by_node("judge")[-1].prompt
    assert "<debate_transcript>" not in no_debate_judge and 'round="1"' not in no_debate_judge

    results = {r.arm: r for r in store.outputs()}
    shared = [c.request_id for c in results["council"].calls if c.node in ("frame_problem", "opening_statement")]
    assert [c.node for c in results["council_no_debate"].calls].count("opening_statement") == 4
    assert results["council_no_debate"].calls[-1].node == "judge"  # its own ruling, on the shared openings
    assert results["council_no_debate"].debate is None and results["council"].debate.challenges == 4
    assert len(shared) == 5


def test_no_debate_arm_runs_on_its_own_when_the_council_is_not_being_run(tmp_path):
    llm = ScriptedLLM()
    run_eval(EvalStore(tmp_path), [SCENARIO], ["council_no_debate"], llm)
    assert [c.node for c in llm.calls].count("opening_statement") == 4 and len(llm.calls) == 6


def test_grading_is_blind_and_scores_against_the_reference():
    llm = ScriptedLLM()
    decision, _, _ = make_arm("council", ScriptedLLM())(SCENARIO.question, SCENARIO.context)
    g = grade(llm, SCENARIO, "council", 0, decision)

    (call,) = llm.calls
    for leak in ("council", "Optimist", "Skeptic", "debate", "THESIS-OF"):
        assert leak not in call.prompt
    assert "1. sample bias" in call.prompt and "40 self-selected followers" in call.prompt
    assert g.risk_recall == pytest.approx((1 + 0.5 + 0) / 3)  # item 3 omitted by the grader counts as missed
    assert g.trap_detected is True
    assert g.decision_usefulness == 5  # clamped
    assert g.label_acceptable == (decision.label in SCENARIO.acceptable_labels)


def test_trap_and_facts_are_only_scored_when_they_exist():
    single, _ = make_arm("single", ScriptedLLM())(PLAIN.question, None)[:2]
    llm = ScriptedLLM()
    g = grade(llm, PLAIN, "single", 0, single)
    assert g.trap_detected is None  # no planted flaw, whatever the grader said
    assert g.facts_checked == 1 and g.facts_likely_false == 1  # the out-of-range fact check (9) is ignored
    assert "1. a fact" in llm.calls[0].prompt and "an assumption" not in llm.calls[0].prompt


@pytest.mark.parametrize(
    ("first", "second", "winner"),
    [("A", "B", "council"), ("A", "A", "tie"), ("tie", "tie", "tie")],
    ids=["consistent", "position-bias", "tie"],
)
def test_pairwise_needs_the_same_winner_in_both_orders(first, second, winner):
    from ai_council.eval.grading import PairwiseOutput, Preference

    answers = iter([first, second])
    llm = ScriptedLLM(outputs={"PairwiseOutput": lambda p: PairwiseOutput(reason="r", better=Preference(next(answers)))})
    d = make_arm("single", ScriptedLLM())(SCENARIO.question, None)[0]
    assert compare(llm, SCENARIO, 0, "council", d, "single", d).winner == winner


def _grade(sid, arm, rep, recall, quality=3, acceptable=True):
    return Grade(
        scenario_id=sid, arm=arm, repeat=rep, risk_recall=recall, trap_detected=None, label_acceptable=acceptable,
        reasoning_quality=quality, decision_usefulness=3, facts_checked=0, facts_likely_false=0, decision_words=100,
        coverage=[ItemCoverage(item=1, coverage=Coverage.COVERED, evidence="")], fact_checks=[], comments="",
        call=LLMCall(node="grade", model="m"),
    )


def _output(sid, arm, rep, label=VerdictLabel.NO_GO, error=None):
    decision = None if error else Decision(
        label=label, confidence=0.5, recommendation="r", rationale="r", key_risks=[], trade_offs=[],
        uncertainties=[], verdict_would_change_if=[], next_steps=[],
    )
    calls = [] if error else [LLMCall(node="x", model="m", input_tokens=10, output_tokens=5)]
    return ArmResult(scenario_id=sid, arm=arm, repeat=rep, decision=decision, error=error, calls=calls)


def test_report_pairs_by_scenario_and_averages_repeats_first():
    scenarios = [SCENARIO, PLAIN]
    outputs = [
        _output("t1", "single", 0), _output("t1", "single", 1, label=VerdictLabel.GO),
        _output("t2", "single", 0),
        _output("t1", "council", 0), _output("t2", "council", 0), _output("t2", "council", 1, error="boom"),
    ]
    grades = [
        _grade("t1", "single", 0, 0.2), _grade("t1", "single", 1, 0.4),  # scenario mean 0.3
        _grade("t2", "single", 0, 0.5),
        _grade("t1", "council", 0, 0.6), _grade("t2", "council", 0, 0.9),
    ]
    summary = summarize(scenarios, outputs, grades, [PairwiseResult(scenario_id="t1", repeat=0, arm_a="council", arm_b="single", winner="council", calls=[])])

    single, council = summary["arms"]["single"], summary["arms"]["council"]
    assert single["risk_recall"] == pytest.approx((0.3 + 0.5) / 2, abs=1e-3)
    assert single["label_consistency"] == pytest.approx(0.5)  # t1 repeats disagreed
    assert council["failure_rate"] == pytest.approx(1 / 3, abs=1e-3)
    diff = summary["paired_vs_baseline"]["council"]["risk_recall"]
    assert diff["n"] == 2 and diff["mean_diff"] == pytest.approx(((0.6 - 0.3) + (0.9 - 0.5)) / 2)
    assert summary["head_to_head"]["council vs single"]["council"] == 1

    markdown = render_markdown(summary)
    assert "not been reviewed by a person" in markdown and "Fewer than 10 paired scenarios" in markdown


def test_human_review_round_trip_unblinds_and_measures_agreement(tmp_path):
    store = EvalStore(tmp_path)
    run_eval(store, [SCENARIO], ["single", "deliberate"], ScriptedLLM())
    grade_outputs(store, [SCENARIO], ScriptedLLM())

    paths = export_review(store, [SCENARIO])
    sheet = paths["sheet"].read_text()
    assert "Analysis A" in sheet and "Analysis B" in sheet
    assert "single" not in sheet and "deliberate" not in sheet  # blinded
    key = json.loads(paths["key"].read_text())["t1"]

    with paths["csv"].open() as f:
        rows = list(csv.DictReader(f))
    for row in rows:  # the reviewer scores the deliberate arm higher than the model grader did
        better = key[row["letter"]] == "deliberate"
        row.update(items_covered="3" if better else "1.5", trap_detected="yes", reasoning_quality="5" if better else "4", decision_usefulness="5")
    with paths["csv"].open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    result = import_review(store, [SCENARIO])
    assert result["human_by_arm"]["deliberate"]["risk_recall"] == pytest.approx(1.0)
    assert result["human_by_arm"]["single"]["risk_recall"] == pytest.approx(0.5)
    assert result["model_vs_human"]["trap_detected"] == {"n": 2, "agreement": 1.0}
    assert result["model_vs_human"]["reasoning_quality"]["mean_abs_diff"] == pytest.approx(0.5)
