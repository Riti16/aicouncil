"""The statistical tools: formula safety, the statistics themselves, and how they run inside the
council (as graph steps that make no model calls)."""

from __future__ import annotations

import math

import pytest

from ai_council.agents.specs import COUNCIL_MEMBERS
from ai_council.config import CouncilConfig
from ai_council.council import estimate_calls, load_council_result, run_council
from ai_council.schemas import (
    AgentAssessment,
    DataKind,
    DataPoint,
    DecisionModel,
    EstimateOutput,
    Stance,
    Variable,
)
from ai_council.tools import check_model, fix_counts, fmt, run_data_checks, run_simulation
from ai_council.tools import data_checks, simulation
from ai_council.tools.formula import FormulaError, compile_formula, parse
from ai_council.web.events import replay_events, update_events
from conftest import ScriptedLLM, concede_and_withdraw, revision

NAMES = {m.id: m.name for m in COUNCIL_MEMBERS}


def variable(name, low, likely, high, unit="USD"):
    return Variable(name=name, description=name, unit=unit, low=low, likely=likely, high=high)


def profit_model(**overrides) -> DecisionModel:
    data = dict(
        applicable=True,
        outcome="first-year profit",
        unit="USD",
        formula="customers * price - costs",
        threshold=0,
        variables=[
            variable("customers", 100, 400, 1000, unit="customers"),
            variable("price", 50, 100, 150),
            variable("costs", 20_000, 30_000, 60_000),
        ],
    )
    data.update(overrides)
    return DecisionModel(**data)


def estimate(name, low, likely, high):
    return EstimateOutput(variable=name, low=low, likely=likely, high=high, basis="my reasoning")


def position(agent_id, estimates=(), round=0):
    return AgentAssessment(
        agent_id=agent_id, round=round, thesis="t", stance=Stance.CONDITIONAL, confidence=0.5, claims=[],
        risks=[], conditions=[], would_change_my_mind=[], open_questions=[], recommendation="r",
        estimates=list(estimates),
    )


# --------------------------------------------------------------------------- formula


def test_formula_does_plain_arithmetic():
    f = compile_formula("a * b - max(c, 2) + abs(-1) + a ^ 2", {"a", "b", "c"})
    assert f({"a": 3, "b": 4, "c": 1}) == 3 * 4 - 2 + 1 + 9


@pytest.mark.parametrize(
    "formula",
    [
        "__import__('os').system('echo hi')",
        "a.__class__",
        "a[0]",
        "open('x')",
        "a if b else c",
        "a < b",
        "'text'",
        "lambda: 1",
        "unknown_name * 2",
        "a <= b",
        "",
    ],
)
def test_formula_rejects_anything_but_arithmetic(formula):
    with pytest.raises(FormulaError):
        parse(formula, {"a", "b", "c"})


def test_formula_accepts_the_notation_models_write():
    # A live run failed on a formula like this: an "outcome =" prefix, × and − signs, $ and %.
    f = compile_formula("net_savings = tickets × share × (human − ai) − $setup + 50% * MAX(bonus, 0)",
                        {"tickets", "share", "human", "ai", "setup", "bonus"})
    values = {"tickets": 60_000, "share": 0.55, "human": 6, "ai": 0.8, "setup": 90_000, "bonus": 10}
    assert f(values) == pytest.approx(60_000 * 0.55 * 5.2 - 90_000 + 5)


def test_failed_arithmetic_is_nan_not_a_crash():
    assert math.isnan(compile_formula("a / b", {"a", "b"})({"a": 1, "b": 0}))
    assert math.isnan(compile_formula("a ** 9999", {"a"})({"a": 10}))  # overflow, not a huge integer
    assert math.isnan(compile_formula("a ** 0.5", {"a"})({"a": -4}))  # complex result


# --------------------------------------------------------------------------- statistics


@pytest.mark.parametrize(
    ("rate", "n", "source", "expected"),
    [
        (41, 60, "In a pilot, 41 of 60 customers rated it good.", 41 / 60),  # a count, as a live run copied it
        (130, 4200, "130 out of 4,200 visitors converted", 130 / 4200),
        (41, 60, "41% of 60 users said yes", 41),  # a real percentage stays as it is
        (0.68, 60, "41 of 60", 0.68),  # already a fraction
    ],
)
def test_counts_copied_as_rates_are_turned_into_fractions(rate, n, source, expected):
    point = DataPoint(label="pilot", kind=DataKind.PROPORTION, rate_a=rate, n_a=n, rate_b=0, n_b=0)
    assert fix_counts(point, source).rate_a == pytest.approx(expected)


def test_wilson_interval_matches_the_textbook_value():
    low, high = data_checks.wilson_interval(0.4, 50)
    assert low == pytest.approx(0.276, abs=0.001) and high == pytest.approx(0.538, abs=0.001)


def test_ab_test_significance_and_sample_size():
    diff, low, high, p = data_checks.two_proportion_test(0.10, 1000, 0.13, 1000)
    assert diff == pytest.approx(0.03)
    assert p == pytest.approx(0.035, abs=0.002)  # z = 2.10
    assert low > 0
    n = data_checks.sample_size_per_group(0.05, 0.06)
    assert 8000 < n < 8300  # standard result for 5% vs 6% at 80% power


def test_data_checks_produce_computed_facts_and_skip_bad_numbers():
    points = [
        DataPoint(label="survey: would pay", kind=DataKind.PROPORTION, rate_a=40, n_a=50, rate_b=0, n_b=0),  # percent
        DataPoint(label="broken", kind=DataKind.PROPORTION, rate_a=0.3, n_a=0, rate_b=0, n_b=0),
        DataPoint(label="checkout test", kind=DataKind.AB_TEST, rate_a=0.05, n_a=2000, rate_b=0.055, n_b=2000),
    ]
    results, facts = run_data_checks(points, first_fact=1)
    assert [r.label for r in results] == ["survey: would pay", "checkout test"]
    assert [f.id for f in facts] == ["N-1", "N-2"] and all(f.computed for f in facts)
    assert results[0].rate_a == 0.4 and "28% to 54% (about ±13 points)" in facts[0].statement
    assert "not statistically significant" in facts[1].statement


def test_simulation_is_reproducible_and_reads_the_distribution_correctly():
    f = compile_formula("x", {"x"})
    a = simulation.simulate(f, {"x": (0, 1, 2)}, scenarios=4000)
    b = simulation.simulate(f, {"x": (0, 1, 2)}, scenarios=4000)
    assert a == b  # fixed seed
    assert all(0 <= v <= 2 for v in a)
    d = simulation.summarize(a, threshold=1)
    assert d.p50 == pytest.approx(1, abs=0.05) and d.chance_meets_threshold == pytest.approx(0.5, abs=0.03)


def test_tornado_ranks_drivers_and_finds_break_even():
    f = compile_formula("10 * x - y", {"x", "y"})
    drivers = simulation.tornado(f, {"x": (0, 5, 10), "y": (40, 50, 60)}, threshold=0)
    assert [d.variable for d in drivers] == ["x", "y"]  # x swings 100, y swings 20
    assert drivers[0].break_even == pytest.approx(5)  # 10x - 50 = 0
    assert drivers[1].break_even is None or drivers[1].break_even == pytest.approx(50)


def test_check_model_explains_why_it_cannot_simulate():
    assert check_model(DecisionModel.none()) == (None, "this decision has no quantities to model")
    _, note = check_model(profit_model(formula="customers * price - import_os"))
    assert "not one of the variables" in note
    model, note = check_model(profit_model(variables=[*profit_model().variables, variable("unused", 1, 2, 3)]))
    assert note is None and [v.name for v in model.variables] == ["customers", "price", "costs"]
    reordered, _ = check_model(profit_model(variables=[variable("customers", 900, 100, 400), *profit_model().variables[1:]]))
    assert (reordered.variables[0].low, reordered.variables[0].likely, reordered.variables[0].high) == (100, 400, 900)


def test_simulation_uses_each_members_own_numbers():
    model, _ = check_model(profit_model())
    positions = [
        position("optimist", [estimate("customers", 800, 1500, 3000)]),
        position("skeptic", [estimate("customers", 50, 150, 300)]),
        position("economist"),
    ]
    result, facts = run_simulation(model, positions, 0, NAMES, first_fact=3, scenarios=2000)
    chance = {m.agent_id: m.distribution.chance_meets_threshold for m in result.members}
    assert chance["optimist"] > chance["economist"] > chance["skeptic"]
    assert result.members[2].own_variables == []
    assert result.combined.scenarios == 6000
    assert [f.id for f in facts] == ["N-3", "N-4", "N-5"] == result.fact_ids
    assert "Optimist" in facts[1].statement and "customers" in facts[2].statement
    assert result.drivers[0].variable == "customers"


def test_fmt_keeps_numbers_short():
    assert fmt(-34_800, "USD") == "-$34.8k"
    assert fmt(1_250_000, "USD") == "$1.25M"
    assert fmt(0.0312, "fraction") == "0.0312"
    assert fmt(6944, "users") == "6,944 users"


# --------------------------------------------------------------------------- inside the council


def numeric_llm(**kw) -> ScriptedLLM:
    return ScriptedLLM(
        decision_model=profit_model(),
        data_points=[DataPoint(label="survey", kind=DataKind.PROPORTION, rate_a=0.3, n_a=40, rate_b=0, n_b=0)],
        estimates={"optimist": [estimate("customers", 800, 1500, 3000)], "skeptic": [estimate("customers", 50, 150, 300), estimate("nonsense", 1, 2, 3)]},
        **kw,
    )


def test_tools_make_no_model_requests_and_feed_the_ledger():
    llm = numeric_llm()
    result = run_council("Launch?", llm=llm, config=CouncilConfig(research=False, max_rounds=0))
    assert len(llm.calls) == estimate_calls(CouncilConfig(research=False, max_rounds=0))  # 6, same as before
    assert [c.label for c in result.numbers.data_checks] == ["survey"]
    assert len(result.numbers.rounds) == 1 and result.numbers.rounds[0].round == 0
    assert [f.id for f in result.facts] == ["N-1", "N-2", "N-3", "N-4"]
    skeptic = result.final_positions()["skeptic"]
    assert [e.variable for e in skeptic.estimates] == ["customers"]  # unknown variable dropped

    opening = llm.by_node("opening_statement")[0].prompt
    assert "<decision_model>" in opening and "customers * price - costs" in opening
    assert "[N-1] (computed by code)" in opening  # the data check is in the ledger before the openings
    assert "[N-2]" not in opening  # the simulation runs after them
    judge = llm.by_node("judge")[0].prompt
    assert all(f"[N-{i}] (computed by code)" in judge for i in range(1, 5))
    assert "Estimates (low / likely / high)" in judge


def test_debate_reruns_the_simulation_only_when_estimates_change():
    def revise_numbers(agent_id, challenge_ids, targets):
        if agent_id == "optimist":
            return revision(
                responses=[(cid, "concede") for cid in challenge_ids],
                persuaded_by=challenge_ids,
                estimates=[estimate("customers", 300, 700, 1200)],
            )
        return concede_and_withdraw(agent_id, challenge_ids, targets)

    llm = numeric_llm(revision=revise_numbers)
    result = run_council("Launch?", llm=llm, config=CouncilConfig(research=False, max_rounds=1))
    assert [r.round for r in result.numbers.rounds] == [0, 1]
    optimist = result.final_positions()["optimist"]
    assert optimist.revised_estimates == ["customers"] and optimist.estimates[0].likely == 700
    before, after = (r.members[0].distribution.chance_meets_threshold for r in result.numbers.rounds)
    assert after < before
    cross = llm.by_node("cross_examine")[0].prompt
    assert "[N-2] (computed by code) Simulation after the opening statements" in cross

    unchanged = run_council("Launch?", llm=numeric_llm(), config=CouncilConfig(research=False, max_rounds=1))
    assert [r.round for r in unchanged.numbers.rounds] == [0]


def test_questions_without_numbers_skip_the_tools():
    llm = ScriptedLLM()
    result = run_council("Should I dye my hair blue?", llm=llm, config=CouncilConfig(research=False, max_rounds=0))
    assert result.numbers.model is None and result.numbers.note == "this decision has no quantities to model"
    assert result.facts == [] and result.numbers.rounds == []
    assert "<decision_model>" not in llm.by_node("opening_statement")[0].prompt


def test_a_bad_formula_is_reported_not_run():
    llm = ScriptedLLM(decision_model=profit_model(formula="customers.__class__"))
    result = run_council("Launch?", llm=llm, config=CouncilConfig(research=False, max_rounds=0))
    assert result.numbers.model is None and "could not be used" in result.numbers.note
    assert "<decision_model>" not in llm.by_node("opening_statement")[0].prompt


def test_numbers_reach_the_browser_live_and_in_replays():
    events = []
    result = run_council(
        "Launch?", llm=numeric_llm(), config=CouncilConfig(research=False, max_rounds=0),
        on_update=lambda node, update: events.extend(update_events(node, update)),
    )
    live = [e for e in events if e["type"] == "numbers"]
    assert [len(e["numbers"]["rounds"]) for e in live] == [0, 1]
    assert [f["id"] for e in live for f in e["facts"]] == ["N-1", "N-2", "N-3", "N-4"]

    replayed = [e for _, e in replay_events(load_council_result(result.model_dump_json()), "x") if e["type"] == "numbers"]
    assert [len(e["numbers"]["rounds"]) for e in replayed] == [0, 1]
    assert [f["id"] for e in replayed for f in e["facts"]] == ["N-1", "N-2", "N-3", "N-4"]


def test_old_saved_sessions_still_load():
    from pathlib import Path

    sample = Path(__file__).parent / "fixtures/old-format-session.json"  # recorded before numbers and facts existed
    result = load_council_result(sample.read_text())
    assert result.numbers is None and result.facts == []
    assert result.frame.decision_model.applicable is False


@pytest.mark.parametrize(
    "outcome, simulated",
    [
        ("first-year profit", True),
        ("Net first-year savings from the AI agent", True),
        ("Total first-year cost of using the AI for first-line support", False),
        ("customers lost per year", False),
    ],
)
def test_only_an_outcome_where_more_is_better_is_simulated(outcome, simulated):
    # The tools count a scenario as paying off when the outcome reaches the threshold, so a
    # cost would turn the answer upside down: it is refused rather than reported backwards.
    model, note = check_model(profit_model(outcome=outcome))
    assert (model is not None) == simulated
    if not simulated:
        assert "more is better" in note


def test_a_thesis_must_state_a_position_not_ask_a_question():
    from pydantic import ValidationError

    from ai_council.schemas import AssessmentOutput

    fields = dict(claims=[], risks=[], conditions=[], would_change_my_mind=[], open_questions=[],
                  recommendation="Run a pilot first.", stance="conditional", confidence=0.7, estimates=[])
    with pytest.raises(ValidationError, match="not ask a question"):
        AssessmentOutput(thesis="Replace humans with AI?", **fields)
    assert AssessmentOutput(thesis="Do not replace the team yet.", **fields).thesis.startswith("Do not")
