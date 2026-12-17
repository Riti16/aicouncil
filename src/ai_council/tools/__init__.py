"""Deterministic statistical tools: code, not model calls.

The models supply the inputs (a decision model from the framer, numeric estimates from each
member, sample data the user gave). These functions do the arithmetic and turn the results
into computed facts (ids N-1, N-2, ...) that join the evidence ledger, so members can cite
and challenge them and the Judge can weigh them. No tool makes a model request.

* ``check_model``      - checks the framer's decision model and formula before anything runs it
* ``run_data_checks``  - confidence intervals, A/B significance and sample sizes for user data
* ``run_simulation``   - Monte Carlo scenarios per member and pooled, plus sensitivity (tornado)
"""

from __future__ import annotations

import math
import re
from typing import Optional

from ..schemas import (
    AgentAssessment,
    DataCheckResult,
    DataPoint,
    DecisionModel,
    EstimateOutput,
    Evidence,
    MemberSimulation,
    SimulationRound,
    Source,
    Variable,
)
from . import data_checks, simulation
from .formula import FormulaError, compile_formula, parse, used_variables

MAX_VARIABLES = 6
MAX_DATA_POINTS = 4
MAX_DRIVERS_IN_FACT = 3
TOOL_SOURCE = Source(title="computed by AI Council's statistical tools", url="")


def fact(fact_id: str, statement: str) -> Evidence:
    return Evidence(id=fact_id, statement=statement, sources=[TOOL_SOURCE], computed=True)


_COST_WORDS = re.compile(r"\b(costs?|spend(ing)?|expenses?|loss(es)?|lost|churn(ed)?|price paid)\b", re.IGNORECASE)
_GAIN_WORDS = re.compile(
    r"\b(sav(e|es|ed|ing|ings)|profits?|net|gains?|benefits?|returns?|margins?|surplus|revenues?|income|value|roi)\b",
    re.IGNORECASE,
)


def less_is_better(outcome: str) -> bool:
    """True when the outcome reads as a cost ("total first-year cost"), not a gain. The tools
    count a scenario as paying off when the outcome reaches the threshold, so a cost would
    turn the answer upside down."""
    return bool(_COST_WORDS.search(outcome)) and not _GAIN_WORDS.search(outcome)


def check_model(model: DecisionModel) -> tuple[Optional[DecisionModel], Optional[str]]:
    """The model ready to simulate, or None and the reason it cannot be used."""
    if not model.applicable:
        return None, "this decision has no quantities to model"
    if less_is_better(model.outcome):
        return None, (
            f"the decision model's outcome ({model.outcome.strip().rstrip('.')}) is a cost, where less is better; "
            "the simulation needs one where more is better, such as the saving, so it was not run"
        )
    variables: dict[str, Variable] = {}
    for v in model.variables:
        name = v.name.strip()
        values = [float(x) for x in (v.low, v.likely, v.high)]
        if not name.isidentifier() or name in variables or not all(math.isfinite(x) for x in values):
            continue
        low, likely, high = sorted(values)
        variables[name] = v.model_copy(update={"name": name, "low": low, "likely": likely, "high": high})
    if not variables:
        return None, "the decision model had no usable variables"
    try:
        tree = parse(model.formula, set(variables))
    except FormulaError as e:
        shown = " ".join(model.formula.split())
        shown = shown if len(shown) <= 120 else shown[:119] + "…"
        return None, f"the decision model could not be used: {e}. The formula was: {shown}"
    used = used_variables(tree)
    kept = [v for name, v in variables.items() if name in used][:MAX_VARIABLES]
    if not kept or len(kept) < len(used):
        return None, "the decision model's formula uses more variables than can be simulated"
    checked = model.model_copy(update={"variables": kept, "formula": model.formula.strip()})
    formula = compile_formula(checked.formula, {v.name for v in kept})
    if math.isnan(formula({v.name: v.likely for v in kept})):
        return None, "the decision model's formula cannot be computed at the likely values"
    return checked, None


def _count_pattern(n: int) -> str:
    """Regex for n written with or without thousands separators: 4200, 4,200."""
    digits = str(n)
    head, rest = digits[: len(digits) % 3 or 3], digits[len(digits) % 3 or 3:]
    return head + "".join(f",?{rest[i:i + 3]}" for i in range(0, len(rest), 3))


def fix_counts(point: DataPoint, source: str) -> DataPoint:
    """Models sometimes copy "41 of 60" as rate 41, which would read as 41%.

    A whole-number rate above 1 that the user's own text gives as "<rate> of <n>"
    (or "out of", "/") is a count, so it becomes the fraction rate / n.
    """
    updates = {}
    for rate_key, n_key in (("rate_a", "n_a"), ("rate_b", "n_b")):
        rate, n = getattr(point, rate_key), getattr(point, n_key)
        if rate is None or not n or rate <= 1 or rate > n or not float(rate).is_integer():
            continue
        if re.search(rf"(?<![\d.,]){int(rate)}\s*(?:of|out of|/)\s*{_count_pattern(n)}(?![\d.,]\d)", source, re.IGNORECASE):
            updates[rate_key] = rate / n
    return point.model_copy(update=updates) if updates else point


def run_data_checks(points: list[DataPoint], first_fact: int = 1) -> tuple[list[DataCheckResult], list[Evidence]]:
    results: list[DataCheckResult] = []
    facts: list[Evidence] = []
    for point in points[:MAX_DATA_POINTS]:
        fact_id = f"N-{first_fact + len(facts)}"
        result = data_checks.check(point, fact_id)
        if result is not None:
            results.append(result)
            facts.append(fact(fact_id, result.summary))
    return results, facts


def member_ranges(model: DecisionModel, estimates: list[EstimateOutput]) -> dict[str, simulation.Range]:
    """The neutral ranges, replaced by the member's own estimate wherever it gave one."""
    ranges = {v.name: (v.low, v.likely, v.high) for v in model.variables}
    for e in estimates:
        if e.variable in ranges:
            ranges[e.variable] = (e.low, e.likely, e.high)
    return ranges


def run_simulation(
    model: DecisionModel,
    positions: list[AgentAssessment],
    round_no: int,
    names: dict[str, str],
    first_fact: int = 1,
    *,
    scenarios: int = simulation.SCENARIOS,
    seed: int = simulation.SEED,
) -> tuple[SimulationRound, list[Evidence]]:
    """Simulate the outcome under each member's estimates and all of them pooled.

    Every member's simulation uses the same seed, so differences between members come from
    their estimates, not from luck in the draws."""
    formula = compile_formula(model.formula, {v.name for v in model.variables})
    members: list[MemberSimulation] = []
    pooled: list[float] = []
    all_ranges = []
    for p in positions:
        ranges = member_ranges(model, p.estimates)
        all_ranges.append(ranges)
        outcomes = simulation.simulate(formula, ranges, scenarios=scenarios, seed=seed)
        pooled.extend(outcomes)
        members.append(
            MemberSimulation(
                agent_id=p.agent_id,
                distribution=simulation.summarize(outcomes, model.threshold),
                own_variables=[e.variable for e in p.estimates if e.variable in ranges],
            )
        )
    if not positions:  # nobody gave estimates: simulate the neutral ranges alone
        ranges = member_ranges(model, [])
        all_ranges.append(ranges)
        pooled = simulation.simulate(formula, ranges, scenarios=scenarios, seed=seed)
    combined = simulation.summarize(pooled, model.threshold)
    drivers = simulation.tornado(formula, simulation.envelope(all_ranges), model.threshold)

    ids = [f"N-{first_fact + i}" for i in range(3 if members else 2)]
    when = "after the opening statements" if round_no == 0 else f"after debate round {round_no}"
    outcome = model.outcome or "the outcome"
    target = fmt(model.threshold, model.unit)
    statements = [
        f"Simulation {when}: across {combined.scenarios:,} scenarios built from all members' estimates, "
        f"{outcome} is at least {target} in {combined.chance_meets_threshold:.0%} of them; median "
        f"{fmt(combined.p50, model.unit)}, middle 80% from {fmt(combined.p10, model.unit)} to {fmt(combined.p90, model.unit)}.",
        f"Biggest drivers of {outcome} {when} (each input moved across the full range the council gave, "
        f"others at their middle values): " + "; ".join(_driver_text(d, model) for d in drivers[:MAX_DRIVERS_IN_FACT]) + ".",
    ]
    if members:
        by_member = ", ".join(
            f"{names.get(m.agent_id, m.agent_id).removeprefix('The ')} {m.distribution.chance_meets_threshold:.0%}" for m in members
        )
        statements.insert(1, f"Chance that {outcome} is at least {target} under each member's own estimates ({when}): {by_member}.")
    facts = [fact(i, s) for i, s in zip(ids, statements)]
    return (
        SimulationRound(
            round=round_no,
            seed=seed,
            scenarios_per_member=scenarios,
            members=members,
            combined=combined,
            histogram=simulation.histogram(pooled),
            drivers=drivers,
            fact_ids=ids,
        ),
        facts,
    )


def estimates_key(positions: list[AgentAssessment]) -> tuple:
    """Identity of the inputs a simulation used; equal keys give identical results."""
    return tuple(
        sorted((p.agent_id, tuple(sorted((e.variable, e.low, e.likely, e.high) for e in p.estimates))) for p in positions)
    )


def _driver_text(d, model: DecisionModel) -> str:
    text = f"{d.variable} ({fmt(d.outcome_at_low, model.unit)} to {fmt(d.outcome_at_high, model.unit)}"
    if d.break_even is not None:
        unit = next((v.unit for v in model.variables if v.name == d.variable), "")
        text += f"; break-even at {fmt(d.break_even, unit)}"
    return text + ")"


def fmt(x: float, unit: str = "") -> str:
    """Short, readable numbers: 1.25M, 48.3k, 950, 3.2, 0.031."""
    if x is None or not math.isfinite(x):
        return "n/a"
    a = abs(x)
    if a >= 1e9:
        s = f"{x / 1e9:.2f}B"
    elif a >= 1e6:
        s = f"{x / 1e6:.2f}M"
    elif a >= 1e4:
        s = f"{x / 1e3:.1f}k"
    elif a >= 100:
        s = f"{x:,.0f}"
    elif a >= 1 or a == 0:
        s = f"{x:.2f}".rstrip("0").rstrip(".")
    else:
        s = f"{x:.3g}"
    unit = (unit or "").strip()
    if not unit or unit.lower() in ("fraction", "ratio", "share", "proportion", "rate"):
        return s
    if unit in ("USD", "$"):
        return f"-${s[1:]}" if s.startswith("-") else f"${s}"
    return f"{s} {unit}"
