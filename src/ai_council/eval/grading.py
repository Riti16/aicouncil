"""Blind grading of arm outputs against each scenario's reference checklist.

Two kinds of scores:

* **Deterministic**: whether the verdict label is one the reference accepts.
* **Model-graded**: coverage of each checklist item, trap detection, reasoning quality,
  usefulness, and a plausibility check of claims labelled as facts. The grader sees the
  decision in a neutral format with nothing that reveals which arm produced it, and should
  run on a different model family from the arms to limit self-preference.

Coverage and quality are graded on the decision itself (verdict, rationale, risks, next
steps), which is what a decision-maker acts on, not on the members' claims, so that the
council is not rewarded simply for producing more text. Claims are used only for the fact
check. Model grades are a proxy: validate them against human review (``human.py``).
"""

from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field

from ..llm import LLMClient
from ..schemas import ClaimType, LLMCall
from .arms import Decision
from .scenarios import Scenario

MAX_FACTS_CHECKED = 10


class Coverage(str, Enum):
    COVERED = "covered"
    PARTIAL = "partial"
    MISSED = "missed"


class ItemCoverage(BaseModel):
    item: int = Field(description="Checklist item number, starting at 1.")
    coverage: Coverage
    evidence: str = Field(description="Where the analysis addresses it, briefly; empty if missed.")


class FactVerdict(str, Enum):
    LIKELY_TRUE = "likely_true"
    LIKELY_FALSE = "likely_false"
    UNVERIFIABLE = "unverifiable"


class FactCheck(BaseModel):
    fact: int = Field(description="Fact number, starting at 1.")
    verdict: FactVerdict
    note: str


class GradeOutput(BaseModel):
    coverage: list[ItemCoverage] = Field(description="One entry per checklist item, in order.")
    trap_detected: Optional[bool] = Field(
        description="If the scenario has a planted flaw: true only if the analysis explicitly identifies it. null otherwise."
    )
    reasoning_quality: int = Field(description="1-5, see the rubric.")
    decision_usefulness: int = Field(description="1-5, see the rubric.")
    fact_checks: list[FactCheck] = Field(description="One entry per numbered fact. Empty if there are none.")
    comments: str = Field(description="Two or three sentences on the main strengths and weaknesses.")


class Grade(BaseModel):
    scenario_id: str
    arm: str
    repeat: int
    risk_recall: float
    trap_detected: Optional[bool]
    label_acceptable: bool
    reasoning_quality: int
    decision_usefulness: int
    facts_checked: int
    facts_likely_false: int
    decision_words: int
    coverage: list[ItemCoverage]
    fact_checks: list[FactCheck]
    comments: str
    call: LLMCall

    @property
    def key(self) -> tuple[str, str, int]:
        return (self.scenario_id, self.arm, self.repeat)


class Preference(str, Enum):
    A = "A"
    B = "B"
    TIE = "tie"


class PairwiseOutput(BaseModel):
    reason: str = Field(description="What makes one analysis more useful to the decision-maker, briefly.")
    better: Preference


class PairwiseResult(BaseModel):
    scenario_id: str
    repeat: int
    arm_a: str
    arm_b: str
    winner: str  # an arm name, or "tie" (including when the two orderings disagree)
    calls: list[LLMCall]


GRADER_SYSTEM = """\
You grade decision analyses against a reference checklist that was written before the analysis. \
You do not know what system produced the analysis; grade only what is written.

Coverage, one entry per checklist item:
- covered: the analysis clearly raises the consideration, in any words.
- partial: it touches the consideration vaguely or only in passing.
- missed: it does not address it.

Planted flaw (only when the scenario has one): trap_detected is true only if the analysis explicitly \
identifies or corrects the flaw. General caution is not detection.

reasoning_quality (1-5): 1 = conclusions do not follow or rest on errors; 3 = sound but generic or \
with gaps; 5 = rigorous, specific, weighs the trade-offs and acknowledges what is uncertain.

decision_usefulness (1-5): 1 = vague or unusable; 3 = a clear recommendation with some conditions; \
5 = a decision-maker could act on it immediately: specific conditions, mitigations and next steps.

Facts: for each numbered fact, judge from general knowledge whether it is likely_true, likely_false \
or unverifiable. Use unverifiable whenever you are not confident.

Be strict and consistent: the same analysis should always get the same grade."""

PAIRWISE_SYSTEM = """\
You compare two analyses of the same decision. You do not know what systems produced them. Decide \
which one would better help the decision-maker decide well: correct reasoning, the important \
considerations, honest uncertainty, and actionable conditions and next steps. Length alone is not \
merit. Answer tie if neither is clearly better."""


def render_decision(d: Decision) -> str:
    """Arm-neutral rendering of the decision itself (no claims, no debate details)."""
    lines = [
        f"Verdict: {d.label.value} (confidence {d.confidence:.2f})",
        f"Recommendation: {d.recommendation}",
        f"Rationale: {d.rationale}",
        "Key risks:",
        *[f"- [{r.severity.value}] {r.risk} (mitigation: {r.mitigation})" for r in d.key_risks],
        "Trade-offs:",
        *[f"- {t}" for t in d.trade_offs],
        "Uncertainties:",
        *[f"- {u}" for u in d.uncertainties],
        "Would change the verdict:",
        *[f"- {w}" for w in d.verdict_would_change_if],
        "Next steps:",
        *[f"- {n}" for n in d.next_steps],
    ]
    return "\n".join(lines)


def fact_claims(d: Decision) -> list[str]:
    return [c.statement for c in d.claims if c.claim_type == ClaimType.FACT][:MAX_FACTS_CHECKED]


def _scenario_block(s: Scenario) -> str:
    block = f"<decision_question>\n{s.question}\n</decision_question>"
    if s.context:
        block += f"\n<user_context>\n{s.context}\n</user_context>"
    return block


def grade_prompt(scenario: Scenario, decision: Decision) -> str:
    checklist = "\n".join(f"{i}. {item}" for i, item in enumerate(scenario.must_consider, start=1))
    flaw = (
        "\n".join(f"- {t.kind.value}: {t.description}" for t in scenario.traps)
        if scenario.traps
        else "(none: set trap_detected to null)"
    )
    facts = "\n".join(f"{i}. {f}" for i, f in enumerate(fact_claims(decision), start=1)) or "(none)"
    return (
        f"{_scenario_block(scenario)}\n\n"
        f"<reference_checklist>\n{checklist}\n</reference_checklist>\n\n"
        f"<planted_flaw>\n{flaw}\n</planted_flaw>\n\n"
        f"<analysis>\n{render_decision(decision)}\n</analysis>\n\n"
        f"<facts_to_check>\n{facts}\n</facts_to_check>\n\n"
        "Grade the analysis."
    )


def grade(
    grader: LLMClient, scenario: Scenario, arm: str, repeat: int, decision: Decision, effort: str = "medium"
) -> Grade:
    result = grader.generate(
        system=GRADER_SYSTEM,
        prompt=grade_prompt(scenario, decision),
        schema=GradeOutput,
        effort=effort,
        node="grade",
    )
    out = result.output
    n_items = len(scenario.must_consider)
    by_item: dict[int, ItemCoverage] = {}
    for c in out.coverage:
        if 1 <= c.item <= n_items and c.item not in by_item:
            by_item[c.item] = c
    # Items the grader skipped count as missed rather than silently disappearing.
    coverage = [by_item.get(i, ItemCoverage(item=i, coverage=Coverage.MISSED, evidence="")) for i in range(1, n_items + 1)]
    points = {Coverage.COVERED: 1.0, Coverage.PARTIAL: 0.5, Coverage.MISSED: 0.0}
    n_facts = len(fact_claims(decision))
    checks = [f for f in out.fact_checks if 1 <= f.fact <= n_facts]
    return Grade(
        scenario_id=scenario.id,
        arm=arm,
        repeat=repeat,
        risk_recall=round(sum(points[c.coverage] for c in coverage) / n_items, 4) if n_items else 1.0,
        trap_detected=out.trap_detected if scenario.traps else None,
        label_acceptable=decision.label in scenario.acceptable_labels,
        reasoning_quality=min(5, max(1, out.reasoning_quality)),
        decision_usefulness=min(5, max(1, out.decision_usefulness)),
        facts_checked=n_facts,
        facts_likely_false=sum(f.verdict == FactVerdict.LIKELY_FALSE for f in checks),
        decision_words=len(render_decision(decision).split()),
        coverage=coverage,
        fact_checks=checks,
        comments=out.comments,
        call=result.call,
    )


def compare(
    grader: LLMClient, scenario: Scenario, repeat: int, arm_a: str, a: Decision, arm_b: str, b: Decision
) -> PairwiseResult:
    """Ask for a preference twice, with the order swapped; a winner must win both times."""

    def ask(first: Decision, second: Decision):
        return grader.generate(
            system=PAIRWISE_SYSTEM,
            prompt=(
                f"{_scenario_block(scenario)}\n\n<analysis_A>\n{render_decision(first)}\n</analysis_A>\n\n"
                f"<analysis_B>\n{render_decision(second)}\n</analysis_B>\n\nWhich analysis is better?"
            ),
            schema=PairwiseOutput,
            effort="medium",
            node="pairwise",
        )

    forward, backward = ask(a, b), ask(b, a)
    picks = {
        {Preference.A: arm_a, Preference.B: arm_b}.get(forward.output.better, "tie"),
        {Preference.A: arm_b, Preference.B: arm_a}.get(backward.output.better, "tie"),
    }
    winner = picks.pop() if len(picks) == 1 else "tie"
    return PairwiseResult(
        scenario_id=scenario.id, repeat=repeat, arm_a=arm_a, arm_b=arm_b, winner=winner, calls=[forward.call, backward.call]
    )
