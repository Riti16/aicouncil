"""The four systems being compared ("arms").

Every arm uses the same model client and returns the same arm-neutral ``Decision``, so the
grader cannot tell which system produced an output and the metrics compare like with like.

* ``single``: one call, one analyst.
* ``deliberate``: one call at higher effort, told to argue four perspectives and challenge
  them before deciding. It controls for "more thinking" versus "more agents".
* ``council_no_debate``: the council with opening statements only (``max_rounds=0``).
* ``council``: the full council with a debate round.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable, Optional

from pydantic import BaseModel, Field

from ..config import CouncilConfig
from ..agents.roles import Judge
from ..agents.specs import COUNCIL_MEMBERS
from ..council import DebateStats, run_council
from ..llm import CouncilLLMError, LLMClient
from ..schemas import Claim, ClaimOutput, LLMCall, RiskAssessment, Verdict, VerdictLabel

ARMS = ("single", "deliberate", "council_no_debate", "council")


class Decision(BaseModel):
    """What every arm produces, in one shape, for blind grading."""

    label: VerdictLabel
    confidence: float
    recommendation: str
    rationale: str
    key_risks: list[RiskAssessment]
    trade_offs: list[str]
    uncertainties: list[str]
    verdict_would_change_if: list[str]
    next_steps: list[str]
    claims: list[ClaimOutput] = Field(default_factory=list)


class SingleAnalysis(BaseModel):
    """Output schema for the single-call arms: claims first, then the decision."""

    claims: list[ClaimOutput] = Field(description="Three to eight claims that carry the analysis, strongest first.")
    label: VerdictLabel
    confidence: float = Field(description="Confidence in the verdict, between 0.0 and 1.0.")
    recommendation: str = Field(description="The recommendation in one or two sentences.")
    rationale: str
    key_risks: list[RiskAssessment]
    trade_offs: list[str]
    uncertainties: list[str]
    verdict_would_change_if: list[str]
    next_steps: list[str] = Field(description="Concrete, cheap actions that would reduce the biggest uncertainties.")

    def to_decision(self) -> Decision:
        return Decision(**self.model_dump())


class ArmResult(BaseModel):
    scenario_id: str
    arm: str
    repeat: int
    decision: Optional[Decision] = None
    error: Optional[str] = None
    calls: list[LLMCall] = Field(default_factory=list)
    debate: Optional[DebateStats] = None
    wall_time_s: float = 0.0

    @property
    def key(self) -> tuple[str, str, int]:
        return (self.scenario_id, self.arm, self.repeat)


ANALYST_SYSTEM = """\
You are a careful decision analyst. Analyse the decision you are given and recommend what to do.

Epistemic standards:
- Label every claim as fact (verifiable), assumption, prediction or opinion. Do not present a \
guess as a fact, and never invent statistics, studies or URLs.
- Use the source "user context" only for information the user actually supplied; otherwise give a \
specific named source or null.
- Check the question's premises and any numbers in the context before relying on them.
- Make the recommendation useful: specific conditions, the main risks with mitigations, and the \
cheapest next steps that would reduce the biggest uncertainties. If the decision hinges on facts \
nobody has, insufficient_information is a legitimate verdict."""

DELIBERATE_INSTRUCTIONS = """\

Before deciding, work through the decision from four deliberately different perspectives and make \
them argue:
1. Opportunity: the strongest honest case for acting.
2. Failure modes: how this fails, and which untested assumptions it rests on.
3. Economics: costs, revenue, unit economics and opportunity cost.
4. The people affected: whether they need it, would pay for it and would keep using it.
Then challenge the weakest claim each perspective made, drop the claims that do not survive, and \
decide on the merits of what remains rather than by counting perspectives."""


def _question_block(question: str, context: Optional[str]) -> str:
    block = f"<decision_question>\n{question.strip()}\n</decision_question>"
    if context and context.strip():
        block += f"\n\n<user_context>\n{context.strip()}\n</user_context>"
    return block


def run_single(llm: LLMClient, question: str, context: Optional[str], *, deliberate: bool, effort: str) -> tuple[Decision, list[LLMCall]]:
    system = ANALYST_SYSTEM + (DELIBERATE_INSTRUCTIONS if deliberate else "")
    result = llm.generate(
        system=system,
        prompt=f"{_question_block(question, context)}\n\nAnalyse this decision.",
        schema=SingleAnalysis,
        effort=effort,
        node="deliberate" if deliberate else "single",
    )
    decision = result.output.to_decision()
    decision.confidence = max(0.0, min(1.0, decision.confidence))
    return decision, [result.call]


def _decision(v: Verdict, claims: list[Claim]) -> Decision:
    return Decision(
        label=v.label,
        confidence=v.confidence,
        recommendation=v.recommendation,
        rationale=v.rationale,
        key_risks=v.key_risks,
        trade_offs=v.trade_offs,
        uncertainties=v.uncertainties,
        verdict_would_change_if=v.verdict_would_change_if,
        next_steps=v.next_steps,
        claims=[ClaimOutput(**c.model_dump(include=set(ClaimOutput.model_fields))) for c in claims],
    )


def run_council_arm(
    llm: LLMClient, question: str, context: Optional[str], *, config: CouncilConfig, judge_llm: Optional[LLMClient] = None
) -> tuple[Decision, list[LLMCall], DebateStats]:
    result = run_council(question, context=context, llm=llm, config=config, judge_llm=judge_llm)
    standing = [c for a in result.final_positions().values() for c in a.claims]
    return _decision(result.verdict, standing), result.calls, result.debate


@dataclass
class PairedCouncil:
    """The council with debate, and the no-debate verdict on the same opening statements."""

    council: tuple[Decision, list[LLMCall], DebateStats, float]
    no_debate: Optional[tuple[Decision, list[LLMCall], float]]
    no_debate_error: Optional[str] = None


def run_council_pair(
    llm: LLMClient,
    question: str,
    context: Optional[str],
    *,
    config: CouncilConfig,
    judge_llm: Optional[LLMClient] = None,
) -> PairedCouncil:
    """Run the full council once, then ask the Judge to rule on the opening statements alone.

    A standalone no-debate run would repeat the framing and the four opening statements (6
    calls); reusing them costs 1 extra call. It is also a cleaner comparison: both verdicts
    start from identical opening statements, so the difference is the debate itself. The
    no-debate record still lists the shared calls, so its cost and time read as if it had
    run on its own."""
    start = time.perf_counter()
    result = run_council(question, context=context, llm=llm, config=config, judge_llm=judge_llm)
    council_seconds = round(time.perf_counter() - start, 3)
    standing = [c for a in result.final_positions().values() for c in a.claims]
    council = (_decision(result.verdict, standing), result.calls, result.debate, council_seconds)

    opening = [a for a in result.assessments if a.round == 0]
    judge = Judge(judge_llm or llm, config.judge_effort, COUNCIL_MEMBERS)
    try:
        verdict, call = judge.rule(question, context, result.frame, result.evidence, opening, [], [], result.research_note)
    except CouncilLLMError as e:
        if e.quota_exhausted:
            raise
        return PairedCouncil(council=council, no_debate=None, no_debate_error=str(e))
    shared = [c for c in result.calls if c.node in ("frame_problem", "research", "opening_statement")]
    openings = [c.latency_s for c in shared if c.node == "opening_statement"]
    # Standalone wall time: framing and research in sequence, openings in parallel, then the Judge.
    seconds = sum(c.latency_s for c in shared if c.node != "opening_statement") + max(openings, default=0) + call.latency_s
    no_debate = (_decision(verdict, [c for a in opening for c in a.claims]), [*shared, call], round(seconds, 3))
    return PairedCouncil(council=council, no_debate=no_debate)


ArmRunner = Callable[[str, Optional[str]], tuple[Decision, list[LLMCall], Optional[DebateStats]]]


def make_arm(
    arm: str,
    llm: LLMClient,
    *,
    base_config: CouncilConfig = CouncilConfig(research=False),
    judge_llm: Optional[LLMClient] = None,
) -> ArmRunner:
    """A function (question, context) -> (decision, calls, debate stats) for ``arm``.

    Research is off by default for every arm: the single-call arms have no web access, so
    giving it only to the council would confound the comparison.
    """
    if arm == "single":
        return lambda q, c: (*run_single(llm, q, c, deliberate=False, effort=base_config.judge_effort), None)
    if arm == "deliberate":
        return lambda q, c: (*run_single(llm, q, c, deliberate=True, effort="xhigh"), None)
    if arm == "council_no_debate":
        cfg = CouncilConfig(**{**base_config.__dict__, "max_rounds": 0})
        return lambda q, c: run_council_arm(llm, q, c, config=cfg, judge_llm=judge_llm)
    if arm == "council":
        cfg = CouncilConfig(**{**base_config.__dict__, "max_rounds": max(1, base_config.max_rounds)})
        return lambda q, c: run_council_arm(llm, q, c, config=cfg, judge_llm=judge_llm)
    raise ValueError(f"Unknown arm {arm!r}; choose from {ARMS}.")


PAIRED_NO_DEBATE_CALLS = 1  # the extra Judge call when council_no_debate rides on a council run


def calls_per_run(arm: str, members: int = 4, rounds: int = 1) -> int:
    """Upper bound on model calls for one run of ``arm`` (research off)."""
    if arm in ("single", "deliberate"):
        return 1
    if arm == "council_no_debate":
        return 1 + members + 1
    if arm == "council":
        return 1 + members + 2 * members * max(1, rounds) + 1
    raise ValueError(arm)


def timed(fn: ArmRunner, question: str, context: Optional[str]):
    start = time.perf_counter()
    out = fn(question, context)
    return (*out, round(time.perf_counter() - start, 3))
