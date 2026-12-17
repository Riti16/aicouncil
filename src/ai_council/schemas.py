"""Data contracts for the council.

Two layers:

* **Output models** (``*Output``) are what the LLM fills in via structured outputs.
  They contain only fields the model is responsible for.
* **Records** (``ProblemFrame``, ``AgentAssessment``, ``Verdict`` ...) are what the
  graph stores in shared state. They add identity the model must not invent:
  agent id, round number, stable claim ids, and call telemetry.

Ids are assigned in code, never by the model: claims (``SKE-2``), evidence (``E-3``) and
challenges (``CH1-ECO-2``). A claim keeps its id across debate rounds when it is amended,
so the Judge and the UI can follow exactly what happened to each argument.
"""

from __future__ import annotations

import math
import re
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field, field_validator


class ClaimType(str, Enum):
    """Epistemic status of a claim. Agents must label every claim with one."""

    FACT = "fact"  # verifiable statement about the world
    ASSUMPTION = "assumption"  # taken as true for the argument, not verified
    PREDICTION = "prediction"  # statement about the future
    OPINION = "opinion"  # value judgement or preference


class Stance(str, Enum):
    """An agent's position on the decision as framed."""

    SUPPORT = "support"
    LEAN_SUPPORT = "lean_support"
    CONDITIONAL = "conditional"
    LEAN_OPPOSE = "lean_oppose"
    OPPOSE = "oppose"


class VerdictLabel(str, Enum):
    GO = "go"
    CONDITIONAL_GO = "conditional_go"
    NO_GO = "no_go"
    INSUFFICIENT_INFORMATION = "insufficient_information"


class ChallengeKind(str, Enum):
    COUNTER_EVIDENCE = "counter_evidence"  # evidence that contradicts the claim
    FLAWED_REASONING = "flawed_reasoning"  # the conclusion does not follow
    UNSUPPORTED_ASSUMPTION = "unsupported_assumption"  # rests on something untested
    MISLABELLED_CLAIM = "mislabelled_claim"  # e.g. a guess presented as a fact
    MISSING_CONSIDERATION = "missing_consideration"  # ignores something that changes the answer


class Severity(str, Enum):
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class ResponseKind(str, Enum):
    CONCEDE = "concede"
    PARTIALLY_CONCEDE = "partially_concede"
    REBUT = "rebut"


class RulingKind(str, Enum):
    DECISIVE = "decisive"  # carried the verdict
    ACCEPTED = "accepted"
    DISCOUNTED = "discounted"  # plausible but weakly supported or overstated
    REJECTED = "rejected"


class ArgumentStrength(str, Enum):
    STRONG = "strong"
    MODERATE = "moderate"
    WEAK = "weak"


# Models (free ones especially) often ignore "three to six claims". The protocol is enforced
# here: a member's opening statement keeps its first six claims (they are asked to list the
# strongest first), and a revision may add at most two.
MAX_CLAIMS = 6
MAX_NEW_CLAIMS_PER_ROUND = 2


# --------------------------------------------------------------------------- #
# Evidence
# --------------------------------------------------------------------------- #


class Source(BaseModel):
    title: str
    url: str


class Finding(BaseModel):
    """A statement found by web research, with the pages that support it."""

    statement: str
    sources: list[Source]


class Evidence(Finding):
    id: str
    computed: bool = False  # True for N-n items: results the statistical tools computed in code


# --------------------------------------------------------------------------- #
# Numbers: inputs for the statistical tools (see ``ai_council.tools``)
# --------------------------------------------------------------------------- #


class Variable(BaseModel):
    """One uncertain input of the decision model, as a three-point range."""

    name: str = Field(description="Short snake_case name used in the formula, e.g. monthly_signups.")
    description: str = Field(description="What it measures, in plain words.")
    unit: str = Field(description="Unit, e.g. USD, users per month, or fraction (write 4% as 0.04).")
    low: float = Field(description="Pessimistic but plausible value.")
    likely: float = Field(description="Most likely value.")
    high: float = Field(description="Optimistic but plausible value.")


class DecisionModel(BaseModel):
    """A small formula that turns the decision's uncertain inputs into one outcome.

    The model writes it; code checks it and runs it. It is what lets the council's numeric
    assumptions be simulated instead of only argued about."""

    applicable: bool = Field(
        description=(
            "True only if the decision turns on quantities that can be estimated and combined into one "
            "outcome (money, time, users, error rate). False for matters of taste, values or ethics."
        )
    )
    outcome: str = Field(
        description=(
            "What the formula computes, where more is better, e.g. 'first-year profit' or 'yearly savings'. "
            "Never a cost: write the saving instead (today's cost minus the new cost). Empty if not applicable."
        )
    )
    unit: str = Field(description="Unit of the outcome, e.g. USD. Empty if not applicable.")
    formula: str = Field(
        description=(
            "Only the right-hand side, as arithmetic over the variable names: + - * / ** ( ), plain numbers, "
            "and min, max, abs. No '=', units, '$' or '%'. E.g. 'signups * 12 * price - build_cost'. "
            "Empty if not applicable."
        )
    )
    threshold: float = Field(
        description="The outcome value at or above which the option pays off; usually 0 (break-even)."
    )
    variables: list[Variable] = Field(
        description="Two to six inputs that drive the outcome, with neutral ranges. Empty if not applicable."
    )

    @classmethod
    def none(cls) -> "DecisionModel":
        return cls(applicable=False, outcome="", unit="", formula="", threshold=0.0, variables=[])


class DataKind(str, Enum):
    PROPORTION = "proportion"  # one observed rate, e.g. a survey result
    AB_TEST = "ab_test"  # two observed rates, control (A) and variant (B)


class DataPoint(BaseModel):
    """A sample-based number the user supplied, to be checked for how much it can be trusted."""

    label: str = Field(description="What was measured, e.g. 'survey: would pay' or 'checkout A/B test'.")
    kind: DataKind
    rate_a: float = Field(
        description="Observed rate as a fraction, never a count: 5% = 0.05, and 41 of 60 = 0.683. For an A/B test, the control (A)."
    )
    n_a: int = Field(description="Number of people or trials behind rate_a.")
    rate_b: float = Field(description="A/B test only: the variant's (B) rate as a fraction. 0 otherwise.")
    n_b: int = Field(description="A/B test only: number of people or trials behind rate_b. 0 otherwise.")


class EstimateOutput(BaseModel):
    """A council member's own range for one variable of the decision model."""

    variable: str = Field(description="A variable name from the decision model, exactly as written.")
    low: float
    likely: float
    high: float
    basis: str = Field(description="Why these numbers, citing evidence ids where you can.")


# --------------------------------------------------------------------------- #
# Problem framing
# --------------------------------------------------------------------------- #


class ProblemFrame(BaseModel):
    """Shared, neutral framing of the decision that every agent receives."""

    decision_statement: str = Field(description="The decision restated precisely and neutrally, as a yes/no or choice.")
    options: list[str] = Field(description="Distinct options on the table, including doing nothing and credible alternatives.")
    key_questions: list[str] = Field(description="The questions whose answers would most change the decision.")
    stakeholders: list[str] = Field(description="Who is affected by the decision.")
    embedded_assumptions: list[str] = Field(
        description="Assumptions hidden in how the question was asked, which should be tested rather than accepted."
    )
    information_gaps: list[str] = Field(description="Facts not provided that a careful decision-maker would want.")
    success_criteria: list[str] = Field(description="How a good outcome should be judged.")
    decision_model: DecisionModel = Field(default_factory=DecisionModel.none)
    data_points: list[DataPoint] = Field(default_factory=list)


_DATA_POINTS_HELP = (
    "Sample-based numbers the user actually gave (survey results, conversion rates, A/B test results) "
    "with their sample sizes. Empty if none. Never invent data."
)


class FrameOutput(ProblemFrame):
    """What the framer fills in: the frame, plus the decision model and the user's data points."""

    decision_model: DecisionModel = Field(
        description="A small quantitative model of the decision, if it has one. Set applicable to false if not."
    )
    data_points: list[DataPoint] = Field(description=_DATA_POINTS_HELP)


# --------------------------------------------------------------------------- #
# Agent assessments
# --------------------------------------------------------------------------- #


class ClaimOutput(BaseModel):
    statement: str = Field(description="One specific, checkable claim. No compound claims.")
    claim_type: ClaimType = Field(description="fact | assumption | prediction | opinion. Be honest: most claims are not facts.")
    basis: str = Field(description="The reasoning or evidence behind the claim.")
    evidence_ids: list[str] = Field(
        description="Ids of evidence-ledger items (E-1, E-2, ...) that support this claim. Empty if none do."
    )
    source: Optional[str] = Field(
        description=(
            "Any other citation: 'user context' only for information the user actually supplied, or a "
            "specific named report. null when the claim rests on your own knowledge or reasoning."
        )
    )
    confidence: float = Field(description="Probability the claim is correct, between 0.0 and 1.0.")


# Free models often pick a stance label that contradicts their own recommendation ("support",
# while advising against the offer as written). Asking for the recommendation first and
# defining each label by what it advises keeps the two in step.
STANCE_HELP = (
    "Your position on the decision as framed. It must say the same as your recommendation: "
    "support = do it as proposed; lean_support = probably do it; conditional = do it only once "
    "specific conditions are met (e.g. better terms, a test passed); lean_oppose = probably not; "
    "oppose = do not do it as proposed."
)
CONFIDENCE_HELP = (
    "How sure you are of this stance, between 0.0 and 1.0. Below 0.5 means you doubt it: "
    "choose the stance you do believe instead."
)


def _position_not_question(thesis: str) -> str:
    """A thesis must say what the member thinks. A model sometimes returns the question back
    ("Replace humans with AI?"); rejecting it makes the client ask the model to repair it."""
    if thesis.strip().endswith("?"):
        raise ValueError("The thesis must state your position (what should be done and why), not ask a question.")
    return thesis


class AssessmentOutput(BaseModel):
    """What a council member returns for one round."""

    thesis: str = Field(description="Your position in two or three sentences: a statement, not a question.")

    @field_validator("thesis")
    @classmethod
    def _thesis_states_a_position(cls, v: str) -> str:
        return _position_not_question(v)
    claims: list[ClaimOutput] = Field(description="Three to six claims that carry your argument, strongest first.")
    risks: list[str] = Field(description="Risks you see from your perspective.")
    conditions: list[str] = Field(description="What would have to be true for your recommendation to hold.")
    would_change_my_mind: list[str] = Field(
        description="Specific evidence or arguments that would make you revise your stance."
    )
    open_questions: list[str] = Field(description="Questions you could not answer and that matter.")
    recommendation: str = Field(description="Your concrete recommendation from your perspective.")
    stance: Stance = Field(description=STANCE_HELP)
    confidence: float = Field(description=CONFIDENCE_HELP)
    estimates: list[EstimateOutput] = Field(
        description=(
            "Your own low/likely/high for the decision-model variables you have a view on. "
            "Empty if there is no decision model."
        )
    )


class Claim(ClaimOutput):
    id: str
    introduced_round: int = 0
    amended_round: Optional[int] = None


class LLMCall(BaseModel):
    """Telemetry for one model call. Feeds cost/latency evaluation in Phase 3."""

    node: str
    agent_id: Optional[str] = None
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_input_tokens: int = 0
    latency_s: float = 0.0
    cost_usd: float = 0.0
    request_id: Optional[str] = None


class AgentAssessment(BaseModel):
    """A council member's position in a given round (round 0 = opening statement).

    ``claims`` holds the claims still standing; ``withdrawn_claim_ids`` accumulates every
    claim the member has given up in the debate so far.
    """

    agent_id: str
    round: int
    thesis: str
    stance: Stance
    confidence: float
    claims: list[Claim]
    risks: list[str]
    conditions: list[str]
    would_change_my_mind: list[str]
    open_questions: list[str]
    recommendation: str
    estimates: list[EstimateOutput] = Field(default_factory=list)
    revised_estimates: list[str] = Field(default_factory=list)  # variables re-estimated this round
    withdrawn_claim_ids: list[str] = Field(default_factory=list)
    revision_note: Optional[str] = None
    persuaded_by: list[str] = Field(default_factory=list)
    unexplained_shift: bool = False
    model: Optional[str] = None  # the AI model that wrote this position

    @classmethod
    def from_output(
        cls,
        out: AssessmentOutput,
        *,
        agent_id: str,
        claim_prefix: str,
        round: int,
        evidence_ids: Optional[set[str]] = None,
        user_context_given: bool = True,
        variables: Optional[set[str]] = None,
    ) -> "AgentAssessment":
        claims = [
            _make_claim(c, f"{claim_prefix}-{i}", evidence_ids, introduced_round=round, user_context_given=user_context_given)
            for i, c in enumerate(out.claims[:MAX_CLAIMS], start=1)
        ]
        data = out.model_dump(exclude={"claims", "estimates"})
        data["confidence"] = _clamp01(data["confidence"])
        estimates = _clean_estimates(out.estimates, variables)
        return cls(agent_id=agent_id, round=round, claims=claims, estimates=estimates, **data)

    def revise(
        self,
        rev: "RevisionOutput",
        *,
        round: int,
        claim_prefix: str,
        challenge_ids: set[str],
        evidence_ids: Optional[set[str]] = None,
        user_context_given: bool = True,
        variables: Optional[set[str]] = None,
    ) -> "AgentAssessment":
        """Apply a member's revision: withdraw, amend and add claims, keeping stable ids."""
        current = {c.id: c for c in self.claims}
        withdrawn = [cid for cid in dict.fromkeys(rev.withdrawn_claim_ids) if cid in current]
        claims = {cid: c for cid, c in current.items() if cid not in withdrawn}
        for amendment in rev.amended_claims:
            old = claims.get(amendment.claim_id)
            if old is None or is_placeholder(amendment.statement):
                continue
            fields = amendment.model_dump(exclude={"claim_id"})
            claims[old.id] = _make_claim(
                ClaimOutput(**fields),
                old.id,
                evidence_ids,
                introduced_round=old.introduced_round,
                amended_round=round,
                user_context_given=user_context_given,
            )
        next_number = 1 + max(
            (_claim_number(cid) for cid in [*current, *self.withdrawn_claim_ids]), default=0
        )
        for offset, new in enumerate([c for c in rev.new_claims if not is_placeholder(c.statement)][:MAX_NEW_CLAIMS_PER_ROUND]):
            cid = f"{claim_prefix}-{next_number + offset}"
            claims[cid] = _make_claim(new, cid, evidence_ids, introduced_round=round, user_context_given=user_context_given)

        persuaded_by = [cid for cid in dict.fromkeys(rev.persuaded_by) if cid in challenge_ids]
        estimates = {e.variable: e for e in self.estimates}
        revised: list[str] = []
        for e in _clean_estimates(rev.revised_estimates, variables):
            old = estimates.get(e.variable)
            if old is None or (old.low, old.likely, old.high) != (e.low, e.likely, e.high):
                revised.append(e.variable)
            estimates[e.variable] = e
        # A stub ("...") keeps what the member said before. Without a recommendation the stance
        # has nothing to agree with, so the earlier stance and confidence stand too.
        no_position = is_placeholder(rev.recommendation)
        stance = self.stance if no_position else rev.stance
        if not is_placeholder(rev.revision_note):
            note = rev.revision_note
        elif no_position:
            note = "Gave no new position this round, so the earlier one stands."
        else:
            note = "Gave no explanation for the changes."
        return AgentAssessment(
            agent_id=self.agent_id,
            round=round,
            thesis=_keep_text(rev.thesis, self.thesis),
            stance=stance,
            confidence=self.confidence if no_position else _clamp01(rev.confidence),
            claims=list(claims.values()),
            risks=_keep_list(rev.risks, self.risks),
            conditions=_keep_list(rev.conditions, self.conditions),
            would_change_my_mind=_keep_list(rev.would_change_my_mind, self.would_change_my_mind),
            open_questions=_keep_list(rev.open_questions, self.open_questions),
            recommendation=_keep_text(rev.recommendation, self.recommendation),
            estimates=list(estimates.values()),
            revised_estimates=revised,
            withdrawn_claim_ids=[*self.withdrawn_claim_ids, *withdrawn],
            revision_note=note,
            persuaded_by=persuaded_by,
            unexplained_shift=stance != self.stance and not persuaded_by,
        )

    def carried_forward(self, round: int) -> "AgentAssessment":
        """Same position in the next round, for a member nobody challenged."""
        return self.model_copy(
            update={
                "round": round,
                "revision_note": "No challenges received; position unchanged.",
                "persuaded_by": [],
                "unexplained_shift": False,
                "revised_estimates": [],
            }
        )


# --------------------------------------------------------------------------- #
# Debate
# --------------------------------------------------------------------------- #


class ChallengeOutput(BaseModel):
    target_claim_id: str = Field(description="The id of another member's claim, exactly as shown (e.g. OPT-2).")
    kind: ChallengeKind = Field(
        description=(
            "counter_evidence = evidence says otherwise; flawed_reasoning = wrong arithmetic or a conclusion "
            "that does not follow; unsupported_assumption = rests on something untested; mislabelled_claim = "
            "a guess presented as a fact; missing_consideration = ignores something that changes the answer."
        )
    )
    severity: Severity = Field(description="How much the decision changes if the challenge is right.")
    argument: str = Field(description="The specific problem with the claim, and why it matters for the decision.")
    evidence_ids: list[str] = Field(description="Evidence-ledger ids that back the challenge. Empty if none.")


class CrossExaminationOutput(BaseModel):
    challenges: list[ChallengeOutput] = Field(description="One to three challenges, most damaging first.")


class Challenge(ChallengeOutput):
    id: str
    round: int
    challenger: str
    target_agent: str


class ChallengeResponseOutput(BaseModel):
    challenge_id: str
    reasoning: str = Field(
        description=(
            "Test the challenge before answering: are its facts right, does it address what you actually "
            "claimed, and would it change the decision? Then say what you give up and what still stands. "
            "Cite evidence ids where you can."
        )
    )
    response: ResponseKind = Field(
        description=(
            "rebut = the challenge fails (wrong facts, misreads your claim, or would not change the decision); "
            "partially_concede = part of it holds; concede = it proves a real error in your claim."
        )
    )
    error_shown: str = Field(
        description=(
            "Only when you concede or partially concede: the specific fact, number or step in your claim that the "
            "challenge proves wrong, and what shows it (the user's context, an evidence id or the arithmetic). "
            "Leave empty when you rebut."
        )
    )


class ChallengeResponse(ChallengeResponseOutput):
    responder: str
    round: int
    error_shown: str = ""  # sessions saved before this field existed have none


class Absence(BaseModel):
    """A step a member could not take because its model request failed. The council carries
    on without it rather than stopping the session."""

    agent_id: str
    round: int
    step: str  # "opening", "cross_examine" or "reply"
    reason: str


class RevisionFollowUp(BaseModel):
    """The rest of a member's reply, asked for when its first reply skipped challenges or left
    its position blank."""

    responses: list[ChallengeResponseOutput] = Field(description="One response per challenge listed as still unanswered.")
    thesis: str = Field(description="Your position after this round, in one or two full sentences: a statement, not a question.")
    recommendation: str = Field(description="What you now advise, in full sentences.")
    stance: Stance = Field(description=STANCE_HELP)
    confidence: float = Field(description=CONFIDENCE_HELP)
    revision_note: str = Field(description="What you changed and why, citing challenge ids, or why you changed nothing.")
    persuaded_by: list[str] = Field(description="Ids of the challenges that changed your stance or claims. Empty if none did.")

    @field_validator("thesis")
    @classmethod
    def _thesis_states_a_position(cls, v: str) -> str:
        return v if is_placeholder(v) else _position_not_question(v)


# Free models sometimes fill a field with "..." or a stub instead of writing it out.
_PLACEHOLDER_CHARS = re.compile(r"[\s.…\-–—_*?!/]*")
_PLACEHOLDER_WORDS = {"n/a", "na", "none", "null", "tbd", "todo", "placeholder", "same", "same as before", "unchanged", "no change"}


def is_placeholder(text: Optional[str]) -> bool:
    """True for an empty answer or a stub such as "...", "N/A" or "unchanged"."""
    t = (text or "").strip().strip("\"'`").strip().lower()
    return not t or _PLACEHOLDER_CHARS.fullmatch(t) is not None or t.rstrip(".") in _PLACEHOLDER_WORDS


def _keep_text(new: str, old: str) -> str:
    return old if is_placeholder(new) else new


def _keep_list(new: list[str], old: list[str]) -> list[str]:
    return [x for x in new if not is_placeholder(x)] or old


class ClaimAmendment(ClaimOutput):
    claim_id: str = Field(description="The id of your existing claim that this restates.")


class RevisionOutput(BaseModel):
    """A member's answer to the challenges it received, and its position afterwards."""

    responses: list[ChallengeResponseOutput] = Field(description="One response per challenge you received.")
    withdrawn_claim_ids: list[str] = Field(description="Ids of your claims you no longer stand behind.")
    amended_claims: list[ClaimAmendment] = Field(
        description="Your claims restated more accurately (narrower, relabelled, or with lower confidence)."
    )
    new_claims: list[ClaimOutput] = Field(
        description="At most two new claims, only if the debate surfaced something important. Often empty."
    )
    thesis: str
    risks: list[str]
    conditions: list[str]
    would_change_my_mind: list[str]
    open_questions: list[str]
    recommendation: str
    stance: Stance = Field(description=STANCE_HELP)
    confidence: float = Field(description=CONFIDENCE_HELP)
    revision_note: str = Field(
        description="What you changed and why, citing challenge ids, or why you changed nothing."
    )
    persuaded_by: list[str] = Field(
        description="Ids of the challenges that changed your stance or claims. Empty if none did."
    )
    revised_estimates: list[EstimateOutput] = Field(
        description=(
            "Decision-model estimates you change because of the debate, with the reason in basis. "
            "Only the ones you change; often empty."
        )
    )

    @field_validator("thesis")
    @classmethod
    def _thesis_states_a_position(cls, v: str) -> str:
        return v if is_placeholder(v) else _position_not_question(v)


# --------------------------------------------------------------------------- #
# Judge
# --------------------------------------------------------------------------- #


class ArgumentEvaluation(BaseModel):
    agent_id: str
    strength: ArgumentStrength
    best_point: str = Field(description="The most valuable contribution this agent made, with claim ids.")
    weakest_point: str = Field(description="The weakest or least supported part of this agent's case, with claim ids.")


class ClaimRuling(BaseModel):
    claim_id: str
    ruling: RulingKind
    reason: str


class RiskAssessment(BaseModel):
    risk: str
    severity: Severity
    mitigation: str


class Verdict(BaseModel):
    """The Judge's ruling. Filled in directly by the model."""

    label: VerdictLabel
    recommendation: str = Field(description="The final recommendation in one or two sentences.")
    plain_summary: str = Field(
        description=(
            "Two or three short sentences for someone who has not read the debate: what to do and why. "
            "Plain words, no claim, challenge or evidence ids, no jargon."
        )
    )
    rationale: str = Field(description="Why, grounded in the strongest evidence and reasoning, citing claim ids.")
    debate_summary: str = Field(
        description=(
            "What the debate changed: which claims fell or were narrowed, who moved and whether the move "
            "was warranted, and which challenges went unanswered."
        )
    )
    confidence: float = Field(description="Confidence in the verdict, between 0.0 and 1.0.")
    argument_evaluations: list[ArgumentEvaluation] = Field(description="One entry per council member.")
    claim_rulings: list[ClaimRuling] = Field(
        description=(
            "One ruling for every point still standing after the debate (they are listed for you), plus any other "
            "claim you reject as unsupported."
        )
    )
    key_risks: list[RiskAssessment]
    trade_offs: list[str]
    unresolved_disagreements: list[str] = Field(description="Points where the council disagrees and evidence does not settle it.")
    uncertainties: list[str] = Field(description="What is unknown and how much it matters.")
    verdict_would_change_if: list[str] = Field(description="Specific findings that would flip or weaken this verdict.")
    next_steps: list[str] = Field(description="Concrete, cheap actions that would reduce the biggest uncertainties.")


# --------------------------------------------------------------------------- #
# Numbers: results of the statistical tools (computed in code, never by a model)
# --------------------------------------------------------------------------- #


class Distribution(BaseModel):
    """Summary of simulated outcomes."""

    chance_meets_threshold: float  # share of scenarios where the outcome reaches the threshold
    p10: float
    p50: float
    p90: float
    mean: float
    scenarios: int  # scenarios that produced a valid number


class MemberSimulation(BaseModel):
    agent_id: str
    distribution: Distribution
    own_variables: list[str]  # variables the member estimated itself; the rest use the neutral range


class Driver(BaseModel):
    """One bar of the sensitivity (tornado) chart."""

    variable: str
    low: float  # lowest value any member gave
    high: float  # highest value any member gave
    outcome_at_low: float  # outcome with this input at ``low`` and every other input at its middle value
    outcome_at_high: float
    swing: float
    break_even: Optional[float] = None  # input value at which the outcome reaches the threshold, if in range


class Histogram(BaseModel):
    edges: list[float]
    counts: list[int]


class SimulationRound(BaseModel):
    """The simulation after one round (0 = opening statements), from that round's estimates."""

    round: int
    seed: int
    scenarios_per_member: int
    members: list[MemberSimulation]
    combined: Distribution  # every member's scenarios pooled with equal weight
    histogram: Histogram
    drivers: list[Driver]
    fact_ids: list[str]


class DataCheckResult(BaseModel):
    label: str
    kind: DataKind
    rate_a: float
    n_a: int
    rate_b: Optional[float] = None
    n_b: Optional[int] = None
    ci_low: float  # 95% interval: for the rate, or for B minus A in an A/B test
    ci_high: float
    p_value: Optional[float] = None
    n_needed: Optional[int] = None  # proportion: total for +/-5 points; A/B: per group for 80% power
    summary: str
    fact_id: str


class NumbersReport(BaseModel):
    """Everything the statistical tools produced in one run."""

    model: Optional[DecisionModel] = None  # the checked decision model; None when there is none
    note: Optional[str] = None  # why nothing was simulated
    data_checks: list[DataCheckResult] = Field(default_factory=list)
    rounds: list[SimulationRound] = Field(default_factory=list)


def _make_claim(
    c: ClaimOutput,
    cid: str,
    evidence_ids: Optional[set[str]],
    *,
    introduced_round: int,
    amended_round: Optional[int] = None,
    user_context_given: bool = True,
) -> Claim:
    data = c.model_dump()
    data["confidence"] = _clamp01(data["confidence"])
    source = (data.get("source") or "").strip()
    if not user_context_given and source.lower().startswith("user context"):
        data["source"] = None  # nothing was supplied, so it cannot be the source
    if evidence_ids is not None:
        data["evidence_ids"] = [e for e in dict.fromkeys(data["evidence_ids"]) if e in evidence_ids]
    return Claim(id=cid, introduced_round=introduced_round, amended_round=amended_round, **data)


def _clean_estimates(estimates: list[EstimateOutput], variables: Optional[set[str]]) -> list[EstimateOutput]:
    """Keep one estimate per known variable, with its three values in order."""
    if not variables:
        return []
    cleaned: dict[str, EstimateOutput] = {}
    for e in estimates:
        if e.variable not in variables or e.variable in cleaned:
            continue
        values = [float(v) for v in (e.low, e.likely, e.high)]
        if not all(math.isfinite(v) for v in values):
            continue
        low, likely, high = sorted(values)
        cleaned[e.variable] = EstimateOutput(variable=e.variable, low=low, likely=likely, high=high, basis=e.basis)
    return list(cleaned.values())


def _claim_number(claim_id: str) -> int:
    tail = claim_id.rsplit("-", 1)[-1]
    return int(tail) if tail.isdigit() else 0


def _clamp01(x: float) -> float:
    """A probability in 0..1. Models sometimes answer 60 for 60%: read that as 0.6, not 1.0."""
    x = float(x)
    if 1.0 < x <= 100.0:
        x /= 100.0
    return max(0.0, min(1.0, x))
