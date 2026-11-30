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

from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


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


class AssessmentOutput(BaseModel):
    """What a council member returns for one round."""

    thesis: str = Field(description="Your position in two or three sentences.")
    stance: Stance
    confidence: float = Field(description="Confidence in your stance, between 0.0 and 1.0.")
    claims: list[ClaimOutput] = Field(description="Three to six claims that carry your argument, strongest first.")
    risks: list[str] = Field(description="Risks you see from your perspective.")
    conditions: list[str] = Field(description="What would have to be true for your recommendation to hold.")
    would_change_my_mind: list[str] = Field(
        description="Specific evidence or arguments that would make you revise your stance."
    )
    open_questions: list[str] = Field(description="Questions you could not answer and that matter.")
    recommendation: str = Field(description="Your concrete recommendation from your perspective.")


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
    withdrawn_claim_ids: list[str] = Field(default_factory=list)
    revision_note: Optional[str] = None
    persuaded_by: list[str] = Field(default_factory=list)
    unexplained_shift: bool = False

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
    ) -> "AgentAssessment":
        claims = [
            _make_claim(c, f"{claim_prefix}-{i}", evidence_ids, introduced_round=round, user_context_given=user_context_given)
            for i, c in enumerate(out.claims[:MAX_CLAIMS], start=1)
        ]
        data = out.model_dump(exclude={"claims"})
        data["confidence"] = _clamp01(data["confidence"])
        return cls(agent_id=agent_id, round=round, claims=claims, **data)

    def revise(
        self,
        rev: "RevisionOutput",
        *,
        round: int,
        claim_prefix: str,
        challenge_ids: set[str],
        evidence_ids: Optional[set[str]] = None,
        user_context_given: bool = True,
    ) -> "AgentAssessment":
        """Apply a member's revision: withdraw, amend and add claims, keeping stable ids."""
        current = {c.id: c for c in self.claims}
        withdrawn = [cid for cid in dict.fromkeys(rev.withdrawn_claim_ids) if cid in current]
        claims = {cid: c for cid, c in current.items() if cid not in withdrawn}
        for amendment in rev.amended_claims:
            old = claims.get(amendment.claim_id)
            if old is None:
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
        for offset, new in enumerate(rev.new_claims[:MAX_NEW_CLAIMS_PER_ROUND]):
            cid = f"{claim_prefix}-{next_number + offset}"
            claims[cid] = _make_claim(new, cid, evidence_ids, introduced_round=round, user_context_given=user_context_given)

        persuaded_by = [cid for cid in dict.fromkeys(rev.persuaded_by) if cid in challenge_ids]
        return AgentAssessment(
            agent_id=self.agent_id,
            round=round,
            thesis=rev.thesis,
            stance=rev.stance,
            confidence=_clamp01(rev.confidence),
            claims=list(claims.values()),
            risks=rev.risks,
            conditions=rev.conditions,
            would_change_my_mind=rev.would_change_my_mind,
            open_questions=rev.open_questions,
            recommendation=rev.recommendation,
            withdrawn_claim_ids=[*self.withdrawn_claim_ids, *withdrawn],
            revision_note=rev.revision_note,
            persuaded_by=persuaded_by,
            unexplained_shift=rev.stance != self.stance and not persuaded_by,
        )

    def carried_forward(self, round: int) -> "AgentAssessment":
        """Same position in the next round, for a member nobody challenged."""
        return self.model_copy(
            update={"round": round, "revision_note": "No challenges received; position unchanged.", "persuaded_by": [], "unexplained_shift": False}
        )


# --------------------------------------------------------------------------- #
# Debate
# --------------------------------------------------------------------------- #


class ChallengeOutput(BaseModel):
    target_claim_id: str = Field(description="The id of another member's claim, exactly as shown (e.g. OPT-2).")
    kind: ChallengeKind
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
    response: ResponseKind
    reasoning: str = Field(description="Why you concede or why the challenge fails. Cite evidence ids where you can.")


class ChallengeResponse(ChallengeResponseOutput):
    responder: str
    round: int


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
    stance: Stance
    confidence: float = Field(description="Confidence in your stance, between 0.0 and 1.0.")
    risks: list[str]
    conditions: list[str]
    would_change_my_mind: list[str]
    open_questions: list[str]
    recommendation: str
    revision_note: str = Field(
        description="What you changed and why, citing challenge ids, or why you changed nothing."
    )
    persuaded_by: list[str] = Field(
        description="Ids of the challenges that changed your stance or claims. Empty if none did."
    )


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
        description="Rulings on the claims that mattered most, including any you reject as unsupported."
    )
    key_risks: list[RiskAssessment]
    trade_offs: list[str]
    unresolved_disagreements: list[str] = Field(description="Points where the council disagrees and evidence does not settle it.")
    uncertainties: list[str] = Field(description="What is unknown and how much it matters.")
    verdict_would_change_if: list[str] = Field(description="Specific findings that would flip or weaken this verdict.")
    next_steps: list[str] = Field(description="Concrete, cheap actions that would reduce the biggest uncertainties.")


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


def _claim_number(claim_id: str) -> int:
    tail = claim_id.rsplit("-", 1)[-1]
    return int(tail) if tail.isdigit() else 0


def _clamp01(x: float) -> float:
    return max(0.0, min(1.0, float(x)))
