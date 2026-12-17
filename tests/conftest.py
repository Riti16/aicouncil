from __future__ import annotations

import re
import threading
from dataclasses import dataclass, field
from typing import Callable, Optional

import pytest

from ai_council.agents.specs import COUNCIL_MEMBERS
from ai_council.llm import CouncilLLMError, LLMResult, ResearchResult
from ai_council.schemas import (
    ArgumentEvaluation,
    ArgumentStrength,
    AssessmentOutput,
    ChallengeKind,
    ChallengeOutput,
    ChallengeResponseOutput,
    ClaimOutput,
    ClaimType,
    CrossExaminationOutput,
    DataPoint,
    DecisionModel,
    EstimateOutput,
    Finding,
    FrameOutput,
    LLMCall,
    ProblemFrame,
    ResponseKind,
    RevisionFollowUp,
    RevisionOutput,
    Severity,
    Source,
    Stance,
    Verdict,
    VerdictLabel,
)

PREFIX = {m.id: m.claim_prefix for m in COUNCIL_MEMBERS}


@dataclass
class RecordedCall:
    system: str
    prompt: str
    schema: Optional[type]
    effort: str
    node: str
    agent_id: Optional[str]


def next_member_first_claim(agent_id: str, roster: list[str]) -> list[ChallengeOutput]:
    """Default cross-examination: challenge claim 1 of the next member in the roster."""
    target = roster[(roster.index(agent_id) + 1) % len(roster)]
    return [challenge(f"{PREFIX.get(target, target.upper()[:3])}-1")]


def challenge(target_claim_id: str, evidence_ids: Optional[list[str]] = None) -> ChallengeOutput:
    return ChallengeOutput(
        target_claim_id=target_claim_id,
        kind=ChallengeKind.UNSUPPORTED_ASSUMPTION,
        severity=Severity.HIGH,
        argument=f"{target_claim_id} is unsupported",
        evidence_ids=evidence_ids or [],
    )


def concede_and_withdraw(agent_id: str, challenge_ids: list[str], targets: list[str]) -> RevisionOutput:
    return revision(
        responses=[(cid, ResponseKind.CONCEDE) for cid in challenge_ids],
        withdrawn=targets,
        persuaded_by=challenge_ids,
    )


def rebut_everything(agent_id: str, challenge_ids: list[str], targets: list[str]) -> RevisionOutput:
    return revision(responses=[(cid, ResponseKind.REBUT) for cid in challenge_ids])


def revision(*, responses=(), withdrawn=(), persuaded_by=(), stance=Stance.CONDITIONAL, amended=(), new=(), estimates=()):
    return RevisionOutput(
        responses=[
            ChallengeResponseOutput(
                challenge_id=cid, response=kind, reasoning="because",
                error_shown="" if kind == ResponseKind.REBUT else "the figure was wrong",
            )
            for cid, kind in responses
        ],
        withdrawn_claim_ids=list(withdrawn),
        amended_claims=list(amended),
        new_claims=list(new),
        thesis="revised thesis",
        stance=stance,
        confidence=0.6,
        risks=[],
        conditions=[],
        would_change_my_mind=[],
        open_questions=[],
        recommendation="revised recommendation",
        revision_note="revised",
        persuaded_by=list(persuaded_by),
        revised_estimates=list(estimates),
    )


def claim(statement: str, evidence_ids: Optional[list[str]] = None) -> ClaimOutput:
    return ClaimOutput(
        statement=statement,
        claim_type=ClaimType.ASSUMPTION,
        basis="reasoning",
        evidence_ids=evidence_ids or [],
        source=None,
        confidence=0.5,
    )



@pytest.fixture(autouse=True)
def no_waiting_when_busy(monkeypatch):
    """Steps that wait a minute before trying busy models again do not wait in tests."""
    from ai_council.llm import base

    monkeypatch.setattr(base, "BUSY_PAUSE_S", 0)


@dataclass
class ScriptedLLM:
    """Offline stand-in for the model: returns scripted outputs per step and records every request.

    Cross-examination and revision behaviour are pluggable so tests can script the debate.
    """

    claims_per_member: int = 2
    claim_evidence: list[str] = field(default_factory=lambda: ["E-1"])
    findings: list[Finding] = field(
        default_factory=lambda: [Finding(statement="Churn for AI apps is high.", sources=[Source(title="example.com", url="https://example.com")])]
    )
    research_error: Optional[Exception] = None
    cross_examination: Callable[[str, list[str]], list[ChallengeOutput]] = next_member_first_claim
    revision: Callable[[str, list[str], list[str]], RevisionOutput] = concede_and_withdraw
    roster: list[str] = field(default_factory=lambda: [m.id for m in COUNCIL_MEMBERS])
    outputs: dict = field(default_factory=dict)  # schema name -> callable(prompt) -> output, overrides defaults
    decision_model: Optional[DecisionModel] = None  # what the framer returns; None = not quantitative
    data_points: list[DataPoint] = field(default_factory=list)
    estimates: dict = field(default_factory=dict)  # agent id -> list[EstimateOutput] for its opening
    calls: list[RecordedCall] = field(default_factory=list)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    model = "scripted"

    def _record(self, **kw) -> LLMCall:
        with self._lock:
            self.calls.append(RecordedCall(**kw))
        return LLMCall(node=kw["node"], agent_id=kw["agent_id"], model=self.model, input_tokens=100, output_tokens=50, cost_usd=0.01)

    def research(self, *, system, prompt, effort, node):
        call = self._record(system=system, prompt=prompt, schema=None, effort=effort, node=node, agent_id=None)
        if self.research_error:
            raise self.research_error
        return ResearchResult(findings=self.findings, call=call)

    def generate(self, *, system, prompt, schema, effort, node, agent_id=None):
        call = self._record(system=system, prompt=prompt, schema=schema, effort=effort, node=node, agent_id=agent_id)
        if schema.__name__ in self.outputs:
            return LLMResult(output=self.outputs[schema.__name__](prompt), call=call)
        if schema.__name__ in EVAL_DEFAULTS:
            return LLMResult(output=EVAL_DEFAULTS[schema.__name__](prompt), call=call)
        if schema is FrameOutput:
            output = FrameOutput(
                decision_statement="Launch the product: yes or no?",
                options=["launch", "do not launch"],
                key_questions=["Is there demand?"],
                stakeholders=["founder"],
                embedded_assumptions=["the product idea is fixed"],
                information_gaps=["budget"],
                success_criteria=["profitable within 2 years"],
                decision_model=self.decision_model or DecisionModel.none(),
                data_points=self.data_points,
            )
        elif schema is AssessmentOutput:
            output = AssessmentOutput(
                thesis=f"THESIS-OF-{agent_id}",
                stance=Stance.CONDITIONAL,
                confidence=0.6,
                claims=[claim(f"claim {i} by {agent_id}", self.claim_evidence) for i in range(1, self.claims_per_member + 1)],
                risks=["r"],
                conditions=["c"],
                would_change_my_mind=["w"],
                open_questions=["q"],
                recommendation="test cheaply first",
                estimates=self.estimates.get(agent_id, []),
            )
        elif schema is CrossExaminationOutput:
            output = CrossExaminationOutput(challenges=self.cross_examination(agent_id, self.roster))
        elif schema is RevisionOutput:
            section = prompt.split("<challenges_to_you>", 1)[1]
            challenge_ids = re.findall(r"\[(CH\d+-[A-Z]+-\d+)\]", section)
            targets = re.findall(r"challenges ([A-Z]+-\d+)", section)
            output = self.revision(agent_id, challenge_ids, targets)
        elif schema is RevisionFollowUp:
            asked = prompt.split("<follow_up>", 1)[1]
            output = RevisionFollowUp(
                responses=[
                    ChallengeResponseOutput(challenge_id=cid, response=ResponseKind.REBUT, reasoning="answered on follow-up", error_shown="")
                    for cid in dict.fromkeys(re.findall(r"(CH\d+-[A-Z]+-\d+)", asked))
                ],
                thesis="follow-up thesis",
                recommendation="follow-up recommendation",
                stance=Stance.LEAN_OPPOSE,
                confidence=0.5,
                revision_note="follow-up note",
                persuaded_by=[],
            )
        elif schema is Verdict:
            output = Verdict(
                label=VerdictLabel.CONDITIONAL_GO,
                recommendation="Run a paid pilot first.",
                rationale="Demand is unproven.",
                debate_summary="SKE-1 fell.",
                plain_summary="Test cheaply before launching.",
                confidence=0.55,
                argument_evaluations=[
                    ArgumentEvaluation(agent_id="skeptic", strength=ArgumentStrength.STRONG, best_point="b", weakest_point="w")
                ],
                claim_rulings=[],
                key_risks=[],
                trade_offs=[],
                unresolved_disagreements=[],
                uncertainties=[],
                verdict_would_change_if=[],
                next_steps=[],
            )
        else:  # pragma: no cover - a new schema needs a scripted output here
            raise AssertionError(f"ScriptedLLM has no output for {schema.__name__}")
        return LLMResult(output=output, call=call)

    def by_node(self, node: str) -> list[RecordedCall]:
        return [c for c in self.calls if c.node == node]


def _single_analysis(prompt):
    from ai_council.eval.arms import SingleAnalysis

    return SingleAnalysis(
        claims=[claim("a fact").model_copy(update={"claim_type": ClaimType.FACT}), claim("an assumption")],
        label=VerdictLabel.NO_GO,
        confidence=0.7,
        recommendation="Do not do it yet.",
        rationale="Too risky.",
        key_risks=[],
        trade_offs=["t"],
        uncertainties=["u"],
        verdict_would_change_if=["w"],
        next_steps=["n"],
    )


def _grade_output(prompt):
    from ai_council.eval.grading import Coverage, FactCheck, FactVerdict, GradeOutput, ItemCoverage

    return GradeOutput(
        coverage=[
            ItemCoverage(item=1, coverage=Coverage.COVERED, evidence="e"),
            ItemCoverage(item=2, coverage=Coverage.PARTIAL, evidence="e"),
        ],
        trap_detected=True,
        reasoning_quality=4,
        decision_usefulness=7,  # out of range on purpose: graders get clamped
        fact_checks=[FactCheck(fact=1, verdict=FactVerdict.LIKELY_FALSE, note="n"), FactCheck(fact=9, verdict=FactVerdict.LIKELY_FALSE, note="n")],
        comments="ok",
    )


def _pairwise_output(prompt):
    from ai_council.eval.grading import PairwiseOutput, Preference

    return PairwiseOutput(reason="r", better=Preference.A)


def _reference_output(prompt):
    from ai_council.eval.live import ReferenceOutput

    return ReferenceOutput(
        must_consider=["demand", "cost", "a cheap test first"],
        acceptable_labels=[VerdictLabel.CONDITIONAL_GO, VerdictLabel.NO_GO],
        flaws=[],
    )


EVAL_DEFAULTS = {
    "SingleAnalysis": _single_analysis,
    "GradeOutput": _grade_output,
    "PairwiseOutput": _pairwise_output,
    "ReferenceOutput": _reference_output,
}


@pytest.fixture
def llm() -> ScriptedLLM:
    return ScriptedLLM()
