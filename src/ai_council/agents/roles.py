"""Agent behaviours. Each agent is a thin object: a role, an LLM, and one method per step of
the protocol it takes part in. Ids, validation and bookkeeping happen here, in code, so the
model cannot invent a claim id, cite evidence that does not exist, or challenge its own claim."""

from __future__ import annotations

from typing import Iterable, Optional

from .. import prompts
from ..llm import CouncilLLMError, LLMClient
from ..schemas import (
    AgentAssessment,
    AssessmentOutput,
    Challenge,
    ChallengeResponse,
    CrossExaminationOutput,
    Evidence,
    FrameOutput,
    LLMCall,
    ProblemFrame,
    RevisionOutput,
    Verdict,
)
from .specs import AgentSpec

MAX_EVIDENCE_ITEMS = 15
MAX_CHALLENGES_PER_MEMBER = 3


def model_variables(frame: ProblemFrame) -> set[str]:
    """Variables members may estimate: none unless the frame carries a usable decision model."""
    model = frame.decision_model
    return {v.name for v in model.variables} if model.applicable else set()


class Framer:
    node = "frame_problem"

    def __init__(self, llm: LLMClient, effort: str) -> None:
        self.llm = llm
        self.effort = effort

    def frame(self, question: str, context: Optional[str]) -> tuple[ProblemFrame, LLMCall]:
        result = self.llm.generate(
            system=prompts.FRAMER_SYSTEM,
            prompt=prompts.framer_prompt(question, context),
            schema=FrameOutput,
            effort=self.effort,
            node=self.node,
        )
        return ProblemFrame.model_validate(result.output.model_dump()), result.call


class Researcher:
    """Builds the shared evidence ledger. Research is best-effort: if the provider cannot
    search or the search fails, the council proceeds with an empty ledger and the Judge is
    told why. An exhausted quota stops the run only when the rest of the council shares the
    same model quota (``fatal_quota``), since every later call would then fail too."""

    node = "research"

    def __init__(self, llm: LLMClient, effort: str, *, fatal_quota: bool = True) -> None:
        self.llm = llm
        self.effort = effort
        self.fatal_quota = fatal_quota

    def research(
        self, question: str, context: Optional[str], frame: ProblemFrame
    ) -> tuple[list[Evidence], Optional[LLMCall], Optional[str]]:
        research = getattr(self.llm, "research", None)
        if research is None:
            return [], None, "the configured model provider does not support web research"
        try:
            result = research(
                system=prompts.RESEARCH_SYSTEM,
                prompt=prompts.research_prompt(question, context, frame),
                effort=self.effort,
                node=self.node,
            )
        except CouncilLLMError as e:
            if e.quota_exhausted and self.fatal_quota:  # every later call would fail the same way
                raise
            return [], None, f"web research failed ({e})"
        evidence = [
            Evidence(id=f"E-{i}", **f.model_dump())
            for i, f in enumerate(result.findings[:MAX_EVIDENCE_ITEMS], start=1)
        ]
        note = None if evidence else "web research returned no sourced findings"
        return evidence, result.call, note


class CouncilMember:
    def __init__(self, spec: AgentSpec, llm: LLMClient, effort: str) -> None:
        self.spec = spec
        self.llm = llm
        self.effort = effort
        self.system_prompt = prompts.member_system_prompt(spec)

    def opening_statement(
        self, question: str, context: Optional[str], frame: ProblemFrame, evidence: list[Evidence]
    ) -> tuple[AgentAssessment, LLMCall]:
        result = self.llm.generate(
            system=self.system_prompt,
            prompt=prompts.opening_statement_prompt(question, context, frame, evidence),
            schema=AssessmentOutput,
            effort=self.effort,
            node="opening_statement",
            agent_id=self.spec.id,
        )
        assessment = AgentAssessment.from_output(
            result.output,
            agent_id=self.spec.id,
            claim_prefix=self.spec.claim_prefix,
            round=0,
            evidence_ids={e.id for e in evidence},
            user_context_given=bool(context and context.strip()),
            variables=model_variables(frame),
        )
        return assessment, result.call

    def cross_examine(
        self,
        question: str,
        context: Optional[str],
        frame: ProblemFrame,
        evidence: list[Evidence],
        own: AgentAssessment,
        others: list[AgentAssessment],
        names: dict[str, str],
    ) -> tuple[list[Challenge], LLMCall]:
        result = self.llm.generate(
            system=self.system_prompt,
            prompt=prompts.cross_examination_prompt(
                question, context, frame, evidence, own, others, self.spec.challenge_duty, names
            ),
            schema=CrossExaminationOutput,
            effort=self.effort,
            node="cross_examine",
            agent_id=self.spec.id,
        )
        round_no = own.round + 1
        owner_of = {c.id: a.agent_id for a in others for c in a.claims}
        valid_evidence = {e.id for e in evidence}
        challenges: list[Challenge] = []
        for draft in result.output.challenges:
            target_agent = owner_of.get(draft.target_claim_id)
            if target_agent is None:  # own claim, withdrawn claim, or an id that does not exist
                continue
            data = draft.model_dump()
            data["evidence_ids"] = [e for e in dict.fromkeys(draft.evidence_ids) if e in valid_evidence]
            challenges.append(
                Challenge(
                    id=f"CH{round_no}-{self.spec.claim_prefix}-{len(challenges) + 1}",
                    round=round_no,
                    challenger=self.spec.id,
                    target_agent=target_agent,
                    **data,
                )
            )
            if len(challenges) == MAX_CHALLENGES_PER_MEMBER:
                break
        return challenges, result.call

    def respond_and_revise(
        self,
        question: str,
        context: Optional[str],
        frame: ProblemFrame,
        evidence: list[Evidence],
        own: AgentAssessment,
        challenges: list[Challenge],
        names: dict[str, str],
    ) -> tuple[AgentAssessment, list[ChallengeResponse], Optional[LLMCall]]:
        round_no = own.round + 1
        if not challenges:
            return own.carried_forward(round_no), [], None
        result = self.llm.generate(
            system=self.system_prompt,
            prompt=prompts.revision_prompt(question, context, frame, evidence, own, challenges, names),
            schema=RevisionOutput,
            effort=self.effort,
            node="respond_and_revise",
            agent_id=self.spec.id,
        )
        challenge_ids = {c.id for c in challenges}
        responses: dict[str, ChallengeResponse] = {}
        for r in result.output.responses:
            if r.challenge_id in challenge_ids and r.challenge_id not in responses:
                responses[r.challenge_id] = ChallengeResponse(responder=self.spec.id, round=round_no, **r.model_dump())
        revised = own.revise(
            result.output,
            round=round_no,
            claim_prefix=self.spec.claim_prefix,
            challenge_ids=challenge_ids,
            evidence_ids={e.id for e in evidence},
            user_context_given=bool(context and context.strip()),
            variables=model_variables(frame),
        )
        return revised, list(responses.values()), result.call


class Judge:
    node = "judge"

    def __init__(self, llm: LLMClient, effort: str, members: Iterable[AgentSpec]) -> None:
        self.llm = llm
        self.effort = effort
        self.members = tuple(members)
        self.system_prompt = prompts.judge_system_prompt(self.members)

    def rule(
        self,
        question: str,
        context: Optional[str],
        frame: ProblemFrame,
        evidence: list[Evidence],
        assessments: list[AgentAssessment],
        challenges: list[Challenge],
        responses: list[ChallengeResponse],
        research_note: Optional[str] = None,
    ) -> tuple[Verdict, LLMCall]:
        result = self.llm.generate(
            system=self.system_prompt,
            prompt=prompts.judge_prompt(
                question, context, frame, evidence, assessments, challenges, responses, self.members, research_note
            ),
            schema=Verdict,
            effort=self.effort,
            node=self.node,
        )
        verdict = result.output.model_copy(update={"confidence": max(0.0, min(1.0, result.output.confidence))})
        return verdict, result.call
