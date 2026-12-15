"""Shared graph state.

List fields use ``operator.add`` reducers so that parallel branches (one per council
member) append to them instead of overwriting each other. The full history is kept
rather than only the latest values, which is what makes a run traceable and lets the
UI show how positions moved between rounds.
"""

from __future__ import annotations

import operator
from typing import Annotated, Optional, TypedDict

from .schemas import Absence, AgentAssessment, Challenge, ChallengeResponse, Evidence, LLMCall, NumbersReport, ProblemFrame, Verdict


class CouncilState(TypedDict, total=False):
    # Input
    question: str
    context: Optional[str]

    # Problem analysis and research
    frame: ProblemFrame
    evidence: list[Evidence]
    research_note: Optional[str]  # why the ledger is empty, if research failed or was skipped

    # Statistical tools: computed facts (N-1, N-2, ...) join the ledger; the report feeds the UI.
    facts: Annotated[list[Evidence], operator.add]
    numbers: NumbersReport

    # Every position statement from every member, all rounds (round 0 = opening).
    assessments: Annotated[list[AgentAssessment], operator.add]

    # Debate transcript, all rounds.
    challenges: Annotated[list[Challenge], operator.add]
    responses: Annotated[list[ChallengeResponse], operator.add]

    # Steps members could not take because their model failed; the council carried on.
    absences: Annotated[list[Absence], operator.add]

    # Last completed round (0 after opening statements).
    round: int

    # Outcome
    verdict: Verdict

    # Telemetry for every model call, in completion order.
    calls: Annotated[list[LLMCall], operator.add]


class MemberTask(TypedDict, total=False):
    """Payload sent to a single member's branch.

    A member node receives only this payload, never the full state. What a member can see
    is therefore decided by the graph: in the opening round, nothing from the other
    members; in cross-examination, the others' current positions; when revising, its own
    position and the challenges aimed at it.
    """

    agent_id: str
    round: int
    question: str
    context: Optional[str]
    frame: ProblemFrame
    evidence: list[Evidence]
    positions: list[AgentAssessment]
    challenges: list[Challenge]
