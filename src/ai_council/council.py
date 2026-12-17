"""Public entry point: run a decision through the council and get a traceable record."""

from __future__ import annotations

import time
from typing import Callable, Iterable, Mapping, Optional

from pydantic import BaseModel

from . import prompts
from .agents.specs import COUNCIL_MEMBERS, AgentSpec
from .config import CouncilConfig
from .graph import build_council_graph, latest_positions
from .llm import LLMClient, create_llm
from .schemas import (
    Absence,
    AgentAssessment,
    Challenge,
    ChallengeResponse,
    Evidence,
    LLMCall,
    NumbersReport,
    ProblemFrame,
    ResponseKind,
    Verdict,
)

UpdateHandler = Callable[[str, dict], None]


class DebateStats(BaseModel):
    """How much the debate actually moved. Feeds the Phase 3 evaluation of debate dynamics."""

    rounds: int
    evidence_items: int
    challenges: int
    concessions: int  # concede + partially_concede
    rebuttals: int
    unanswered: int
    claims_withdrawn: int
    stance_changes: int
    unexplained_shifts: int
    # None in runs recorded before these were counted.
    full_concessions: Optional[int] = None
    partial_concessions: Optional[int] = None
    concessions_without_error: Optional[int] = None  # gave way without naming what the challenge proved wrong
    points_standing: Optional[int] = None  # claims that survived the debate
    points_unruled: Optional[int] = None  # of those, how many the Judge did not rule on (added to its uncertainties)


class RunMetrics(BaseModel):
    llm_calls: int
    input_tokens: int
    output_tokens: int
    cost_usd: float
    wall_time_s: float


class CouncilResult(BaseModel):
    """Complete record of one council run: inputs, evidence, every position in every round,
    the debate transcript, the verdict, and telemetry."""

    question: str
    context: Optional[str] = None
    frame: ProblemFrame
    evidence: list[Evidence] = []
    research_note: Optional[str] = None
    facts: list[Evidence] = []  # computed by the statistical tools (N-1, N-2, ...)
    numbers: Optional[NumbersReport] = None
    assessments: list[AgentAssessment]
    challenges: list[Challenge] = []
    responses: list[ChallengeResponse] = []
    absences: list[Absence] = []  # steps members missed because their AI model failed
    planned_models: dict[str, str] = {}  # member id -> its own AI model at the start (with Mix AI models)
    verdict: Verdict
    calls: list[LLMCall]
    debate: DebateStats
    metrics: RunMetrics

    def positions(self, round: int = 0) -> dict[str, AgentAssessment]:
        return {a.agent_id: a for a in self.assessments if a.round == round}

    def final_positions(self) -> dict[str, AgentAssessment]:
        return {a.agent_id: a for a in latest_positions(self.assessments)}


def run_council(
    question: str,
    *,
    context: Optional[str] = None,
    llm: Optional[LLMClient] = None,
    config: CouncilConfig = CouncilConfig(),
    members: Iterable[AgentSpec] = COUNCIL_MEMBERS,
    on_update: Optional[UpdateHandler] = None,
    research_llm: Optional[LLMClient] = None,
    judge_llm: Optional[LLMClient] = None,
    member_llms: Optional[Mapping[str, LLMClient]] = None,
) -> CouncilResult:
    """Run the council on ``question``.

    ``on_update(node_name, update)`` is called as each node finishes, which is how the CLI
    (and later the UI) shows the council working in real time.
    """
    if not question or not question.strip():
        raise ValueError("question must be a non-empty string")

    graph = build_council_graph(
        llm or create_llm(), config, members, research_llm=research_llm, judge_llm=judge_llm, member_llms=member_llms
    )
    # Read now: a member's model can change during the session if it fails.
    planned = {agent_id: m.model for agent_id, m in (member_llms or {}).items() if getattr(m, "model", None)}
    inputs = {"question": question.strip(), "context": context}
    run_config: dict = {"recursion_limit": 25 + 8 * config.max_rounds}
    if config.max_concurrency:
        run_config["max_concurrency"] = config.max_concurrency

    start = time.perf_counter()
    final: dict = {}
    for mode, data in graph.stream(inputs, config=run_config, stream_mode=["updates", "values"]):
        if mode == "values":
            final = data
        elif on_update is not None:
            for node, update in data.items():
                on_update(node, update or {})
    wall_time = time.perf_counter() - start

    calls: list[LLMCall] = final.get("calls", [])
    assessments: list[AgentAssessment] = final.get("assessments", [])
    challenges: list[Challenge] = final.get("challenges", [])
    responses: list[ChallengeResponse] = final.get("responses", [])
    evidence: list[Evidence] = final.get("evidence", [])
    return CouncilResult(
        question=final["question"],
        context=final.get("context"),
        frame=final["frame"],
        evidence=evidence,
        research_note=final.get("research_note"),
        facts=final.get("facts", []),
        numbers=final.get("numbers"),
        assessments=assessments,
        challenges=challenges,
        responses=responses,
        absences=final.get("absences", []),
        planned_models=planned,
        verdict=final["verdict"],
        calls=calls,
        debate=debate_stats(assessments, challenges, responses, evidence, final["verdict"]),
        metrics=RunMetrics(
            llm_calls=len(calls),
            input_tokens=sum(c.input_tokens for c in calls),
            output_tokens=sum(c.output_tokens for c in calls),
            cost_usd=round(sum(c.cost_usd for c in calls), 6),
            wall_time_s=round(wall_time, 3),
        ),
    )


def estimate_calls(config: CouncilConfig, members: int = len(COUNCIL_MEMBERS), *, research: bool = True) -> int:
    """Model calls for one run: framing, research, opening statements, every debate round
    (cross-examination + revision per member), and the Judge. A member whose revision comes back
    incomplete costs one follow-up request more, only when that happens, so it is not counted here."""
    return 1 + int(research and config.research) + members + 2 * members * config.max_rounds + 1


def debate_stats(
    assessments: list[AgentAssessment],
    challenges: list[Challenge],
    responses: list[ChallengeResponse],
    evidence: list[Evidence],
    verdict: Optional[Verdict] = None,
) -> DebateStats:
    answered = {r.challenge_id for r in responses}
    gave_way = [r for r in responses if r.response != ResponseKind.REBUT]
    standing = prompts.standing_claims(assessments, challenges, responses)
    ruled = {r.claim_id for r in verdict.claim_rulings} if verdict is not None else set()
    opening = {a.agent_id: a for a in assessments if a.round == 0}
    final = latest_positions(assessments)
    return DebateStats(
        rounds=max((a.round for a in assessments), default=0),
        evidence_items=len(evidence),
        challenges=len(challenges),
        concessions=sum(r.response in (ResponseKind.CONCEDE, ResponseKind.PARTIALLY_CONCEDE) for r in responses),
        rebuttals=sum(r.response == ResponseKind.REBUT for r in responses),
        unanswered=sum(c.id not in answered for c in challenges),
        claims_withdrawn=sum(len(a.withdrawn_claim_ids) for a in final),
        stance_changes=sum(a.stance != opening[a.agent_id].stance for a in final if a.agent_id in opening),
        unexplained_shifts=sum(a.unexplained_shift for a in assessments),
        full_concessions=sum(r.response == ResponseKind.CONCEDE for r in responses),
        partial_concessions=sum(r.response == ResponseKind.PARTIALLY_CONCEDE for r in responses),
        concessions_without_error=sum(not r.error_shown.strip() for r in gave_way),
        points_standing=len(standing),
        points_unruled=sum(c.id not in ruled for _, c in standing) if verdict is not None else None,
    )


# Ruling labels the Judge used before rulings became a fixed list, mapped to the closest current one.
_LEGACY_RULINGS = {"withdrawn": "rejected", "narrowed": "discounted", "amended": "discounted", "weakened": "discounted"}


def load_council_result(text: str) -> CouncilResult:
    """Load a saved run, upgrading files written by earlier versions of the record format."""
    import json

    from pydantic import ValidationError

    try:
        return CouncilResult.model_validate_json(text)
    except ValidationError:
        data = json.loads(text)
    if not isinstance(data, dict) or "verdict" not in data or "assessments" not in data:
        raise ValueError("not a council run")
    for a in data["assessments"]:
        for c in a.get("claims", []):
            c.setdefault("evidence_ids", [])
    verdict = data["verdict"]
    verdict.setdefault("debate_summary", "")
    verdict.setdefault("plain_summary", "")
    known = {"decisive", "accepted", "discounted", "rejected"}
    for r in verdict.get("claim_rulings", []):
        value = str(r.get("ruling", "")).lower()
        if value not in known:
            r["ruling"] = next((v for k, v in _LEGACY_RULINGS.items() if k in value), "discounted")
    for risk in verdict.get("key_risks", []):
        if str(risk.get("severity", "")).lower() not in ("high", "medium", "low"):
            risk["severity"] = "medium"
    if "debate" not in data:
        assessments = [AgentAssessment.model_validate(a) for a in data["assessments"]]
        challenges = [Challenge.model_validate(c) for c in data.get("challenges", [])]
        responses = [ChallengeResponse.model_validate(r) for r in data.get("responses", [])]
        evidence = [Evidence.model_validate(e) for e in data.get("evidence", [])]
        data["debate"] = debate_stats(assessments, challenges, responses, evidence).model_dump()
    return CouncilResult.model_validate(data)
