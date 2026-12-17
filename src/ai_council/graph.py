"""LangGraph wiring for the council.

    START -> frame_problem -> research -> check_data -> [Send x N] opening_statement
          -> close_round -> simulate
    simulate --(more debate?)--> [Send x N] cross_examine -> exchange_challenges
                                 -> [Send x N] respond_and_revise -> close_round
    simulate --(done)--> judge -> END

Members run in parallel via ``Send``; each branch receives only the payload the protocol
allows it to see (see ``MemberTask``). ``close_round`` and ``exchange_challenges`` are join
points: LangGraph runs them once, after every parallel branch of the step has finished.

``check_data`` and ``simulate`` are the statistical tools: plain code, no model calls. Their
results join the evidence ledger as computed facts (N-1, N-2, ...).
"""

from __future__ import annotations

import logging
from typing import Iterable, Mapping, Optional, Union

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from .agents.roles import CouncilMember, Framer, Judge, Researcher
from .agents.specs import COUNCIL_MEMBERS, AgentSpec
from .config import CouncilConfig
from .llm import CouncilLLMError, LLMClient, retry_when_busy
from .schemas import Absence, AgentAssessment, NumbersReport
from .state import CouncilState, MemberTask
from .tools import check_model, estimates_key, fix_counts, run_data_checks, run_simulation


log = logging.getLogger("ai_council")

# A council needs at least this many opening statements to debate; with fewer the run stops.
MIN_MEMBERS = 2


def build_council_graph(
    llm: LLMClient,
    config: CouncilConfig = CouncilConfig(),
    members: Iterable[AgentSpec] = COUNCIL_MEMBERS,
    *,
    research_llm: Optional[LLMClient] = None,
    judge_llm: Optional[LLMClient] = None,
    member_llms: Optional[Mapping[str, LLMClient]] = None,
):
    """Build the council graph.

    ``research_llm`` and ``judge_llm`` let those two steps use a different model or provider
    from the members, e.g. members on a free OpenRouter model with research on Gemini's
    Google Search. ``member_llms`` gives members their own models (by member id); a member
    whose model fails falls back to ``llm``.

    A member whose request still fails is left out of that step and the council carries on;
    the Judge is told why. Only a spent daily quota, or fewer than two opening statements,
    stops the run.
    """
    members = tuple(members)
    if len({m.id for m in members}) != len(members):
        raise ValueError("Council member ids must be unique.")
    if len({m.claim_prefix for m in members}) != len(members):
        raise ValueError("Council member claim prefixes must be unique.")
    if config.max_rounds < 0:
        raise ValueError("max_rounds must be 0 or more.")

    framer = Framer(llm, config.framing_effort)
    researcher = Researcher(research_llm or llm, config.research_effort, fatal_quota=research_llm is None)
    council = {
        m.id: CouncilMember(m, (member_llms or {}).get(m.id, llm), config.member_effort, fallback=llm) for m in members
    }
    judge = Judge(judge_llm or llm, config.judge_effort, members)
    names = {m.id: m.name for m in members}

    def task(state: CouncilState, agent_id: str, **extra) -> MemberTask:
        return MemberTask(
            agent_id=agent_id,
            question=state["question"],
            context=state.get("context"),
            frame=state["frame"],
            evidence=ledger(state),
            **extra,
        )

    # -- nodes ---------------------------------------------------------------

    def frame_problem(state: CouncilState) -> dict:
        frame, call = retry_when_busy(
            "Framing the question", lambda: framer.frame(state["question"], state.get("context")), framer.llm
        )
        return {"frame": frame, "calls": [call]}

    def research(state: CouncilState) -> dict:
        if not config.research:
            return {"evidence": [], "research_note": "web research was turned off for this run"}
        evidence, call, note = researcher.research(state["question"], state.get("context"), state["frame"])
        return {"evidence": evidence, "research_note": note, "calls": [call] if call else []}

    def check_data(state: CouncilState) -> dict:
        frame = state["frame"]
        model, note = check_model(frame.decision_model)
        source = f"{state['question']}\n{state.get('context') or ''}"
        points = [fix_counts(p, source) for p in frame.data_points]
        results, facts = run_data_checks(points, first_fact=len(state.get("facts", [])) + 1)
        frame = frame.model_copy(update={"decision_model": model or frame.decision_model.none(), "data_points": points})
        return {"frame": frame, "numbers": NumbersReport(model=model, note=note, data_checks=results), "facts": facts}

    def missed(agent_id: str, round_no: int, step: str, error: CouncilLLMError) -> Absence:
        if error.quota_exhausted:  # every later request would fail the same way
            raise error
        log.warning("%s could not take part in this step (%s): %s", names[agent_id], step, error)
        return Absence(agent_id=agent_id, round=round_no, step=step, reason=str(error)[:300])

    def opening_statement(t: MemberTask) -> dict:
        try:
            assessment, call = council[t["agent_id"]].opening_statement(
                t["question"], t["context"], t["frame"], t["evidence"]
            )
        except CouncilLLMError as e:
            return {"absences": [missed(t["agent_id"], 0, "opening", e)]}
        return {"assessments": [assessment], "calls": [call]}

    def close_round(state: CouncilState) -> dict:
        heard = {a.agent_id for a in state.get("assessments", []) if a.round == 0}
        if len(heard) < MIN_MEMBERS:
            raise CouncilLLMError(
                f"Only {len(heard)} of {len(council)} members could give an opening statement, because their AI "
                "models failed, so there is no council to debate. Try again in a few minutes."
            )
        return {"round": max(a.round for a in state["assessments"])}

    def simulate(state: CouncilState) -> dict:
        numbers = state.get("numbers")
        if numbers is None or numbers.model is None:
            return {}
        positions = latest_positions(state["assessments"])
        if numbers.rounds:
            previous = [a for a in state["assessments"] if a.round == numbers.rounds[-1].round]
            if estimates_key(previous) == estimates_key(positions):
                return {}  # nobody changed a number, so the results would be identical
        result, facts = run_simulation(
            numbers.model, positions, state["round"], names, first_fact=len(state.get("facts", [])) + 1
        )
        return {"numbers": numbers.model_copy(update={"rounds": [*numbers.rounds, result]}), "facts": facts}

    def cross_examine(t: MemberTask) -> dict:
        own = next(p for p in t["positions"] if p.agent_id == t["agent_id"])
        others = [p for p in t["positions"] if p.agent_id != t["agent_id"]]
        try:
            challenges, call = council[t["agent_id"]].cross_examine(
                t["question"], t["context"], t["frame"], t["evidence"], own, others, names
            )
        except CouncilLLMError as e:
            return {"absences": [missed(t["agent_id"], own.round + 1, "cross_examine", e)]}
        return {"challenges": challenges, "calls": [call]}

    def exchange_challenges(state: CouncilState) -> dict:
        return {}

    def respond_and_revise(t: MemberTask) -> dict:
        (own,) = t["positions"]
        try:
            revised, responses, calls = council[t["agent_id"]].respond_and_revise(
                t["question"], t["context"], t["frame"], t["evidence"], own, t["challenges"], names
            )
        except CouncilLLMError as e:
            absence = missed(t["agent_id"], own.round + 1, "reply", e)
            kept = own.carried_forward(own.round + 1).model_copy(
                update={"revision_note": "Could not reply to its challenges: its AI model failed. Earlier position kept."}
            )
            return {"assessments": [kept], "absences": [absence]}
        return {"assessments": [revised], "responses": responses, "calls": calls}

    def judge_node(state: CouncilState) -> dict:
        verdict, call = retry_when_busy(
            "The Judge",
            lambda: judge.rule(
                state["question"],
                state.get("context"),
                state["frame"],
                ledger(state),
                state["assessments"],
                state.get("challenges", []),
                state.get("responses", []),
                state.get("research_note"),
                state.get("absences", []),
            ),
            judge.llm,
        )
        return {"verdict": verdict, "calls": [call]}

    # -- routing -------------------------------------------------------------

    def convene_council(state: CouncilState) -> list[Send]:
        return [Send("opening_statement", task(state, agent_id, round=0)) for agent_id in council]

    def after_round(state: CouncilState) -> Union[str, list[Send]]:
        completed = state["round"]
        if completed >= config.max_rounds or (completed > 0 and not debate_moved(state["assessments"], completed)):
            return "judge"
        positions = latest_positions(state["assessments"])
        heard = {p.agent_id for p in positions}  # members whose opening failed sit the debate out
        return [
            Send("cross_examine", task(state, agent_id, round=completed, positions=positions))
            for agent_id in council
            if agent_id in heard
        ]

    def dispatch_challenges(state: CouncilState) -> list[Send]:
        round_no = state["round"] + 1
        current = [c for c in state.get("challenges", []) if c.round == round_no]
        latest = {p.agent_id: p for p in latest_positions(state["assessments"])}
        return [
            Send(
                "respond_and_revise",
                task(
                    state,
                    agent_id,
                    round=state["round"],
                    positions=[latest[agent_id]],
                    challenges=[c for c in current if c.target_agent == agent_id],
                ),
            )
            for agent_id in council
            if agent_id in latest
        ]

    graph = StateGraph(CouncilState)
    graph.add_node("frame_problem", frame_problem)
    graph.add_node("research", research)
    graph.add_node("check_data", check_data)
    graph.add_node("opening_statement", opening_statement)
    graph.add_node("close_round", close_round)
    graph.add_node("simulate", simulate)
    graph.add_node("cross_examine", cross_examine)
    graph.add_node("exchange_challenges", exchange_challenges)
    graph.add_node("respond_and_revise", respond_and_revise)
    graph.add_node("judge", judge_node)

    graph.add_edge(START, "frame_problem")
    graph.add_edge("frame_problem", "research")
    graph.add_edge("research", "check_data")
    graph.add_conditional_edges("check_data", convene_council, ["opening_statement"])
    graph.add_edge("opening_statement", "close_round")
    graph.add_edge("close_round", "simulate")
    graph.add_conditional_edges("simulate", after_round, ["cross_examine", "judge"])
    graph.add_edge("cross_examine", "exchange_challenges")
    graph.add_conditional_edges("exchange_challenges", dispatch_challenges, ["respond_and_revise"])
    graph.add_edge("respond_and_revise", "close_round")
    graph.add_edge("judge", END)
    return graph.compile()


def ledger(state: CouncilState) -> list:
    """What members and the Judge see as evidence: web findings, then computed facts."""
    return [*state.get("evidence", []), *state.get("facts", [])]


def latest_positions(assessments: list[AgentAssessment]) -> list[AgentAssessment]:
    latest: dict[str, AgentAssessment] = {}
    for a in assessments:
        if a.agent_id not in latest or a.round > latest[a.agent_id].round:
            latest[a.agent_id] = a
    return list(latest.values())


def debate_moved(assessments: list[AgentAssessment], round_no: int) -> bool:
    """Whether anything changed in ``round_no``: a stance, a withdrawn, amended or new claim."""
    by_key = {(a.agent_id, a.round): a for a in assessments}
    for a in assessments:
        if a.round != round_no:
            continue
        before = by_key.get((a.agent_id, round_no - 1))
        if before is None:
            continue
        if a.stance != before.stance or len(a.withdrawn_claim_ids) > len(before.withdrawn_claim_ids):
            return True
        if any(c.amended_round == round_no or c.introduced_round == round_no for c in a.claims):
            return True
    return False
