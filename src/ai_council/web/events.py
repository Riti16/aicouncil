"""Turn council progress into a stream of small JSON events for the browser.

The same event shapes come from two sources: a live run (``update_events``, fed by
``run_council``'s ``on_update`` callback) and a replay of a saved run (``replay_events``),
so the frontend has a single code path for both.

Event types: started, frame, research, numbers, position, challenges, responses,
round_closed, verdict, done, error, log, absent (a member's AI model failed and the council
carried on without it for that step), and compare (the live grading against a single AI).
"""

from __future__ import annotations

from typing import Any, Iterator

from pydantic import BaseModel

from ..council import CouncilResult


def jsonable(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, dict):
        return {k: jsonable(v) for k, v in value.items()}
    return value


def absent_event(absence) -> dict:
    return {"type": "absent", "absence": jsonable(absence)}


def member_models(result: CouncilResult) -> dict[str, list[str]]:
    """The AI model(s) each member's requests went to, in order of first use."""
    used: dict[str, list[str]] = {}
    for c in result.calls:
        if c.agent_id and c.model not in used.setdefault(c.agent_id, []):
            used[c.agent_id].append(c.model)
    return used


def update_events(node: str, update: dict) -> list[dict]:
    """Events for one finished graph node."""
    return _node_events(node, update) + [absent_event(a) for a in update.get("absences", [])]


def _node_events(node: str, update: dict) -> list[dict]:
    if node == "frame_problem" and "frame" in update:
        return [{"type": "frame", "frame": jsonable(update["frame"])}]
    if node == "research":
        return [{"type": "research", "evidence": jsonable(update.get("evidence", [])), "note": update.get("research_note")}]
    if node in ("check_data", "simulate") and "numbers" in update:
        return [numbers_event(update["numbers"], update.get("facts", []))]
    if node == "opening_statement":
        return [{"type": "position", "assessment": jsonable(a)} for a in update.get("assessments", [])]
    if node == "cross_examine":
        calls, missed = update.get("calls", []), update.get("absences", [])
        challenger = calls[0].agent_id if calls else missed[0].agent_id if missed else None
        return [{"type": "challenges", "challenger": challenger, "challenges": jsonable(update.get("challenges", []))}]
    if node == "respond_and_revise":
        events: list[dict] = []
        for a in update.get("assessments", []):
            responses = update.get("responses", [])
            if responses:
                events.append({"type": "responses", "responder": a.agent_id, "responses": jsonable(responses)})
            events.append({"type": "position", "assessment": jsonable(a)})
        return events
    if node == "close_round" and "round" in update:
        return [{"type": "round_closed", "round": update["round"]}]
    if node == "judge" and "verdict" in update:
        return [{"type": "verdict", "verdict": jsonable(update["verdict"])}]
    return []


def numbers_event(numbers, facts) -> dict:
    """The statistical tools' report so far, and the computed facts this step added."""
    return {"type": "numbers", "numbers": jsonable(numbers), "facts": jsonable(facts)}


def compare_event(comparison) -> dict:
    """The live comparison with a single AI so far: answers, checklist, grades."""
    return {"type": "compare", "comparison": jsonable(comparison)}


def done_event(result: CouncilResult, saved_as: str | None = None) -> dict:
    return {
        "type": "done",
        "debate": jsonable(result.debate),
        "metrics": jsonable(result.metrics),
        "models": sorted({c.model for c in result.calls}),
        "member_models": member_models(result),
        "planned_models": result.planned_models,
        "saved_as": saved_as,
    }


def replay_events(result: CouncilResult, name: str) -> Iterator[tuple[float, dict]]:
    """(pause before, event) pairs that re-enact a saved run in the order it happened."""
    yield 0.0, {
        "type": "started",
        "question": result.question,
        "context": result.context,
        "replay": name,
        "models": sorted({c.model for c in result.calls}),
        "member_models": member_models(result),
        "planned_models": result.planned_models,
        "rounds": max((a.round for a in result.assessments), default=0),
    }
    yield 0.8, {"type": "frame", "frame": jsonable(result.frame)}
    yield 0.8, {"type": "research", "evidence": jsonable(result.evidence), "note": result.research_note}
    numbers = result.numbers
    facts = {f.id: f for f in result.facts}
    if numbers is not None:
        early = [facts[c.fact_id] for c in numbers.data_checks if c.fact_id in facts]
        yield 0.4, numbers_event(numbers.model_copy(update={"rounds": []}), early)

    def simulated(round_no: int):
        if numbers is None:
            return
        done = [r for r in numbers.rounds if r.round <= round_no]
        current = [r for r in done if r.round == round_no]
        if current:
            new = [facts[i] for i in current[0].fact_ids if i in facts]
            yield 0.6, numbers_event(numbers.model_copy(update={"rounds": done}), new)

    rounds = sorted({a.round for a in result.assessments})
    missed = {(a.agent_id, a.round, a.step): a for a in result.absences}
    for a in (a for a in result.assessments if a.round == 0):
        yield 1.0, {"type": "position", "assessment": jsonable(a)}
    for a in (a for a in result.absences if a.step == "opening"):
        yield 0.6, absent_event(a)
    yield 0.4, {"type": "round_closed", "round": 0}
    yield from simulated(0)
    for round_no in rounds[1:]:
        challenges = [c for c in result.challenges if c.round == round_no]
        for challenger in dict.fromkeys(c.challenger for c in challenges):
            batch = [c for c in challenges if c.challenger == challenger]
            yield 1.2, {"type": "challenges", "challenger": challenger, "challenges": jsonable(batch)}
        for a in (a for a in result.absences if a.round == round_no and a.step == "cross_examine"):
            yield 0.6, {"type": "challenges", "challenger": a.agent_id, "challenges": []}
            yield 0.0, absent_event(a)
        for a in (a for a in result.assessments if a.round == round_no):
            responses = [r for r in result.responses if r.round == round_no and r.responder == a.agent_id]
            if responses:
                yield 1.2, {"type": "responses", "responder": a.agent_id, "responses": jsonable(responses)}
            yield 0.6, {"type": "position", "assessment": jsonable(a)}
            if (a.agent_id, round_no, "reply") in missed:
                yield 0.0, absent_event(missed[(a.agent_id, round_no, "reply")])
        yield 0.4, {"type": "round_closed", "round": round_no}
        yield from simulated(round_no)
    yield 1.5, {"type": "verdict", "verdict": jsonable(result.verdict)}
    yield 0.3, done_event(result, saved_as=name)
