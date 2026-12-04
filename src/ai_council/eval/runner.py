"""Run arms over scenarios and grade the outputs, resumably.

Free model tiers allow a few dozen requests a day, so an evaluation is spread over several
days. Every result is appended to a JSONL file as soon as it exists; a rerun skips work
already done, and an exhausted quota pauses the run cleanly instead of losing progress.
Scenarios are run in order with all arms for a scenario together, so a partial run still
yields paired comparisons.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Optional, TypeVar

from pydantic import BaseModel

from ..config import CouncilConfig
from ..llm import CouncilLLMError, LLMClient
from .arms import PAIRED_NO_DEBATE_CALLS, ArmResult, calls_per_run, make_arm, run_council_pair, timed
from .grading import Grade, PairwiseResult, compare, grade
from .scenarios import Scenario

M = TypeVar("M", bound=BaseModel)
Progress = Callable[[str], None]


class EvalStore:
    """One evaluation's results on disk: ``outputs.jsonl``, ``grades.jsonl``, ``pairwise.jsonl``."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _read(self, name: str, model: type[M]) -> list[M]:
        path = self.root / name
        if not path.exists():
            return []
        return [model.model_validate_json(line) for line in path.read_text().splitlines() if line.strip()]

    def _append(self, name: str, item: BaseModel) -> None:
        with (self.root / name).open("a") as f:
            f.write(item.model_dump_json() + "\n")

    def outputs(self) -> list[ArmResult]:
        """Latest result per (scenario, arm, repeat)."""
        latest: dict[tuple, ArmResult] = {}
        for r in self._read("outputs.jsonl", ArmResult):
            latest[r.key] = r
        return list(latest.values())

    def grades(self) -> list[Grade]:
        latest: dict[tuple, Grade] = {}
        for g in self._read("grades.jsonl", Grade):
            latest[g.key] = g
        return list(latest.values())

    def pairwise(self) -> list[PairwiseResult]:
        return self._read("pairwise.jsonl", PairwiseResult)

    def add_output(self, r: ArmResult) -> None:
        self._append("outputs.jsonl", r)

    def add_grade(self, g: Grade) -> None:
        self._append("grades.jsonl", g)

    def add_pairwise(self, p: PairwiseResult) -> None:
        self._append("pairwise.jsonl", p)

    def write_meta(self, meta: dict) -> None:
        (self.root / "meta.json").write_text(json.dumps(meta, indent=2))


@dataclass
class RunStatus:
    completed: int = 0
    failed: int = 0
    paused: bool = False
    reason: Optional[str] = None
    remaining: int = 0
    notes: list[str] = field(default_factory=list)


def pending_runs(
    store: EvalStore, scenarios: Iterable[Scenario], arms: Iterable[str], repeats: int, retry_errors: bool = False
) -> list[tuple[Scenario, str, int]]:
    done = {r.key for r in store.outputs() if r.error is None or not retry_errors}
    return [
        (s, arm, rep)
        for s in scenarios
        for rep in range(repeats)
        for arm in arms
        if (s.id, arm, rep) not in done
    ]


def run_eval(
    store: EvalStore,
    scenarios: list[Scenario],
    arms: list[str],
    llm: LLMClient,
    *,
    repeats: int = 1,
    base_config: CouncilConfig = CouncilConfig(research=False),
    judge_llm: Optional[LLMClient] = None,
    retry_errors: bool = False,
    on_progress: Optional[Progress] = None,
    can_afford: Optional[Callable[[int], bool]] = None,
) -> RunStatus:
    """Run every pending (scenario, arm, repeat).

    When both ``council`` and ``council_no_debate`` are pending for a scenario, they come
    from one council run (see ``run_council_pair``): 15 calls instead of 20.

    ``can_afford(calls)`` is checked before each run with the number of calls it needs;
    returning False pauses the evaluation so a run is never cut off halfway by a daily quota."""
    say = on_progress or (lambda _: None)
    runners = {arm: make_arm(arm, llm, base_config=base_config, judge_llm=judge_llm) for arm in arms}
    debate_config = CouncilConfig(**{**base_config.__dict__, "max_rounds": max(1, base_config.max_rounds)})
    todo = pending_runs(store, scenarios, arms, repeats, retry_errors)
    pending = {(s.id, arm, rep) for s, arm, rep in todo}
    status = RunStatus(remaining=len(todo))

    def record(result: ArmResult) -> None:
        store.add_output(result)
        status.remaining -= 1
        if result.error:
            status.failed += 1
            say(f"  failed: {result.error}")
        else:
            status.completed += 1

    for scenario, arm, rep in todo:
        paired = arm == "council" and (scenario.id, "council_no_debate", rep) in pending
        if arm == "council_no_debate" and (scenario.id, "council", rep) in pending:
            continue  # produced together with the council run for this scenario
        needed = calls_per_run(arm) + (PAIRED_NO_DEBATE_CALLS if paired else 0)
        if can_afford is not None and not can_afford(needed):
            status.paused, status.reason = True, f"not enough quota left today for the next run ({needed} calls)"
            break
        say(f"{scenario.id} / {arm}{' + council_no_debate' if paired else ''} / run {rep + 1}")
        base = {"scenario_id": scenario.id, "repeat": rep}
        try:
            if paired:
                pair = run_council_pair(llm, scenario.question, scenario.context, config=debate_config, judge_llm=judge_llm)
                decision, calls, debate, seconds = pair.council
                record(ArmResult(**base, arm="council", decision=decision, calls=calls, debate=debate, wall_time_s=seconds))
                if pair.no_debate is not None:
                    nd_decision, nd_calls, nd_seconds = pair.no_debate
                    record(ArmResult(**base, arm="council_no_debate", decision=nd_decision, calls=nd_calls, wall_time_s=nd_seconds))
                else:
                    record(ArmResult(**base, arm="council_no_debate", error=pair.no_debate_error))
            else:
                decision, calls, debate, seconds = timed(runners[arm], scenario.question, scenario.context)
                record(ArmResult(**base, arm=arm, decision=decision, calls=calls, debate=debate, wall_time_s=seconds))
        except CouncilLLMError as e:
            if e.quota_exhausted:
                status.paused, status.reason = True, str(e)
                break
            record(ArmResult(**base, arm=arm, error=str(e)))
    return status


def grade_outputs(
    store: EvalStore,
    scenarios: list[Scenario],
    grader: LLMClient,
    *,
    pairwise: Optional[tuple[str, str]] = None,
    on_progress: Optional[Progress] = None,
) -> RunStatus:
    """Grade every output that has no grade yet; optionally compare two arms head to head."""
    say = on_progress or (lambda _: None)
    by_id = {s.id: s for s in scenarios}
    graded = {g.key for g in store.grades()}
    outputs = [r for r in store.outputs() if r.decision is not None and r.scenario_id in by_id]
    todo = [r for r in outputs if r.key not in graded]
    pairs_done = {(p.scenario_id, p.repeat) for p in store.pairwise()}
    pair_todo = []
    if pairwise:
        index = {r.key: r for r in outputs}
        for (sid, arm, rep), r in index.items():
            other = index.get((sid, pairwise[1], rep))
            if arm == pairwise[0] and other is not None and (sid, rep) not in pairs_done:
                pair_todo.append((r, other))

    status = RunStatus(remaining=len(todo) + len(pair_todo))
    try:
        for r in todo:
            say(f"grading {r.scenario_id} / {r.arm} / run {r.repeat + 1}")
            store.add_grade(grade(grader, by_id[r.scenario_id], r.arm, r.repeat, r.decision))
            status.completed += 1
            status.remaining -= 1
        for a, b in pair_todo:
            say(f"comparing {a.arm} vs {b.arm} on {a.scenario_id} / run {a.repeat + 1}")
            store.add_pairwise(compare(grader, by_id[a.scenario_id], a.repeat, a.arm, a.decision, b.arm, b.decision))
            status.completed += 1
            status.remaining -= 1
    except CouncilLLMError as e:
        if not e.quota_exhausted:
            raise
        status.paused, status.reason = True, str(e)
    return status


def plan_calls(
    scenarios: list[Scenario],
    arms: list[str],
    repeats: int,
    *,
    store: Optional[EvalStore] = None,
    pairwise: bool = False,
    members: int = 4,
    rounds: int = 1,
) -> dict:
    """How many model calls the remaining work needs, split into arm runs and grading."""
    if store is not None:
        todo = pending_runs(store, scenarios, arms, repeats)
    else:
        todo = [(s, a, r) for s in scenarios for r in range(repeats) for a in arms]
    per_arm: dict[str, int] = {}
    pending = {(s.id, arm, rep) for s, arm, rep in todo}
    for s, arm, rep in todo:
        paired = arm == "council_no_debate" and (s.id, "council", rep) in pending
        cost = PAIRED_NO_DEBATE_CALLS if paired else calls_per_run(arm, members, rounds)
        per_arm[arm] = per_arm.get(arm, 0) + cost
    arm_calls = sum(per_arm.values())
    grading_calls = len(todo) + (2 * len(scenarios) * repeats if pairwise else 0)
    return {
        "runs": len(todo),
        "arm_calls": arm_calls,
        "per_arm": per_arm,
        "grading_calls": grading_calls,
        "total": arm_calls + grading_calls,
    }
