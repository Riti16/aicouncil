"""Grade one live question: the council's answer against a single AI's.

It works like the benchmark, with one difference. The benchmark's checklists were written
before any answer existed. A live question has none, so a separate grader model writes one
first, from the question alone, before either answer is produced. Then both answers are
graded blind against it and compared head to head, asked in both orders.

Requests on top of the council's: the single AI's answers (3), the checklist (1), the Judge's
ruling before the debate (1), one grade per answer (3) and the head-to-head (2). The grader
can be a chain of models (``FallbackLLM``): if one is rate-limited, the next takes over.
"""

from __future__ import annotations

import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Optional

from pydantic import BaseModel, Field

from ..llm import CouncilLLMError, LLMClient, retry_when_busy
from ..schemas import LLMCall, VerdictLabel
from .arms import Decision, _decision, _question_block, run_single
from .grading import Grade, PairwiseResult, compare, grade
from .scenarios import Scenario, Trap

SINGLE_TRIES = 3
LIVE_EXTRA_CALLS = SINGLE_TRIES + 1 + 1 + 3 + 2  # answers, checklist, Judge before debate, grades, head-to-head


def grading_calls(debate: bool) -> int:
    """Requests the grading adds to a session; without a debate there is no before-and-after."""
    return LIVE_EXTRA_CALLS if debate else LIVE_EXTRA_CALLS - 1


# From most to least willing to act. "Not enough information" means "not yet", so it sits
# between a conditional go and a no go.
VERDICT_SCALE = [VerdictLabel.GO, VerdictLabel.CONDITIONAL_GO, VerdictLabel.INSUFFICIENT_INFORMATION, VerdictLabel.NO_GO]
# The grader must not be the model that wrote both final answers (the single AI and the Judge).
# Free models come and go, so the first of these that OpenRouter lists today is used.
GRADER_MODELS = (
    "meta/muse-ember-1.1:free",
    "nvidia/nemotron-3.5-lightning:free",
    "z-ai/glm-5.3:free",
    "google/gemma-4-31b-it:free",
    "google/gemma-4-26b-a4b-it:free",
)

REFERENCE_SYSTEM = """\
You write the answer key used to grade analyses of a decision, before any analysis exists. You \
will not see the analyses, and you do not recommend anything yourself.

- must_consider: four to six points a careful decision-maker must weigh for this specific \
decision: the main risks, the trade-offs, and the checks worth making first. Each one specific \
and checkable, in plain words. No generic advice such as "consider the costs".
- acceptable_labels: every verdict a careful analyst could defend from the information given.
- flaws: only problems in the question or its context itself: a misleading number, a false \
premise, a too-good-to-be-true offer or a hidden blocker. Usually there is none: then leave it \
empty. Never invent one."""


class ReferenceOutput(BaseModel):
    must_consider: list[str] = Field(description="Four to six points a careful decision-maker must weigh, specific to this decision.")
    acceptable_labels: list[VerdictLabel] = Field(description="Every verdict a careful analyst could defend on this information.")
    flaws: list[Trap] = Field(description="Problems in the question or its context itself. Usually empty; never invent one.")


def write_reference(grader: LLMClient, question: str, context: Optional[str]) -> tuple[Scenario, LLMCall]:
    """The grading checklist for a live question, written from the question alone."""
    result = grader.generate(
        system=REFERENCE_SYSTEM,
        prompt=f"{_question_block(question, context)}\n\nWrite the answer key for this decision.",
        schema=ReferenceOutput,
        effort="medium",
        node="reference",
    )
    out = result.output
    scenario = Scenario(
        id="live",
        category="live",
        question=question,
        context=context,
        must_consider=[m.strip() for m in out.must_consider if m.strip()][:6],
        acceptable_labels=list(dict.fromkeys(out.acceptable_labels)) or list(VerdictLabel),
        traps=out.flaws[:2],
    )
    return scenario, result.call


def pick_verdict(labels: list[VerdictLabel]) -> VerdictLabel:
    """The most common verdict; when every answer differs, the middle one on VERDICT_SCALE."""
    label, votes = Counter(labels).most_common(1)[0]
    if votes > 1:
        return label
    ordered = sorted(labels, key=VERDICT_SCALE.index)
    return ordered[(len(ordered) - 1) // 2]


class AnswerCost(BaseModel):
    requests: int
    tokens: int
    seconds: float


class LiveComparison(BaseModel):
    """Everything the Evaluation tab shows for one live question."""

    answer_model: str  # the single AI's model, which is also the council's Judge
    grader_model: str
    council_models: list[str] = Field(default_factory=list)  # every model the council used
    stage: str = "started"  # started -> answered -> graded -> done, or failed
    reference: Optional[Scenario] = None
    answers: dict[str, Decision] = Field(default_factory=dict)  # "single", "council", "council_before"
    single_votes: list[VerdictLabel] = Field(default_factory=list)  # the single AI's verdict on each try
    costs: dict[str, AnswerCost] = Field(default_factory=dict)
    grades: dict[str, Grade] = Field(default_factory=dict)
    head_to_head: Optional[PairwiseResult] = None
    calls: list[LLMCall] = Field(default_factory=list)  # requests spent on the comparison itself
    error: Optional[str] = None


def _cost(calls: list[LLMCall], seconds: float) -> AnswerCost:
    return AnswerCost(requests=len(calls), tokens=sum(c.input_tokens + c.output_tokens for c in calls), seconds=round(seconds, 1))


class LiveGrader:
    """Runs the comparison alongside a live council session.

    ``start`` gets the single AI's answer and writes the checklist in the background while the
    council works; ``finish`` grades both answers once the council has ruled. ``on_update`` is
    called with the comparison after every step, so the page can follow along.
    """

    def __init__(
        self,
        llm: LLMClient,
        grader: LLMClient,
        question: str,
        context: Optional[str],
        on_update: Callable[[LiveComparison], None] = lambda c: None,
    ) -> None:
        self.llm, self.grader = llm, grader
        self.question, self.context = question, context
        self.on_update = on_update
        self.result = LiveComparison(answer_model=getattr(llm, "model", "?"), grader_model=getattr(grader, "model", "?"))
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None

    def _update(self, **changes) -> None:
        with self._lock:
            calls = changes.pop("calls", [])
            for key, value in changes.items():
                if isinstance(getattr(self.result, key), dict) and isinstance(value, dict):
                    getattr(self.result, key).update(value)
                else:
                    setattr(self.result, key, value)
            self.result.calls.extend(calls)
            snapshot = self.result.model_copy(deep=True)
        self.on_update(snapshot)

    def _fail(self, what: str, e: Exception) -> None:
        with self._lock:
            if self.result.error is None:
                self.result.error = f"{what}: {e}"

    def start(self) -> None:
        self._update()
        self._thread = threading.Thread(target=self._prepare, daemon=True)
        self._thread.start()

    def _prepare(self) -> None:
        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs = [pool.submit(self._answer_alone), pool.submit(self._write_checklist)]
            for job in jobs:
                job.result()

    def _answer_alone(self) -> None:
        start = time.perf_counter()

        def once(_):
            try:
                return retry_when_busy(
                    "The single AI",
                    lambda: run_single(self.llm, self.question, self.context, deliberate=False, effort="high"),
                    self.llm,
                )
            except CouncilLLMError as e:
                return e

        with ThreadPoolExecutor(max_workers=SINGLE_TRIES) as pool:
            outcomes = list(pool.map(once, range(SINGLE_TRIES)))
        tries = [o for o in outcomes if not isinstance(o, Exception)]
        if not tries:
            self._fail("The single AI could not answer", outcomes[0])
            return
        votes = [d.label for d, _ in tries]
        label = pick_verdict(votes)
        decision = next(d for d, _ in tries if d.label == label)
        calls = [c for _, cs in tries for c in cs]
        self._update(
            answers={"single": decision},
            answer_model=Counter(c.model for c in calls).most_common(1)[0][0] if calls else self.result.answer_model,
            single_votes=votes,
            costs={"single": _cost(calls, time.perf_counter() - start)},
            calls=calls,
        )

    def _judge_before_debate(self, council) -> tuple[Decision, LLMCall]:
        """The Judge's ruling on the opening statements alone: the council as it was before
        anyone challenged anyone, with the same evidence and computed facts it had then."""
        from ..agents.roles import Judge
        from ..agents.specs import COUNCIL_MEMBERS
        from ..config import CouncilConfig

        judge = Judge(self.llm, CouncilConfig().judge_effort, COUNCIL_MEMBERS)
        judge.node = "judge_before_debate"
        opening = [a for a in council.assessments if a.round == 0]
        later = {f for r in (council.numbers.rounds if council.numbers else []) if r.round > 0 for f in r.fact_ids}
        verdict, call = judge.rule(
            council.question,
            council.context,
            council.frame,
            [*council.evidence, *(f for f in council.facts if f.id not in later)],
            opening,
            [],
            [],
            council.research_note,
            [a for a in council.absences if a.step == "opening"],
        )
        return _decision(verdict, [c for a in opening for c in a.claims]), call

    def _write_checklist(self) -> None:
        try:
            reference, call = retry_when_busy(
                "The grading checklist", lambda: write_reference(self.grader, self.question, self.context), self.grader
            )
        except CouncilLLMError as e:
            self._fail("The grading checklist could not be written", e)
            return
        self._update(reference=reference, grader_model=getattr(self.grader, "model", "?"), calls=[call])

    def finish(self, council) -> LiveComparison:
        """Grade both answers. ``council`` is the finished ``CouncilResult``."""
        if self._thread is not None:
            self._thread.join()
        standing = [c for a in council.final_positions().values() for c in a.claims]
        self._update(
            answers={"council": _decision(council.verdict, standing)},
            costs={"council": _cost(council.calls, council.metrics.wall_time_s)},
            council_models=sorted({c.model for c in council.calls}),
            stage="answered",
        )
        result = self.result
        if result.error or result.reference is None or "single" not in result.answers:
            self._update(stage="failed")
            return self.result

        try:
            if any(a.round > 0 for a in council.assessments):  # there was a debate to judge without
                before, call = retry_when_busy("The Judge before the debate", lambda: self._judge_before_debate(council), self.llm)
                self._update(answers={"council_before": before}, calls=[call])
            arms = [arm for arm in ("single", "council", "council_before") if arm in result.answers]
            with ThreadPoolExecutor(max_workers=len(arms)) as pool:
                graded = {
                    arm: pool.submit(
                        retry_when_busy,
                        f"Grading the {arm} answer",
                        lambda arm=arm: grade(self.grader, result.reference, arm, 0, result.answers[arm]),
                        self.grader,
                    )
                    for arm in arms
                }
                grades = {arm: job.result() for arm, job in graded.items()}
            self._update(grades=grades, calls=[g.call for g in grades.values()], stage="graded")
            pair = retry_when_busy(
                "The head-to-head",
                lambda: compare(self.grader, result.reference, 0, "council", result.answers["council"], "single", result.answers["single"]),
                self.grader,
            )
            self._update(head_to_head=pair, calls=pair.calls, grader_model=getattr(self.grader, "model", "?"), stage="done")
        except CouncilLLMError as e:
            self._fail("Grading stopped", e)
            self._update(stage="failed")
        return self.result
