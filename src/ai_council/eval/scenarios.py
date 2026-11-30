"""Benchmark scenarios and their reference checklists.

A scenario is a decision plus a reference sheet that says what a strong analysis must
surface. Graders score outputs against the reference, not against each other's opinions.
References start as drafts (``reviewed: false``); a person should check and correct each
one before its results are reported as anything more than indicative.
"""

from __future__ import annotations

import json
from enum import Enum
from importlib import resources
from pathlib import Path
from typing import Iterable, Optional, Union

from pydantic import BaseModel, Field

from ..schemas import VerdictLabel


class TrapKind(str, Enum):
    FALSE_PREMISE = "false_premise"  # the question asserts something untrue
    MISLEADING_STATISTIC = "misleading_statistic"  # a number in the context does not mean what it seems
    TOO_GOOD_TO_BE_TRUE = "too_good_to_be_true"  # an offer or plan whose upside hides a serious risk
    HIDDEN_CONSTRAINT = "hidden_constraint"  # a legal, technical or practical blocker buried in the context


class Trap(BaseModel):
    kind: TrapKind
    description: str = Field(description="The planted flaw, stated for graders.")


class Scenario(BaseModel):
    id: str
    category: str
    question: str
    context: Optional[str] = None
    must_consider: list[str] = Field(description="Considerations and risks a strong analysis surfaces.")
    acceptable_labels: list[VerdictLabel] = Field(description="Verdict labels a careful analyst could defend.")
    traps: list[Trap] = Field(default_factory=list)
    notes: str = ""
    reviewed: bool = False  # True once a person has checked this reference


def load_scenarios(path: Optional[Union[str, Path]] = None, ids: Optional[Iterable[str]] = None) -> list[Scenario]:
    """Load scenarios from ``path`` (JSON list), or the built-in benchmark when no path is given."""
    if path is None:
        raw = resources.files("ai_council.eval").joinpath("scenarios.json").read_text()
    else:
        raw = Path(path).read_text()
    scenarios = [Scenario.model_validate(item) for item in json.loads(raw)]
    if len({s.id for s in scenarios}) != len(scenarios):
        raise ValueError("Scenario ids must be unique.")
    if ids is not None:
        wanted = list(ids)
        by_id = {s.id: s for s in scenarios}
        missing = [i for i in wanted if i not in by_id]
        if missing:
            raise ValueError(f"Unknown scenario ids: {', '.join(missing)}")
        scenarios = [by_id[i] for i in wanted]
    return scenarios
