from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class CouncilConfig:
    """Run-time knobs that change behaviour without changing the graph's shape.

    Effort is set per role: framing is a light task, members argue at moderate depth,
    and the Judge, whose output is the product, gets the most reasoning.
    """

    framing_effort: str = "low"
    research_effort: str = "low"
    member_effort: str = "medium"
    judge_effort: str = "high"

    # Debate rounds after the opening statements. Each round is a cross-examination plus a
    # response-and-revision step (up to 2 calls per member). 0 reproduces the Phase 1 flow.
    # Rounds after the first run only while positions are still moving.
    max_rounds: int = 1

    # Gather web evidence before the opening statements (when the provider supports it).
    research: bool = True

    # Cap on simultaneous model calls (None = all members at once). Lower it on rate-limited keys.
    max_concurrency: Optional[int] = None
