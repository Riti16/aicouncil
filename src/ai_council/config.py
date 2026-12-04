from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


# The app (web page and `ai-council ask`) allows at most one debate round: a session then
# costs at most 14 requests whatever happens. Library code can still pass a larger
# CouncilConfig.max_rounds; later rounds run only while positions are still moving.
MAX_DEBATE_ROUNDS = 1


def data_dir() -> Path:
    """Where sessions and evaluations are kept: $AI_COUNCIL_HOME, else ~/.ai-council."""
    return Path(os.environ.get("AI_COUNCIL_HOME") or Path.home() / ".ai-council")


@dataclass(frozen=True)
class CouncilConfig:
    """Run-time knobs that change behaviour without changing the graph's shape.

    Effort is set per role. Members reason at low effort because they make most of the
    calls, and lower effort cuts their hidden reasoning tokens. The Judge, whose output is
    the product, gets the most reasoning.
    """

    framing_effort: str = "low"
    research_effort: str = "low"
    member_effort: str = "low"
    judge_effort: str = "high"

    # Debate rounds after the opening statements. Each round is a cross-examination plus a
    # response-and-revision step (up to 2 calls per member). 0 reproduces the Phase 1 flow.
    # Rounds after the first run only while positions are still moving.
    max_rounds: int = 1

    # Gather web evidence before the opening statements (when the provider supports it).
    research: bool = True

    # Cap on simultaneous model calls (None = all members at once). Lower it on rate-limited keys.
    max_concurrency: Optional[int] = None
