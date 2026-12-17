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


# "Mix AI models": each member runs on a different free model, and none on the main model (the
# Judge's), so the members do not all share one model's blind spots. The Economist gets a large
# reasoning model, because it works through costs and numbers.
# Each list is in order of preference. The first model on OpenRouter today that is up and that no
# other member has taken is the member's own. Free models are often rate-limited by their
# provider, so if it fails, the member tries the rest of its list, then the main model and its
# backups (MAIN_BACKUP_MODELS). Slow models (several minutes a reply) are left out: a request is
# given up after REQUEST_DEADLINE_S.
MIXED_MEMBER_MODELS: dict[str, tuple[str, ...]] = {
    "optimist": ("google/gemma-4-31b-it:free", "google/gemma-4-26b-a4b-it:free", "nvidia/nemotron-3.5-lightning:free"),
    "skeptic": ("z-ai/glm-5.3:free", "nvidia/nemotron-3.5-lightning:free", "google/gemma-4-26b-a4b-it:free"),
    "economist": ("nvidia/nemotron-3-ultra-550b-a55b:free", "nvidia/nemotron-3.5-lightning:free", "google/gemma-4-26b-a4b-it:free"),
    "customer": ("meta/muse-ember-1.1:free", "nvidia/nemotron-3.5-lightning:free", "google/gemma-4-26b-a4b-it:free"),
}

# If the main model fails (it frames the question, rules as the Judge and is the single AI),
# these take over, in order, for the rest of the session.
MAIN_BACKUP_MODELS: tuple[str, ...] = ("nvidia/nemotron-3.5-lightning:free", "meta/muse-ember-1.1:free")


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
