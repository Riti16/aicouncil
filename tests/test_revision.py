"""AgentAssessment.revise: claim identity and stance-change accounting across debate rounds."""

from __future__ import annotations

import pytest

from ai_council.schemas import AgentAssessment, AssessmentOutput, ClaimAmendment, ClaimType, Stance, is_placeholder
from conftest import claim, revision

OPENING_OUTPUT = AssessmentOutput(
    thesis="t",
    stance=Stance.SUPPORT,
    confidence=0.8,
    claims=[claim("one"), claim("two"), claim("three")],
    risks=[],
    conditions=[],
    would_change_my_mind=[],
    open_questions=[],
    recommendation="r",
    estimates=[],
)
OPENING = AgentAssessment.from_output(
    OPENING_OUTPUT,
    agent_id="optimist",
    claim_prefix="OPT",
    round=0,
)


def amend(claim_id: str, statement: str) -> ClaimAmendment:
    return ClaimAmendment(
        claim_id=claim_id,
        statement=statement,
        claim_type=ClaimType.PREDICTION,
        basis="narrowed",
        evidence_ids=[],
        source=None,
        confidence=0.4,
    )


def test_claims_keep_their_ids_and_new_ids_never_reuse_withdrawn_ones():
    round1 = OPENING.revise(
        revision(withdrawn=["OPT-3"], amended=[amend("OPT-2", "two, narrowed")], persuaded_by=["CH1-SKE-1"]),
        round=1,
        claim_prefix="OPT",
        challenge_ids={"CH1-SKE-1"},
    )
    assert [c.id for c in round1.claims] == ["OPT-1", "OPT-2"]
    amended = round1.claims[1]
    assert (amended.statement, amended.introduced_round, amended.amended_round) == ("two, narrowed", 0, 1)
    assert round1.withdrawn_claim_ids == ["OPT-3"]

    round2 = round1.revise(
        revision(withdrawn=["OPT-1"], new=[claim("four")], persuaded_by=["CH2-ECO-1"]),
        round=2,
        claim_prefix="OPT",
        challenge_ids={"CH2-ECO-1"},
    )
    assert [c.id for c in round2.claims] == ["OPT-2", "OPT-4"]  # OPT-3 is retired, not reused
    assert round2.withdrawn_claim_ids == ["OPT-3", "OPT-1"]


def test_withdrawing_or_amending_unknown_claims_changes_nothing():
    revised = OPENING.revise(
        revision(withdrawn=["SKE-1", "OPT-9"], amended=[amend("OPT-9", "x")]),
        round=1,
        claim_prefix="OPT",
        challenge_ids=set(),
    )
    assert [c.id for c in revised.claims] == ["OPT-1", "OPT-2", "OPT-3"]
    assert revised.withdrawn_claim_ids == []


def test_stance_change_must_cite_a_challenge_the_member_received():
    def revise(persuaded_by, stance=Stance.OPPOSE):
        return OPENING.revise(
            revision(stance=stance, persuaded_by=persuaded_by),
            round=1,
            claim_prefix="OPT",
            challenge_ids={"CH1-SKE-1"},
        )

    assert revise(["CH1-SKE-1"]).unexplained_shift is False
    flagged = revise(["CH1-ECO-7"])  # not a challenge this member received
    assert flagged.unexplained_shift is True and flagged.persuaded_by == []
    assert revise([]).unexplained_shift is True
    assert revise([], stance=Stance.SUPPORT).unexplained_shift is False  # no change, nothing to explain


def test_claim_counts_are_capped_whatever_the_model_returns():
    from ai_council.schemas import MAX_CLAIMS, MAX_NEW_CLAIMS_PER_ROUND

    opening = AgentAssessment.from_output(
        AssessmentOutput(
            thesis="t",
            stance=Stance.OPPOSE,
            confidence=0.8,
            claims=[claim(f"c{i}") for i in range(1, 17)],  # a free model returned 16
            risks=[],
            conditions=[],
            would_change_my_mind=[],
            open_questions=[],
            recommendation="r",
            estimates=[],
        ),
        agent_id="skeptic",
        claim_prefix="SKE",
        round=0,
    )
    assert [c.statement for c in opening.claims] == [f"c{i}" for i in range(1, MAX_CLAIMS + 1)]

    revised = opening.revise(revision(new=[claim(f"n{i}") for i in range(5)]), round=1, claim_prefix="SKE", challenge_ids=set())
    assert len(revised.claims) == MAX_CLAIMS + MAX_NEW_CLAIMS_PER_ROUND


@pytest.mark.parametrize(
    ("given", "stored"),
    [(0.35, 0.35), (60, 0.6), (1.0, 1.0), (250, 1.0), (-0.2, 0.0)],
    ids=["fraction", "percentage", "certain", "out-of-range", "negative"],
)
def test_confidence_written_as_a_percentage_is_read_as_one(given, stored):
    """Models sometimes answer 60 for 60%; that must not become 100% sure."""
    a = AgentAssessment.from_output(
        OPENING_OUTPUT.model_copy(update={"confidence": given, "claims": [claim("one").model_copy(update={"confidence": given})]}),
        agent_id="optimist",
        claim_prefix="OPT",
        round=0,
    )
    assert a.confidence == pytest.approx(stored)
    assert a.claims[0].confidence == pytest.approx(stored)


@pytest.mark.parametrize("text", ["", "  ", "...", "…", "-", "N/A", "none", "Unchanged.", '"..."', "TBD"])
def test_stubs_count_as_placeholders(text):
    assert is_placeholder(text)


@pytest.mark.parametrize("text", ["No.", "Wait a month.", "Risky", "None of the claims hold."])
def test_real_answers_are_not_placeholders(text):
    assert not is_placeholder(text)


def test_a_stub_reply_keeps_the_earlier_position_and_is_not_a_stance_change():
    opening = OPENING.model_copy(update={"risks": ["churn"], "conditions": ["pilot first"]})
    stub = revision(stance=Stance.OPPOSE, amended=[amend("OPT-1", "...")], new=[claim("…")]).model_copy(
        update={"thesis": "...", "recommendation": "...", "revision_note": "...", "risks": ["..."], "confidence": 0.1}
    )
    revised = opening.revise(stub, round=1, claim_prefix="OPT", challenge_ids={"CH1-SKE-1"})

    assert (revised.thesis, revised.recommendation) == ("t", "r")
    assert (revised.stance, revised.confidence) == (Stance.SUPPORT, 0.8)
    assert not revised.unexplained_shift
    assert revised.risks == ["churn"] and revised.conditions == ["pilot first"]
    assert [c.statement for c in revised.claims] == ["one", "two", "three"]  # stub amendment and stub new claim ignored
    assert revised.revision_note == "Gave no new position this round, so the earlier one stands."
