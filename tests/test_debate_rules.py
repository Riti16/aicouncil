"""Two rules that keep the council from being narrower than its members: a member gives way
only to a named error, and the Judge cannot drop a point that survived the debate."""

from __future__ import annotations

from ai_council import prompts, run_council
from ai_council.agents.roles import keep_standing_points
from ai_council.council import debate_stats
from ai_council.llm.base import inline_json_schema
from ai_council.llm.openrouter import strict_schema
from ai_council.schemas import (
    AgentAssessment,
    Challenge,
    ChallengeResponse,
    Claim,
    ClaimRuling,
    ResponseKind,
    RevisionOutput,
    RulingKind,
    Verdict,
)


def claim(cid: str) -> Claim:
    return Claim.model_construct(id=cid, statement=f"statement {cid}")


def position(agent: str, rnd: int, *ids: str) -> AgentAssessment:
    return AgentAssessment.model_construct(
        agent_id=agent, round=rnd, claims=[claim(i) for i in ids], withdrawn_claim_ids=[], stance="conditional", unexplained_shift=False
    )


def challenge(cid: str, target: str) -> Challenge:
    return Challenge(
        id=cid, target_claim_id=target, round=1, challenger="x", target_agent="y",
        kind="flawed_reasoning", severity="medium", argument="a", evidence_ids=[],
    )


def answer(cid: str, kind: ResponseKind, error: str = "") -> ChallengeResponse:
    return ChallengeResponse(challenge_id=cid, reasoning="r", response=kind, error_shown=error, responder="y", round=1)


# Four challenges: OPT-1 fully conceded, OPT-2 partly conceded, SKE-1 rebutted, ECO-1 unanswered;
# SKE-2 never challenged. In the final round SKE-3 replaced nothing and OPT-3 was only in round 0.
ASSESSMENTS = [position("optimist", 0, "OPT-1", "OPT-2", "OPT-3"), position("optimist", 1, "OPT-1", "OPT-2"),
               position("skeptic", 1, "SKE-1", "SKE-2"), position("economist", 1, "ECO-1")]
CHALLENGES = [challenge("CH1-SKE-1", "OPT-1"), challenge("CH1-ECO-1", "OPT-2"),
              challenge("CH1-OPT-1", "SKE-1"), challenge("CH1-CUS-1", "ECO-1")]
RESPONSES = [answer("CH1-SKE-1", ResponseKind.CONCEDE, "the price was monthly, not yearly"),
             answer("CH1-ECO-1", ResponseKind.PARTIALLY_CONCEDE),
             answer("CH1-OPT-1", ResponseKind.REBUT)]


def test_a_point_stands_unless_it_was_withdrawn_or_fully_conceded():
    standing = [c.id for _, c in prompts.standing_claims(ASSESSMENTS, CHALLENGES, RESPONSES)]
    assert standing == ["OPT-2", "SKE-1", "SKE-2", "ECO-1"]  # OPT-3 left the final position


def test_the_judge_sees_whether_a_concession_named_an_error():
    transcript = prompts.render_transcript(CHALLENGES, RESPONSES, {"y": "The Optimist"})
    assert "concedes (error shown: the price was monthly, not yearly): r" in transcript
    assert "partially_concedes (named no error): r" in transcript
    assert "rebuts: r" in transcript


def test_members_are_told_to_concede_only_to_a_named_error(llm):
    run_council("Should I launch?", llm=llm)
    revision = llm.by_node("respond_and_revise")[0]
    assert "Concede or partially concede only if you can fill error_shown" in revision.prompt
    schema = strict_schema(inline_json_schema(RevisionOutput))
    response = schema["properties"]["responses"]["items"]
    assert "error_shown" in response["required"]  # strict providers need every field required


def test_debate_stats_split_concessions_and_count_points_the_judge_skipped():
    verdict = Verdict.model_construct(claim_rulings=[ClaimRuling(claim_id="SKE-1", ruling=RulingKind.ACCEPTED, reason="ok")])
    stats = debate_stats(ASSESSMENTS, CHALLENGES, RESPONSES, [], verdict)
    assert (stats.full_concessions, stats.partial_concessions, stats.rebuttals) == (1, 1, 1)
    assert stats.concessions == 2 and stats.concessions_without_error == 1
    assert (stats.points_standing, stats.points_unruled) == (4, 3)


def test_a_surviving_point_the_judge_did_not_rule_on_is_kept_without_naming_its_author():
    verdict = Verdict.model_construct(
        claim_rulings=[ClaimRuling(claim_id="SKE-1", ruling=RulingKind.ACCEPTED, reason="ok")], uncertainties=["demand"]
    )
    kept = keep_standing_points(verdict, prompts.standing_claims(ASSESSMENTS, CHALLENGES, RESPONSES))
    assert kept.uncertainties == [
        "demand",
        "Not weighed in this verdict: statement OPT-2",
        "Not weighed in this verdict: statement SKE-2",
        "Not weighed in this verdict: statement ECO-1",
    ]
    all_ruled = verdict.model_copy(update={"claim_rulings": [
        ClaimRuling(claim_id=i, ruling=RulingKind.DISCOUNTED, reason="weak") for i in ("OPT-2", "SKE-1", "SKE-2", "ECO-1")
    ]})
    assert keep_standing_points(all_ruled, prompts.standing_claims(ASSESSMENTS, CHALLENGES, RESPONSES)) is all_ruled


def test_sessions_saved_before_the_rule_still_load():
    old = {"challenge_id": "CH1-SKE-1", "reasoning": "r", "response": "concede", "responder": "y", "round": 1}
    assert ChallengeResponse.model_validate(old).error_shown == ""
