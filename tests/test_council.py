"""Graph-level behaviour of a council run, exercised through ``run_council`` with a scripted LLM."""

from __future__ import annotations

from dataclasses import replace

import pytest

from ai_council import CouncilConfig, CouncilLLMError, run_council
from ai_council.agents.specs import COUNCIL_MEMBERS, SKEPTIC
from ai_council.schemas import ResponseKind, Stance
from conftest import ScriptedLLM, challenge, claim, concede_and_withdraw, rebut_everything, revision

REGULATOR = replace(SKEPTIC, id="regulator", name="The Regulator", title="Compliance Officer", claim_prefix="REG")


@pytest.mark.parametrize(
    "members",
    [COUNCIL_MEMBERS, COUNCIL_MEMBERS + (REGULATOR,)],
    ids=["default-roster", "extended-roster"],
)
def test_full_protocol_runs_for_every_member(members):
    llm = ScriptedLLM(roster=[m.id for m in members])
    config = CouncilConfig(framing_effort="low", research_effort="low", member_effort="medium", judge_effort="xhigh")

    result = run_council("Should I launch?", llm=llm, config=config, members=members)

    ids = {m.id for m in members}
    # Every member states an opening position and a round-1 position.
    assert {(a.agent_id, a.round) for a in result.assessments} == {(i, r) for i in ids for r in (0, 1)}
    # Every member cross-examined and (being challenged once each) responded.
    assert sorted(c.agent_id for c in llm.by_node("cross_examine")) == sorted(ids)
    assert sorted(c.agent_id for c in llm.by_node("respond_and_revise")) == sorted(ids)
    assert len(result.challenges) == len(members) and len(result.responses) == len(members)

    # Order of work.
    nodes = [c.node for c in llm.calls]
    assert nodes[:2] == ["frame_problem", "research"] and nodes[-1] == "judge"
    first = {n: nodes.index(n) for n in ("opening_statement", "cross_examine", "respond_and_revise")}
    last = {n: len(nodes) - 1 - nodes[::-1].index(n) for n in first}
    assert last["opening_statement"] < first["cross_examine"]
    assert last["cross_examine"] < first["respond_and_revise"]

    # Each step runs at its configured effort.
    assert {c.node: c.effort for c in llm.calls} == {
        "frame_problem": "low",
        "research": "low",
        "opening_statement": "medium",
        "cross_examine": "medium",
        "respond_and_revise": "medium",
        "judge": "xhigh",
    }
    assert result.metrics.llm_calls == 3 * len(members) + 3
    assert result.debate.challenges == len(members) and result.debate.concessions == len(members)


def test_members_see_only_what_each_step_allows(llm):
    run_council("Should I launch?", llm=llm)

    for call in llm.by_node("opening_statement"):
        others = [m.id for m in COUNCIL_MEMBERS if m.id != call.agent_id]
        assert not any(f"THESIS-OF-{o}" in call.prompt for o in others)
        assert "[E-1] Churn for AI apps is high." in call.prompt  # shared evidence ledger
    for call in llm.by_node("cross_examine"):
        others = [m.id for m in COUNCIL_MEMBERS if m.id != call.agent_id]
        assert all(f"THESIS-OF-{o}" in call.prompt for o in others)
        assert "basis:" in call.prompt and "Would change my mind:" in call.prompt  # what challengers aim at
        assert "Risks:" not in call.prompt and "Recommendation:" not in call.prompt  # trimmed to save tokens
    revision = llm.by_node("respond_and_revise")[0]
    assert "Risks:" in revision.prompt  # a member revising its own position still sees all of it
    skeptic_revision = next(c for c in llm.by_node("respond_and_revise") if c.agent_id == "skeptic")
    assert "[CH1-OPT-1]" in skeptic_revision.prompt  # the optimist's challenge to SKE-1
    assert "[CH1-SKE-1]" not in skeptic_revision.prompt  # its own challenge is addressed to someone else


def test_judge_sees_evidence_debate_and_what_was_withdrawn(llm):
    result = run_council("Should I launch?", llm=llm, context="Budget is $20k.")

    (judge,) = llm.by_node("judge")
    assert "Budget is $20k." in judge.prompt
    assert "[E-1] Churn for AI apps is high." in judge.prompt
    for c in result.challenges:
        assert f"[{c.id}]" in judge.prompt
    assert "concedes (error shown: the figure was wrong): because" in judge.prompt
    standing = judge.prompt.split("<points_still_standing>", 1)[1].split("</points_still_standing>", 1)[0]
    for prefix in ("OPT", "SKE", "ECO", "CUS"):
        assert f"[{prefix}-2]" in standing and f"[{prefix}-1]" not in standing  # withdrawn claims are out
    assert result.debate.points_standing == 4
    ruled = {r.claim_id for r in result.verdict.claim_rulings}
    unruled = [i for i in ("OPT-2", "SKE-2", "ECO-2", "CUS-2") if i not in ruled]
    assert result.debate.points_unruled == len(unruled)
    assert sum(u.startswith("Not weighed in this verdict:") for u in result.verdict.uncertainties) == len(unruled)
    # The scripted debate withdraws claim 1 of every member; claim 2 still stands.
    withdrawn_section = judge.prompt.split("<withdrawn_claims>", 1)[1].split("</withdrawn_claims>", 1)[0]
    for prefix in ("OPT", "SKE", "ECO", "CUS"):
        assert f"[{prefix}-1]" in withdrawn_section
        assert f"[{prefix}-2]" in judge.prompt.split("<final_positions>", 1)[1]
    assert "optimist: conditional (60%) -> conditional (60%)" in judge.prompt
    assert result.debate.claims_withdrawn == 4


def test_invalid_challenges_and_citations_are_dropped():
    def sloppy(agent_id, roster):
        own = f"{agent_id.upper()[:3]}-1"
        return [challenge("OPT-99"), challenge(own), challenge("SKE-2", evidence_ids=["E-1", "E-99"])]

    llm = ScriptedLLM(cross_examination=sloppy, claim_evidence=["E-1", "E-99"])
    result = run_council("Should I launch?", llm=llm)

    # Only the challenge to an existing claim of another member survives (the skeptic cannot target itself).
    assert {c.target_claim_id for c in result.challenges} == {"SKE-2"}
    assert {c.challenger for c in result.challenges} == {"optimist", "economist", "customer"}
    assert all(c.evidence_ids == ["E-1"] for c in result.challenges)
    assert all(cl.evidence_ids == ["E-1"] for a in result.assessments for cl in a.claims)



def test_one_challenger_aims_at_most_one_challenge_at_any_one_member():
    def pile_on(agent_id, roster):
        return [challenge("OPT-1"), challenge("OPT-2"), challenge("ECO-1"), challenge("CUS-1")] if agent_id == "skeptic" else []

    result = run_council("Should I launch?", llm=ScriptedLLM(claims_per_member=3, cross_examination=pile_on))

    # The second challenge at the Optimist is dropped, so nobody faces more than three.
    assert [(c.id, c.target_claim_id) for c in result.challenges] == [
        ("CH1-SKE-1", "OPT-1"), ("CH1-SKE-2", "ECO-1"), ("CH1-SKE-3", "CUS-1"),
    ]


def test_a_member_that_skips_challenges_is_asked_once_for_the_rest():
    def everyone_at_the_optimist(agent_id, roster):
        return [challenge("OPT-1")] if agent_id != "optimist" else []

    def answers_only_the_first(agent_id, challenge_ids, targets):
        return revision(responses=[(challenge_ids[0], ResponseKind.CONCEDE)], persuaded_by=challenge_ids[:1])

    llm = ScriptedLLM(cross_examination=everyone_at_the_optimist, revision=answers_only_the_first)
    result = run_council("Should I launch?", llm=llm)

    (follow_up,) = llm.by_node("follow_up")
    assert follow_up.agent_id == "optimist"
    assert "did not answer CH1-ECO-1, CH1-CUS-1" in follow_up.prompt and "CH1-SKE-1" not in follow_up.prompt.split("<follow_up>")[1]
    answers = {r.challenge_id: r.reasoning for r in result.responses}
    assert answers == {"CH1-SKE-1": "because", "CH1-ECO-1": "answered on follow-up", "CH1-CUS-1": "answered on follow-up"}
    assert [r.challenge_id for r in result.responses] == ["CH1-SKE-1", "CH1-ECO-1", "CH1-CUS-1"]
    assert result.debate.unanswered == 0
    # The first reply's position was complete, so it stands.
    assert result.final_positions()["optimist"].thesis == "revised thesis"


def test_a_blank_position_is_filled_in_by_the_follow_up():
    def dots(agent_id, challenge_ids, targets):
        return revision(responses=[(c, ResponseKind.REBUT) for c in challenge_ids]).model_copy(
            update={"thesis": "...", "recommendation": "…", "revision_note": "..."}
        )

    llm = ScriptedLLM(revision=dots)
    result = run_council("Should I launch?", llm=llm)

    assert len(llm.by_node("follow_up")) == len(llm.by_node("respond_and_revise"))
    final = result.final_positions()["optimist"]
    assert (final.thesis, final.recommendation, final.revision_note) == ("follow-up thesis", "follow-up recommendation", "follow-up note")
    assert final.stance == Stance.LEAN_OPPOSE


def test_a_complete_reply_needs_no_follow_up():
    llm = ScriptedLLM()
    run_council("Should I launch?", llm=llm)
    assert llm.by_node("respond_and_revise") and not llm.by_node("follow_up")

def test_unchallenged_members_keep_their_position_without_a_model_call():
    llm = ScriptedLLM(cross_examination=lambda agent_id, roster: [challenge("OPT-1")] if agent_id == "skeptic" else [])
    result = run_council("Should I launch?", llm=llm)

    assert [c.agent_id for c in llm.by_node("respond_and_revise")] == ["optimist"]
    carried = result.final_positions()["economist"]
    assert carried.round == 1 and carried.revision_note.startswith("No challenges")
    assert carried.claims == result.positions(0)["economist"].claims


@pytest.mark.parametrize(
    ("max_rounds", "revision", "expected_rounds"),
    [
        (0, concede_and_withdraw, 0),  # Phase 1 flow: no debate at all
        (3, rebut_everything, 1),  # nothing moved in round 1, so the debate stops
        (3, concede_and_withdraw, 2),  # round 1 moved; round 2's challenges target withdrawn claims and fizzle
    ],
    ids=["no-debate", "stalemate-stops", "stops-when-settled"],
)
def test_debate_continues_only_while_positions_move(max_rounds, revision, expected_rounds):
    llm = ScriptedLLM(revision=revision)
    result = run_council("Should I launch?", llm=llm, config=CouncilConfig(max_rounds=max_rounds))

    assert result.debate.rounds == expected_rounds
    assert {c.round for c in result.challenges} <= set(range(1, expected_rounds + 1))
    assert llm.calls[-1].node == "judge"


def test_failed_research_leaves_an_empty_ledger_and_the_council_carries_on():
    llm = ScriptedLLM(research_error=CouncilLLMError("search tool unavailable"))
    result = run_council("Should I launch?", llm=llm)

    assert result.evidence == [] and "search tool unavailable" in result.research_note
    (judge,) = llm.by_node("judge")
    assert "(no web findings: web research failed" in judge.prompt
    assert all(cl.evidence_ids == [] for a in result.assessments for cl in a.claims)  # E-1 no longer exists


def test_exhausted_quota_during_research_stops_the_run():
    llm = ScriptedLLM(research_error=CouncilLLMError("daily quota used up", quota_exhausted=True))
    with pytest.raises(CouncilLLMError, match="daily quota"):
        run_council("Should I launch?", llm=llm)
    assert [c.node for c in llm.calls] == ["frame_problem", "research"]


def test_colliding_claim_prefixes_are_rejected(llm):
    clash = replace(SKEPTIC, id="contrarian")  # same "SKE" prefix as the Skeptic
    with pytest.raises(ValueError, match="claim prefixes"):
        run_council("Should I launch?", llm=llm, members=COUNCIL_MEMBERS + (clash,))


def test_user_context_cannot_be_cited_when_none_was_given():
    def cited(statement):
        c = claim(statement)
        return c.model_copy(update={"source": "user context"})

    class CitesUserContext(ScriptedLLM):
        def generate(self, **kw):
            result = super().generate(**kw)
            if kw["schema"].__name__ == "AssessmentOutput":
                result.output.claims = [cited("from the user")]
            return result

    without = run_council("Should I launch?", llm=CitesUserContext(), config=CouncilConfig(max_rounds=0))
    with_context = run_council("Should I launch?", llm=CitesUserContext(), context="Budget $20k", config=CouncilConfig(max_rounds=0))

    assert all(c.source is None for a in without.assessments for c in a.claims)
    assert all(c.source == "user context" for a in with_context.assessments for c in a.claims)


# ---------------------------------------------------------------- failing models


class FailsFor(ScriptedLLM):
    """Scripted model whose requests fail for the given (member, step) pairs."""

    def __init__(self, *failing, quota=False, **kw):
        super().__init__(**kw)
        self.failing = set(failing)
        self.quota = quota

    def generate(self, **kw):
        if (kw.get("agent_id"), kw["node"]) in self.failing:
            raise CouncilLLMError("provider error", quota_exhausted=self.quota)
        return super().generate(**kw)


class Broken:
    """A member's own model that always fails."""

    model = "broken/model:free"

    def __init__(self):
        self.tries = 0

    def generate(self, **kw):
        self.tries += 1
        raise CouncilLLMError("upstream error")


def test_a_member_whose_own_model_fails_switches_to_the_main_model():
    broken = Broken()
    llm = ScriptedLLM()
    result = run_council("Should I launch?", llm=llm, member_llms={"customer": broken})

    assert broken.tries == 1  # it is not tried again for the rest of the session
    assert result.absences == []
    customer = [a for a in result.assessments if a.agent_id == "customer"]
    assert customer and all(a.model == "scripted" for a in customer)
    assert {c.agent_id for c in llm.by_node("opening_statement")} == {"optimist", "skeptic", "economist", "customer"}


def test_each_member_can_run_on_its_own_model():
    other = ScriptedLLM()
    other.model = "other/model:free"
    result = run_council("Should I launch?", llm=ScriptedLLM(), member_llms={"skeptic": other})

    models = {a.agent_id: a.model for a in result.positions(0).values()}
    assert models == {"optimist": "scripted", "skeptic": "other/model:free", "economist": "scripted", "customer": "scripted"}
    assert {c.agent_id for c in other.calls} == {"skeptic"}


def test_the_council_carries_on_without_a_member_whose_opening_fails():
    llm = FailsFor(("customer", "opening_statement"))
    result = run_council("Should I launch?", llm=llm)

    assert [(a.agent_id, a.round, a.step) for a in result.absences] == [("customer", 0, "opening")]
    assert "customer" not in {a.agent_id for a in result.assessments}
    assert "customer" not in {c.challenger for c in result.challenges} | {c.target_agent for c in result.challenges}
    assert result.verdict is not None
    (judge,) = llm.by_node("judge")
    assert "The Customer gave no opening statement: its AI model failed." in judge.prompt
    assert "for each council member who gave an opening statement" in judge.prompt


def test_a_member_whose_reply_fails_keeps_its_earlier_position():
    llm = FailsFor(("optimist", "respond_and_revise"))
    result = run_council("Should I launch?", llm=llm)

    kept = result.final_positions()["optimist"]
    assert kept.round == 1 and kept.claims == result.positions(0)["optimist"].claims
    assert kept.revision_note.startswith("Could not reply to its challenges")
    assert [(a.agent_id, a.step) for a in result.absences] == [("optimist", "reply")]
    assert "not because they were dodged" in llm.by_node("judge")[0].prompt


def test_a_member_whose_cross_examination_fails_raises_no_challenges():
    result = run_council("Should I launch?", llm=FailsFor(("skeptic", "cross_examine")))

    assert "skeptic" not in {c.challenger for c in result.challenges}
    assert [(a.agent_id, a.round, a.step) for a in result.absences] == [("skeptic", 1, "cross_examine")]


def test_the_run_stops_when_fewer_than_two_members_can_open():
    llm = FailsFor(*[(m, "opening_statement") for m in ("optimist", "skeptic", "economist")])
    with pytest.raises(CouncilLLMError, match="Only 1 of 4 members"):
        run_council("Should I launch?", llm=llm)
    assert not llm.by_node("judge")


def test_a_spent_daily_quota_still_stops_the_run():
    with pytest.raises(CouncilLLMError):
        run_council("Should I launch?", llm=FailsFor(("customer", "opening_statement"), quota=True))
