"""Graph-level behaviour of a council run, exercised through ``run_council`` with a scripted LLM."""

from __future__ import annotations

from dataclasses import replace

import pytest

from ai_council import CouncilConfig, CouncilLLMError, run_council
from ai_council.agents.specs import COUNCIL_MEMBERS, SKEPTIC
from conftest import ScriptedLLM, challenge, claim, concede_and_withdraw, rebut_everything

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
    assert "concedes: because" in judge.prompt
    # The scripted debate withdraws claim 1 of every member; claim 2 still stands.
    withdrawn_section = judge.prompt.split("<withdrawn_claims>", 1)[1].split("</withdrawn_claims>", 1)[0]
    for prefix in ("OPT", "SKE", "ECO", "CUS"):
        assert f"[{prefix}-1]" in withdrawn_section
        assert f"[{prefix}-2]" in judge.prompt.split("<final_positions>", 1)[1]
    assert "optimist: conditional (0.60) -> conditional (0.60)" in judge.prompt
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
