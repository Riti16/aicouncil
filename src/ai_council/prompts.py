"""Prompt templates and renderers.

Renderers turn structured state into prompt text. Keeping them here, separate from the
agents, makes it easy to test exactly what each agent is shown.
"""

from __future__ import annotations

from typing import Iterable, Optional

from .agents.specs import AgentSpec
from .schemas import (
    Absence,
    AgentAssessment,
    Challenge,
    ChallengeResponse,
    Claim,
    Evidence,
    ProblemFrame,
    ResponseKind,
)

# Every agent writes for a general audience: the output is read live, often on a big screen.
PLAIN_ENGLISH = """

How to write: plain, simple English that anyone can follow at a glance.
- Short sentences and everyday words. Put the point first and stop once it is made.
- No jargon, buzzwords or unexplained abbreviations: say "customers who leave", not "churn \
exposure"; "a small test", not "a bounded hybrid pilot".
- Keep each text field to one or two sentences unless the field asks for more.
- Write chances and confidence as percentages in text: "35%", not "0.35".
- Ids such as E-3, SKE-2 or CH1-ECO-1 go in brackets after the words they support. Never let an \
id stand in for words: say what the claim or challenge was."""

# --------------------------------------------------------------------------- #
# Framer
# --------------------------------------------------------------------------- #

FRAMER_SYSTEM = """\
You are the clerk of the AI Council. Before the council's specialists argue about a decision, \
you frame it neutrally so that they all argue about the same thing.

Restate the decision precisely, lay out the real options (including doing nothing and credible \
alternatives), and surface the assumptions embedded in how the question was asked: for example, \
"should I launch X" presumes X is the right thing to launch. List the information a careful \
decision-maker would want but was not given.

Do not take a position on what to decide. Keep each list short and high-signal: three to six \
items that would actually change the analysis.

Two inputs for the council's statistical tools, which are code, not opinion:
- decision_model: if the decision turns on quantities (money, users, time, error rates), write a \
small formula for the one outcome that matters, over two to six named inputs, each with a neutral \
low / likely / high range. Use fractions for rates (4% is 0.04) and keep units consistent (e.g. all \
per year). The outcome must be one where more is better for the decision-maker: profit, savings, net \
gain. Never a cost: to compare costs, make the outcome the saving (today's cost minus the new cost). The \
option pays off when the outcome reaches the threshold, usually 0. The members will give their own \
ranges and code will simulate the outcome. For matters of taste, values or ethics, set applicable to \
false and leave the rest empty.
- data_points: copy any sample-based numbers the user gave (survey results, conversion rates, A/B \
test results) with their sample sizes, so code can check how far they can be trusted. Never invent \
data; leave it empty if the user gave none.""" + PLAIN_ENGLISH


def framer_prompt(question: str, context: Optional[str]) -> str:
    return f"{_question_block(question, context)}\n\nFrame this decision for the council."


# --------------------------------------------------------------------------- #
# Researcher
# --------------------------------------------------------------------------- #

RESEARCH_SYSTEM = """\
You are the AI Council's researcher. Search the web for evidence that bears on the decision's \
key questions, so the council argues from facts rather than memory.

Report what you find as short, specific factual statements: figures, dates, prices, rates, named \
studies or companies. Cover evidence that cuts against acting as well as evidence for it. Do not \
give opinions or recommendations. Where the searches turn up nothing reliable on a question, say \
so in one sentence rather than filling the gap from memory.""" + PLAIN_ENGLISH


def research_prompt(question: str, context: Optional[str], frame: ProblemFrame) -> str:
    return (
        f"{_question_block(question, context)}\n\n"
        f"Key questions:\n{_bullets(frame.key_questions)}\n\n"
        f"Information gaps:\n{_bullets(frame.information_gaps)}\n\n"
        "Research these and report the most decision-relevant findings."
    )


# --------------------------------------------------------------------------- #
# Council members
# --------------------------------------------------------------------------- #

MEMBER_SYSTEM_TEMPLATE = """\
You are {name}, the {title} on the AI Council: a panel of specialists who examine a decision \
from deliberately different angles before an independent Judge rules on it.

Your role: {objective}

What you look for:
{lens}

Your discipline: {discipline}
{non_commercial_hint}

How the council works: each member gives an opening statement independently, then the members \
cross-examine each other's claims and revise their positions. The Judge weighs the quality of \
reasoning and evidence, not how many members are on each side, so a well-supported minority view \
can carry the decision and an unsupported one adds nothing. Your value lies in what the others \
are likely to miss from your angle, not in producing a balanced view yourself. Advocacy is not \
dishonesty, though: if the honest answer from your perspective cuts against your usual leaning, \
say so.

Epistemic standards, which the Judge relies on:
- Label every claim as fact (verifiable), assumption, prediction or opinion. Presenting a guess \
as a fact is the most damaging mistake you can make here.
- When an item in the evidence ledger supports a claim, cite its id in evidence_ids. Facts backed \
by the ledger carry the most weight; facts from memory carry little and may be wrong, so set your \
confidence to match. Never invent statistics, studies or URLs.
- Use the source "user context" only for information the user actually supplied.
- The problem frame already lists what information is missing. Do not spend claims restating that \
something is unknown, describing the evidence ledger, or repeating the frame's assumptions; reason \
about what is likely true and put the dependency in your conditions.
- If the frame includes a decision model, give your own low / likely / high for the variables where \
your perspective gives you a view, and explain the numbers in basis. They are assumptions: code \
simulates the outcome from everyone's numbers, and the others can challenge them. Computed items in \
the ledger (N-n) are exact arithmetic on stated numbers: they show what the numbers imply, not that \
the numbers are right.
- Claims are for substantive points about the decision. Concessions, conditions and what would \
change your mind have their own fields; do not put them in claims.
- Prefer specific, checkable claims over generic ones, and say what would change your mind."""


def member_system_prompt(spec: AgentSpec) -> str:
    return MEMBER_SYSTEM_TEMPLATE.format(
        name=spec.name,
        title=spec.title,
        objective=spec.objective,
        lens="\n".join(f"- {item}" for item in spec.lens),
        discipline=spec.discipline,
        non_commercial_hint=spec.non_commercial_hint,
    ) + PLAIN_ENGLISH


def opening_statement_prompt(
    question: str, context: Optional[str], frame: ProblemFrame, evidence: list[Evidence]
) -> str:
    return (
        f"{_question_block(question, context)}\n\n"
        f"{render_frame(frame)}\n\n"
        f"{render_evidence(evidence)}\n\n"
        "This is your opening statement. Make three to six claims, strongest first; only the first six "
        "are kept. You are working independently and have not seen the other "
        "members' views. Give your assessment of the decision from your perspective."
        f"{_estimates_instruction(frame)}"
    )


def cross_examination_prompt(
    question: str,
    context: Optional[str],
    frame: ProblemFrame,
    evidence: list[Evidence],
    own: AgentAssessment,
    others: list[AgentAssessment],
    duty: str,
    names: dict[str, str],
) -> str:
    positions = "\n\n".join(render_for_challenge(a, names.get(a.agent_id)) for a in others)
    return (
        f"{_question_block(question, context)}\n\n"
        f"{render_frame(frame)}\n\n"
        f"{render_evidence(evidence)}\n\n"
        f"<your_position>\n{render_for_challenge(own, names.get(own.agent_id))}\n</your_position>\n\n"
        f"<other_members>\n{positions}\n</other_members>\n\n"
        f"Cross-examination, round {own.round + 1}. Your duty this round: {duty}\n\n"
        "Issue one to three challenges, each aimed at one specific claim id belonging to another member. "
        "Choose challenges that would change the decision if the member cannot answer them. Engage with "
        "what the member actually claimed rather than restating your own case, and do not challenge "
        "claims you agree with just to fill a quota. Use the evidence ledger where it bears on a claim.\n\n"
        "Spread your challenges: aim at most one at any one member; only the first is kept. The "
        "others will already go after the members they disagree with, so the claims of members who "
        "lean your way are the ones most likely to go untested: if a member shares your stance or leans "
        "the same way, challenge their weakest claim."
        + (
            " If a member's estimate looks wrong, challenge the claim that depends on it and use the computed "
            "facts (N-n), which show which inputs move the outcome most."
            if frame.decision_model.applicable
            else ""
        )
    )


def revision_prompt(
    question: str,
    context: Optional[str],
    frame: ProblemFrame,
    evidence: list[Evidence],
    own: AgentAssessment,
    challenges: list[Challenge],
    names: dict[str, str],
) -> str:
    received = "\n".join(render_challenge(c, names) for c in challenges)
    return (
        f"{_question_block(question, context)}\n\n"
        f"{render_frame(frame)}\n\n"
        f"{render_evidence(evidence)}\n\n"
        f"<your_position>\n{render_assessment(own, names.get(own.agent_id))}\n</your_position>\n\n"
        f"<challenges_to_you>\n{received}\n</challenges_to_you>\n\n"
        f"Round {own.round + 1}: other members have challenged your claims. A challenge is not right just "
        "because someone made it. Before answering each one, test it: are its facts right according to the "
        "user's context and the evidence ledger, does it attack what you actually claimed, and would it "
        "change the decision if it were true?\n"
        "- Rebut when it fails any of those tests, and say exactly where it goes wrong.\n"
        "- Partially concede when it proves part of your claim wrong: say which part you give up and which part "
        "still stands.\n"
        "- Concede only when it proves a real error in your facts or reasoning.\n"
        "Concede or partially concede only if you can fill error_shown with the specific fact, number or step the "
        "challenge proves wrong. A challenge that only raises another consideration, asks for more data or says "
        "your claim is incomplete has proved nothing wrong: rebut it, and if the consideration matters, take it "
        "into your conditions.\n"
        "Stay in your role. Others disagreeing with you is not a reason to move; move only as far as the "
        "errors a challenge actually proves. The Judge discounts a member who holds a claim it can no "
        "longer defend, and equally one who gives way to challenges that do not hold up.\n\n"
        "Then restate your position. Withdraw claims you no longer stand behind, amend claims that should "
        "be narrower or relabelled (keep their ids), and add new claims only if the debate surfaced "
        "something important. Write your recommendation first, then choose the stance that says the same "
        "thing: if you now advise acting only once something changes, that is conditional; if you advise "
        "against acting as proposed, it is lean_oppose or oppose. If your stance or claims changed because "
        "of a challenge, list its id in persuaded_by."
        + (
            " If the debate showed one of your estimates is off, give the corrected range in "
            "revised_estimates; code will rerun the simulation."
            if frame.decision_model.applicable
            else ""
        )
    )


def follow_up_prompt(
    question: str,
    context: Optional[str],
    frame: ProblemFrame,
    evidence: list[Evidence],
    own: AgentAssessment,
    challenges: list[Challenge],
    unanswered: list[Challenge],
    position_missing: bool,
    names: dict[str, str],
) -> str:
    """Ask a member for what its revision left out: answers to skipped challenges, or its position."""
    gaps = []
    if unanswered:
        gaps.append("did not answer " + ", ".join(c.id for c in unanswered))
    if position_missing:
        gaps.append("left your thesis and recommendation blank")
    return (
        revision_prompt(question, context, frame, evidence, own, challenges, names)
        + "\n\n<follow_up>\n"
        f"Your reply to these challenges was incomplete: you {' and '.join(gaps)}. Reply again with "
        + ("a response to each of " + ", ".join(c.id for c in unanswered) + " (test it as above), and " if unanswered else "")
        + "your position after this round: thesis, recommendation, stance, confidence and revision note. "
        "Write every field out in full sentences; never answer with \"...\" or leave a field empty.\n"
        "</follow_up>"
    )


# --------------------------------------------------------------------------- #
# Judge
# --------------------------------------------------------------------------- #

JUDGE_SYSTEM = """\
You are the Judge of the AI Council. Specialists have argued a decision from deliberately \
different perspectives: {roster}. Each is an advocate with a built-in lean, so their stances \
are not independent votes. Several members agreeing is not evidence on its own, and a lone \
member with the best-supported case should prevail.

Decide on the merits:
- Weigh each claim by its support. Evidence-ledger items (E-n) come from live web search; a claim \
that cites them is strong only if the evidence actually says what the claim says, so check. A \
fact with no ledger support comes from a model's memory and may be wrong. An assumption is weaker \
than a sourced fact, and a prediction is worth only as much as the mechanism behind it. Discount \
claims whose label overstates their certainty.
- Use the debate. Withdrawn claims are out of the case. A claim that survived a serious challenge \
with a good answer is stronger for it; one whose challenge was dodged or went unanswered is \
weaker. When a member changed position, decide whether the challenge they cite warranted it or \
whether they gave way to a weak argument. A position marked "changed stance without citing a \
challenge" moved for no stated reason.
- Where the arguments still collide, resolve the point on evidence. Where the evidence cannot \
settle it, record it as unresolved rather than splitting the difference.
- Computed facts (N-n) come from the council's statistical tools: exact arithmetic on the numbers \
the members and the user stated. Use them to see what those numbers imply, how much a sample can \
be trusted, and which input moves the outcome most; but they are only as good as their inputs, so \
judge the estimates behind them. A large disagreement on the biggest driver is often the real crux, \
and measuring it is often the best next step.
- Look for what the whole council missed.
- Cite claim ids (for example SKE-2), challenge ids (CH1-ECO-1) and evidence ids (E-3).
- Make the verdict useful to the person deciding: specific conditions, the main risks with \
mitigations, and the cheapest next steps that would reduce the biggest uncertainties. A clear \
conditional verdict is more useful than "it depends".
- Calibrate your confidence. If the decision hinges on facts nobody has verified, say so; \
insufficient_information is a legitimate verdict.
- Write plain_summary for the person deciding, who may not read anything else: two or three \
short sentences in everyday words, with no ids."""


def judge_system_prompt(members: Iterable[AgentSpec]) -> str:
    roster = ", ".join(f"{m.name} ({m.title.lower()})" for m in members)
    return JUDGE_SYSTEM.format(roster=roster) + PLAIN_ENGLISH


def judge_prompt(
    question: str,
    context: Optional[str],
    frame: ProblemFrame,
    evidence: list[Evidence],
    assessments: list[AgentAssessment],
    challenges: list[Challenge],
    responses: list[ChallengeResponse],
    members: Iterable[AgentSpec],
    research_note: Optional[str] = None,
    absences: Iterable[Absence] = (),
) -> str:
    members = tuple(members)
    names = {m.id: m.name for m in members}
    absences = tuple(absences)
    order = {m.id: i for i, m in enumerate(members)}
    latest = _latest_positions(assessments, order)

    sections = [_question_block(question, context), render_frame(frame), render_evidence(evidence, research_note)]
    final = "\n\n".join(render_assessment(a, names.get(a.agent_id)) for a in latest)
    sections.append(f"<final_positions>\n{final}\n</final_positions>")

    withdrawn = _withdrawn_claims(assessments, latest)
    if withdrawn:
        sections.append(
            "<withdrawn_claims>\n"
            + "\n".join(f"[{c.id}] {c.statement}" for c in withdrawn)
            + "\n</withdrawn_claims>"
        )
    if challenges:
        sections.append(f"<debate_transcript>\n{render_transcript(challenges, responses, names)}\n</debate_transcript>")
    if any(a.round > 0 for a in assessments):
        sections.append(f"<position_history>\n{render_position_history(assessments, order)}\n</position_history>")
    if absences:
        sections.append(f"<not_heard>\n{render_absences(absences, names)}\n</not_heard>")
    standing = standing_claims(assessments, challenges, responses)
    if standing:
        sections.append(
            "<points_still_standing>\n"
            + "\n".join(f"[{c.id}] {names.get(agent, agent)}: {c.statement}" for agent, c in standing)
            + "\n</points_still_standing>\n"
            "These points survived the debate. Give each one a claim ruling. Carry every point you accept into "
            "the decision itself, as a key risk, trade-off, uncertainty, condition (verdict_would_change_if) or "
            "next step, so the person deciding sees it; the final answer must not be narrower than the council. "
            "Reject or discount a point only with a reason. Never drop one silently."
        )
    sections.append(
        "Rule on the decision. Include one argument evaluation for each council member"
        + (" who gave an opening statement." if any(a.step == "opening" for a in absences) else ".")
    )
    return "\n\n".join(sections)


def render_absences(absences: Iterable[Absence], names: dict[str, str]) -> str:
    """Steps members missed because their AI model failed: a technical fault, not a choice."""
    lines = []
    for a in absences:
        who = names.get(a.agent_id, a.agent_id)
        if a.step == "opening":
            lines.append(f"- {who} gave no opening statement: its AI model failed. Count this as no view, neither for nor against.")
        elif a.step == "cross_examine":
            lines.append(f"- {who} raised no challenges in round {a.round}: its AI model failed.")
        else:
            lines.append(
                f"- {who} could not reply to its challenges in round {a.round}: its AI model failed. Those challenges "
                "went unanswered for that reason, not because they were dodged; weigh them on their merits."
            )
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Renderers
# --------------------------------------------------------------------------- #


def render_frame(frame: ProblemFrame) -> str:
    sections = [
        ("Decision", [frame.decision_statement]),
        ("Options", frame.options),
        ("Key questions", frame.key_questions),
        ("Stakeholders", frame.stakeholders),
        ("Assumptions embedded in the question", frame.embedded_assumptions),
        ("Information gaps", frame.information_gaps),
        ("Success criteria", frame.success_criteria),
    ]
    body = "\n".join(f"{title}:\n{_bullets(items)}" for title, items in sections)
    return f"<problem_frame>\n{body}\n</problem_frame>{render_decision_model(frame)}"


def render_decision_model(frame: ProblemFrame) -> str:
    m = frame.decision_model
    if not m.applicable or not m.variables:
        return ""
    rows = "\n".join(
        f"- {v.name} ({v.unit}): {v.description}. Neutral range {_num(v.low)} / {_num(v.likely)} / {_num(v.high)}"
        for v in m.variables
    )
    return (
        f"\n\n<decision_model>\nOutcome: {m.outcome} ({m.unit}) = {m.formula}\n"
        f"The option pays off when the outcome is at least {_num(m.threshold)}.\n"
        f"Variables (low / likely / high):\n{rows}\n</decision_model>"
    )


def render_estimates(a: AgentAssessment) -> str:
    if not a.estimates:
        return ""
    lines = "\n".join(
        f"  - {e.variable}: {_num(e.low)} / {_num(e.likely)} / {_num(e.high)} (basis: {e.basis})" for e in a.estimates
    )
    return f"Estimates (low / likely / high):\n{lines}\n"


def render_evidence(evidence: list[Evidence], note: Optional[str] = None) -> str:
    lines = []
    if not any(not e.computed for e in evidence):
        reason = note or "No web research was run for this decision."
        lines.append(f"(no web findings: {reason})")
    for e in evidence:
        if e.computed:
            lines.append(f"[{e.id}] (computed by code) {e.statement}")
        else:
            lines.append(f"[{e.id}] {e.statement}\n      sources: " + "; ".join(s.title for s in e.sources))
    return "<evidence_ledger>\n" + "\n".join(lines) + "\n</evidence_ledger>"


def render_claim(c: Claim) -> str:
    tags = [c.claim_type.value, f"{_pct(c.confidence)} sure"]
    if c.amended_round is not None:
        tags.append(f"amended in round {c.amended_round}")
    cites = ", ".join(c.evidence_ids) if c.evidence_ids else "none"
    return (
        f"  [{c.id}] ({'; '.join(tags)}) {c.statement}\n"
        f"      basis: {c.basis}\n"
        f"      evidence: {cites}; other source: {c.source or 'none'}"
    )


def render_assessment(a: AgentAssessment, name: Optional[str] = None) -> str:
    claims = "\n".join(render_claim(c) for c in a.claims) or "  (none standing)"
    extra = ""
    if a.revision_note:
        extra += f"Revision note: {a.revision_note}\n"
    if a.withdrawn_claim_ids:
        extra += f"Withdrawn claims: {', '.join(a.withdrawn_claim_ids)}\n"
    if a.unexplained_shift:
        extra += "Flag: changed stance without citing a challenge.\n"
    return (
        f'<member id="{a.agent_id}" name="{name or a.agent_id}" round="{a.round}">\n'
        f"Thesis: {a.thesis}\n"
        f"Stance: {a.stance.value} ({_pct(a.confidence)} sure)\n"
        f"Claims:\n{claims}\n"
        f"{render_estimates(a)}"
        f"Risks:\n{_bullets(a.risks)}\n"
        f"Conditions for the recommendation to hold:\n{_bullets(a.conditions)}\n"
        f"Would change my mind:\n{_bullets(a.would_change_my_mind)}\n"
        f"Open questions:\n{_bullets(a.open_questions)}\n"
        f"Recommendation: {a.recommendation}\n"
        f"{extra}"
        f"</member>"
    )


def render_for_challenge(a: AgentAssessment, name: Optional[str] = None) -> str:
    """What a cross-examiner needs to pick targets: the thesis, every claim with its basis,
    and what would change the member's mind. Risks, conditions, open questions and the
    recommendation are left out of this, the most repeated prompt (about a fifth smaller
    on the recorded sample session)."""
    claims = "\n".join(render_claim(c) for c in a.claims) or "  (none standing)"
    return (
        f'<member id="{a.agent_id}" name="{name or a.agent_id}" round="{a.round}">\n'
        f"Thesis: {a.thesis}\n"
        f"Stance: {a.stance.value} ({_pct(a.confidence)} sure)\n"
        f"Claims:\n{claims}\n"
        f"{render_estimates(a)}"
        f"Would change my mind:\n{_bullets(a.would_change_my_mind)}\n"
        f"</member>"
    )


def render_challenge(c: Challenge, names: dict[str, str]) -> str:
    cites = f" (evidence: {', '.join(c.evidence_ids)})" if c.evidence_ids else ""
    return (
        f"[{c.id}] {names.get(c.challenger, c.challenger)} challenges {c.target_claim_id} "
        f"({c.kind.value}, severity {c.severity.value}): {c.argument}{cites}"
    )


def render_transcript(
    challenges: list[Challenge], responses: list[ChallengeResponse], names: dict[str, str]
) -> str:
    by_challenge = {r.challenge_id: r for r in responses}
    lines = []
    for round_no in sorted({c.round for c in challenges}):
        lines.append(f"Round {round_no}:")
        for c in sorted((c for c in challenges if c.round == round_no), key=lambda c: c.id):
            lines.append(render_challenge(c, names))
            r = by_challenge.get(c.id)
            if r is None:
                lines.append("    -> no response")
            else:
                shown = ""
                if r.response != ResponseKind.REBUT:
                    shown = f" (error shown: {r.error_shown.strip()})" if r.error_shown.strip() else " (named no error)"
                lines.append(f"    -> {names.get(r.responder, r.responder)} {r.response.value}s{shown}: {r.reasoning}")
    return "\n".join(lines)


def standing_claims(
    assessments: list[AgentAssessment], challenges: list[Challenge], responses: list[ChallengeResponse]
) -> list[tuple[str, Claim]]:
    """(member id, claim) for every claim that survived the debate: still in its member's final
    position and not fully conceded. Rebutted, partly conceded and unchallenged claims stand."""
    by_challenge = {r.challenge_id: r for r in responses}
    conceded = {
        c.target_claim_id
        for c in challenges
        if c.id in by_challenge and by_challenge[c.id].response == ResponseKind.CONCEDE
    }
    latest: dict[str, AgentAssessment] = {}
    for a in assessments:
        if a.agent_id not in latest or a.round > latest[a.agent_id].round:
            latest[a.agent_id] = a
    return [(a.agent_id, c) for a in latest.values() for c in a.claims if c.id not in conceded]


def render_position_history(assessments: list[AgentAssessment], order: dict[str, int]) -> str:
    history: dict[str, list[AgentAssessment]] = {}
    for a in sorted(assessments, key=lambda a: a.round):
        history.setdefault(a.agent_id, []).append(a)
    lines = []
    for agent_id in sorted(history, key=lambda i: order.get(i, len(order))):
        steps = " -> ".join(f"{a.stance.value} ({_pct(a.confidence)})" for a in history[agent_id])
        lines.append(f"{agent_id}: {steps}")
    return "\n".join(lines)


def _latest_positions(assessments: list[AgentAssessment], order: dict[str, int]) -> list[AgentAssessment]:
    latest: dict[str, AgentAssessment] = {}
    for a in assessments:
        if a.agent_id not in latest or a.round > latest[a.agent_id].round:
            latest[a.agent_id] = a
    return sorted(latest.values(), key=lambda a: order.get(a.agent_id, len(order)))


def _withdrawn_claims(assessments: list[AgentAssessment], latest: list[AgentAssessment]) -> list[Claim]:
    withdrawn_ids = {cid for a in latest for cid in a.withdrawn_claim_ids}
    found: dict[str, Claim] = {}
    for a in sorted(assessments, key=lambda a: a.round):
        for c in a.claims:
            if c.id in withdrawn_ids:
                found[c.id] = c
    return list(found.values())


def _estimates_instruction(frame: ProblemFrame) -> str:
    if frame.decision_model.applicable:
        return (
            " Also give your own low / likely / high estimates for the decision-model variables you have a "
            "view on; the rest keep their neutral ranges."
        )
    return " There is no decision model for this question, so leave estimates empty."


def _pct(x: float) -> str:
    return f"{round(x * 100)}%"


def _num(x: float) -> str:
    return f"{x:,.6g}" if abs(x) >= 1000 else f"{x:.6g}"


def _question_block(question: str, context: Optional[str]) -> str:
    block = f"<decision_question>\n{question.strip()}\n</decision_question>"
    if context and context.strip():
        block += f"\n\n<user_context>\n{context.strip()}\n</user_context>"
    return block


def _bullets(items: Iterable[str]) -> str:
    items = [i for i in items if i]
    return "\n".join(f"- {i}" for i in items) if items else "- (none)"
