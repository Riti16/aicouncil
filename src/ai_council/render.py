"""Plain-text (Markdown) rendering of a council run."""

from __future__ import annotations

from .agents.specs import COUNCIL_MEMBERS, AgentSpec
from .council import CouncilResult
from .schemas import AgentAssessment, Challenge, Claim


def member_name(agent_id: str, members: tuple[AgentSpec, ...] = COUNCIL_MEMBERS) -> str:
    return next((m.name for m in members if m.id == agent_id), agent_id)


def _stance(a: AgentAssessment) -> str:
    return f"{a.stance.value.replace('_', ' ')} ({a.confidence:.2f})"


def render_position_line(a: AgentAssessment) -> str:
    return f"{member_name(a.agent_id)}: {_stance(a)}"


def render_challenge_line(c: Challenge) -> str:
    return (
        f"{member_name(c.challenger)} → {c.target_claim_id} "
        f"[{c.kind.value.replace('_', ' ')}, {c.severity.value}]: {c.argument}"
    )


def _claim_line(c: Claim) -> str:
    cites = []
    if c.evidence_ids:
        cites.append(", ".join(c.evidence_ids))
    if c.source:
        cites.append(c.source)
    cite = f" — {'; '.join(cites)}" if cites else ""
    amended = " *(amended)*" if c.amended_round else ""
    return f"- `{c.id}` *{c.claim_type.value}*, {c.confidence:.2f}: {c.statement}{cite}{amended}"


def render_report(result: CouncilResult) -> str:
    v = result.verdict
    out: list[str] = []
    out.append(f"# AI Council\n\n**Question:** {result.question}\n")
    out.append(f"**Decision as framed:** {result.frame.decision_statement}\n")

    out.append("## Evidence\n")
    if result.evidence:
        for e in result.evidence:
            links = ", ".join(f"[{s.title}]({s.url})" for s in e.sources)
            out.append(f"- `{e.id}` {e.statement} ({links})")
    else:
        out.append(f"_No evidence ledger: {result.research_note or 'research not run'}._")

    out.append("\n## Opening positions\n")
    for a in result.positions(0).values():
        out.append(f"### {member_name(a.agent_id)} — {_stance(a)}\n")
        out.append(f"{a.thesis}\n")
        out.extend(_claim_line(c) for c in a.claims)
        out.append(f"\n**Recommends:** {a.recommendation}\n")

    if result.challenges:
        out.append("## Debate\n")
        answers = {r.challenge_id: r for r in result.responses}
        for round_no in sorted({c.round for c in result.challenges}):
            out.append(f"### Round {round_no}\n")
            for c in (c for c in result.challenges if c.round == round_no):
                out.append(f"- `{c.id}` {render_challenge_line(c)}")
                r = answers.get(c.id)
                verdict = f"**{r.response.value.replace('_', ' ')}** — {r.reasoning}" if r else "_no response_"
                out.append(f"  - {member_name(c.target_agent)}: {verdict}")
            out.append("")

        out.append("### Where the members ended up\n")
        opening = result.positions(0)
        for agent_id, a in result.final_positions().items():
            start = opening.get(agent_id)
            moved = f"{_stance(start)} → {_stance(a)}" if start and start.round != a.round else _stance(a)
            out.append(f"**{member_name(agent_id)}**: {moved}")
            if a.revision_note:
                out.append(f"  {a.revision_note}")
            if a.withdrawn_claim_ids:
                out.append(f"  Withdrew: {', '.join(a.withdrawn_claim_ids)}")
            if a.unexplained_shift:
                out.append("  ⚠ changed stance without citing a challenge")
            out.append("")

    out.append(f"## Verdict: {v.label.value.replace('_', ' ').upper()} (confidence {v.confidence:.2f})\n")
    out.append(f"{v.recommendation}\n\n{v.rationale}\n")
    if v.debate_summary:
        out.append(f"**What the debate changed:** {v.debate_summary}\n")

    out.append("### How the Judge weighed each argument\n")
    for e in v.argument_evaluations:
        out.append(f"- **{member_name(e.agent_id)}** ({e.strength.value}): best - {e.best_point}; weakest - {e.weakest_point}")

    if v.claim_rulings:
        out.append("\n### Claim rulings\n")
        for r in v.claim_rulings:
            out.append(f"- `{r.claim_id}` {r.ruling.value}: {r.reason}")

    if v.key_risks:
        out.append("\n### Key risks\n")
        for r in v.key_risks:
            out.append(f"- [{r.severity.value}] {r.risk} — mitigation: {r.mitigation}")

    for title, items in (
        ("Trade-offs", v.trade_offs),
        ("Unresolved disagreements", v.unresolved_disagreements),
        ("Uncertainties", v.uncertainties),
        ("Verdict would change if", v.verdict_would_change_if),
        ("Next steps", v.next_steps),
    ):
        if items:
            out.append(f"\n### {title}\n")
            out.extend(f"- {i}" for i in items)

    d, m = result.debate, result.metrics
    out.append(
        f"\n---\nDebate: {d.rounds} round(s) · {d.evidence_items} evidence items · {d.challenges} challenges · "
        f"{d.concessions} conceded · {d.rebuttals} rebutted · {d.unanswered} unanswered · "
        f"{d.claims_withdrawn} claims withdrawn · {d.stance_changes} stance changes"
    )
    out.append(
        f"{m.llm_calls} model calls · {m.input_tokens:,} input / {m.output_tokens:,} output tokens · "
        f"est. ${m.cost_usd:.4f} · {m.wall_time_s:.1f}s"
    )
    return "\n".join(out)
