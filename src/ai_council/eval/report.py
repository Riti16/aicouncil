"""Aggregate an evaluation into per-arm metrics, paired comparisons and a Markdown report.

Repeats are averaged within a scenario first, so every scenario counts once. Comparisons
with the baseline arm are paired by scenario, with a bootstrap 95% confidence interval;
with a handful of scenarios the intervals will be wide, and the report says so.
"""

from __future__ import annotations

import random
from collections import Counter, defaultdict
from statistics import mean
from typing import Optional

from .arms import ArmResult
from .grading import Grade, PairwiseResult
from .scenarios import Scenario

PAIRED_METRICS = ("risk_recall", "reasoning_quality", "decision_usefulness", "label_acceptable")


def _per_scenario(values: dict[str, list[float]]) -> dict[str, float]:
    return {sid: mean(v) for sid, v in values.items() if v}


def bootstrap_ci(diffs: list[float], *, resamples: int = 2000, seed: int = 7) -> tuple[float, float]:
    if len(diffs) < 2:
        return (float("nan"), float("nan"))
    rng = random.Random(seed)
    means = sorted(mean(rng.choices(diffs, k=len(diffs))) for _ in range(resamples))
    return (means[int(0.025 * resamples)], means[int(0.975 * resamples) - 1])


def summarize(
    scenarios: list[Scenario],
    outputs: list[ArmResult],
    grades: list[Grade],
    pairwise: list[PairwiseResult],
    *,
    baseline: str = "single",
) -> dict:
    by_id = {s.id: s for s in scenarios}
    arms = sorted({r.arm for r in outputs}, key=lambda a: (a != baseline, a))
    grade_by_key = {g.key: g for g in grades}

    arm_stats: dict[str, dict] = {}
    scenario_scores: dict[str, dict[str, dict[str, float]]] = {}  # arm -> metric -> scenario -> value
    for arm in arms:
        runs = [r for r in outputs if r.arm == arm and r.scenario_id in by_id]
        ok = [r for r in runs if r.decision is not None]
        gs = [grade_by_key[r.key] for r in ok if r.key in grade_by_key]

        per: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
        for g in gs:
            per["risk_recall"][g.scenario_id].append(g.risk_recall)
            per["reasoning_quality"][g.scenario_id].append(g.reasoning_quality)
            per["decision_usefulness"][g.scenario_id].append(g.decision_usefulness)
            per["label_acceptable"][g.scenario_id].append(float(g.label_acceptable))
            if g.trap_detected is not None:
                per["trap_detected"][g.scenario_id].append(float(g.trap_detected))
        scenario_scores[arm] = {metric: _per_scenario(values) for metric, values in per.items()}

        labels: dict[str, list[str]] = defaultdict(list)
        for r in ok:
            labels[r.scenario_id].append(r.decision.label.value)
        consistency = [Counter(v).most_common(1)[0][1] / len(v) for v in labels.values() if len(v) > 1]

        facts = sum(g.facts_checked for g in gs)
        false_facts = sum(g.facts_likely_false for g in gs)
        debates = [r.debate for r in ok if r.debate is not None and r.debate.challenges]
        conceded = sum(d.concessions for d in debates)
        rebutted = sum(d.rebuttals for d in debates)
        split = [d for d in debates if d.full_concessions is not None]  # runs recorded since the split
        ruled = [d for d in split if d.points_unruled is not None]

        def avg(metric: str) -> Optional[float]:
            vals = list(scenario_scores[arm].get(metric, {}).values())
            return round(mean(vals), 3) if vals else None

        arm_stats[arm] = {
            "scenarios": len({r.scenario_id for r in ok}),
            "runs": len(runs),
            "failure_rate": round(1 - len(ok) / len(runs), 3) if runs else None,
            "graded": len(gs),
            "risk_recall": avg("risk_recall"),
            "trap_detection": avg("trap_detected"),
            "label_acceptable": avg("label_acceptable"),
            "reasoning_quality": avg("reasoning_quality"),
            "decision_usefulness": avg("decision_usefulness"),
            "facts_checked": facts,
            "facts_likely_false_rate": round(false_facts / facts, 3) if facts else None,
            "label_consistency": round(mean(consistency), 3) if consistency else None,
            "calls_per_run": round(mean(len(r.calls) for r in ok), 1) if ok else None,
            "tokens_per_run": round(mean(sum(c.input_tokens + c.output_tokens for c in r.calls) for r in ok)) if ok else None,
            "seconds_per_run": round(mean(r.wall_time_s for r in ok), 1) if ok else None,
            "cost_per_run_usd": round(mean(sum(c.cost_usd for c in r.calls) for r in ok), 4) if ok else None,
            "decision_words": round(mean(g.decision_words for g in gs)) if gs else None,
            "concession_rate": round(conceded / (conceded + rebutted), 3) if conceded + rebutted else None,
            "stance_changes_per_run": round(mean(d.stance_changes for d in debates), 2) if debates else None,
            "full_concession_rate": _share(split, "full_concessions"),
            "concessions_without_error": sum(d.concessions_without_error for d in split) if split else None,
            "points_unruled_per_run": round(mean(d.points_unruled for d in ruled), 2) if ruled else None,
        }

    paired: dict[str, dict[str, dict]] = {}
    if baseline in scenario_scores:
        for arm in arms:
            if arm == baseline:
                continue
            paired[arm] = {}
            for metric in PAIRED_METRICS:
                base = scenario_scores[baseline].get(metric, {})
                mine = scenario_scores[arm].get(metric, {})
                diffs = [mine[s] - base[s] for s in mine if s in base]
                low, high = bootstrap_ci(diffs)
                paired[arm][metric] = {
                    "n": len(diffs),
                    "mean_diff": round(mean(diffs), 3) if diffs else None,
                    "ci95": [round(low, 3), round(high, 3)] if diffs and len(diffs) > 1 else None,
                }

    categories: dict[str, dict[str, Optional[float]]] = {}
    for arm in arms:
        by_cat: dict[str, list[float]] = defaultdict(list)
        for sid, v in scenario_scores[arm].get("risk_recall", {}).items():
            by_cat[by_id[sid].category].append(v)
        for cat, vals in by_cat.items():
            categories.setdefault(cat, {})[arm] = round(mean(vals), 3)

    head_to_head: dict[str, dict[str, int]] = {}
    for p in pairwise:
        key = f"{p.arm_a} vs {p.arm_b}"
        tally = head_to_head.setdefault(key, {p.arm_a: 0, p.arm_b: 0, "tie": 0})
        tally[p.winner] = tally.get(p.winner, 0) + 1

    return {
        "baseline": baseline,
        "arms": arm_stats,
        "paired_vs_baseline": paired,
        "risk_recall_by_category": categories,
        "head_to_head": head_to_head,
        "scenarios_reviewed": sum(s.reviewed for s in scenarios if s.id in {r.scenario_id for r in outputs}),
        "scenarios_total": len({r.scenario_id for r in outputs}),
    }


def render_markdown(summary: dict) -> str:
    arms = summary["arms"]
    names = list(arms)

    def fmt(v):
        if v is None:
            return "–"
        return f"{v:.3f}" if isinstance(v, float) else str(v)

    rows = [
        ("Scenarios", "scenarios"),
        ("Failure rate", "failure_rate"),
        ("Risk recall (0–1)", "risk_recall"),
        ("Trap detection (0–1)", "trap_detection"),
        ("Acceptable verdict (0–1)", "label_acceptable"),
        ("Reasoning quality (1–5)", "reasoning_quality"),
        ("Usefulness (1–5)", "decision_usefulness"),
        ("Facts flagged likely false", "facts_likely_false_rate"),
        ("Verdict consistency across repeats", "label_consistency"),
        ("Model calls per run", "calls_per_run"),
        ("Tokens per run", "tokens_per_run"),
        ("Seconds per run", "seconds_per_run"),
        ("Cost per run (USD)", "cost_per_run_usd"),
        ("Decision length (words)", "decision_words"),
        ("Concession rate in debate (full or partial)", "concession_rate"),
        ("Full concession rate", "full_concession_rate"),
        ("Concessions that named no error", "concessions_without_error"),
        ("Surviving points the Judge skipped, per run", "points_unruled_per_run"),
    ]
    out = ["# AI Council evaluation", ""]
    reviewed, total = summary["scenarios_reviewed"], summary["scenarios_total"]
    if reviewed < total:
        out.append(
            f"> {total - reviewed} of {total} scenario references have not been reviewed by a person yet; "
            "treat these results as indicative.\n"
        )
    out.append("| Metric | " + " | ".join(names) + " |")
    out.append("|---|" + "---|" * len(names))
    for label, key in rows:
        out.append(f"| {label} | " + " | ".join(fmt(arms[a].get(key)) for a in names) + " |")

    if any(d["n"] for m in summary["paired_vs_baseline"].values() for d in m.values()):
        out += ["", f"## Compared with `{summary['baseline']}` (paired by scenario)", ""]
        out.append("| Arm | Metric | n | Mean difference | 95% CI |")
        out.append("|---|---|---|---|---|")
        for arm, metrics in summary["paired_vs_baseline"].items():
            for metric, d in metrics.items():
                if not d["n"]:
                    continue
                ci = f"[{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}]" if d["ci95"] else "–"
                diff = f"{d['mean_diff']:+.3f}" if d["mean_diff"] is not None else "–"
                out.append(f"| {arm} | {metric} | {d['n']} | {diff} | {ci} |")
        if any(d["n"] < 10 for m in summary["paired_vs_baseline"].values() for d in m.values()):
            out.append("\nFewer than 10 paired scenarios: the intervals are wide and differences are not conclusive.")

    if summary["risk_recall_by_category"]:
        out += ["", "## Risk recall by category", "", "| Category | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
        for cat, vals in sorted(summary["risk_recall_by_category"].items()):
            out.append(f"| {cat} | " + " | ".join(fmt(vals.get(a)) for a in names) + " |")

    if summary["head_to_head"]:
        out += ["", "## Head to head (blind, both orders; disagreement counts as a tie)", ""]
        for pair, tally in summary["head_to_head"].items():
            out.append(f"- {pair}: " + ", ".join(f"{k} {v}" for k, v in tally.items()))
    return "\n".join(out) + "\n"


def _share(debates: list, field: str) -> Optional[float]:
    answered = sum(d.concessions + d.rebuttals for d in debates)
    return round(sum(getattr(d, field) for d in debates) / answered, 3) if answered else None
