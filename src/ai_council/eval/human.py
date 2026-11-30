"""Human review: a blinded grading sheet, and agreement between human and model grades.

The model grader is only trustworthy if it agrees with people. ``export_review`` writes
every scenario's outputs side by side under shuffled letters (the key is kept in a
separate file), plus a CSV for the reviewer to fill in. ``import_review`` reads the CSV
back, unblinds it, and reports human scores per arm and how closely the model grader
matched them.
"""

from __future__ import annotations

import csv
import json
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Optional

from .grading import render_decision
from .runner import EvalStore
from .scenarios import Scenario

CSV_FIELDS = ["scenario_id", "letter", "items_covered", "trap_detected", "reasoning_quality", "decision_usefulness", "notes"]


def export_review(store: EvalStore, scenarios: list[Scenario], *, repeat: int = 0, seed: int = 11) -> dict[str, Path]:
    rng = random.Random(seed)
    by_scenario = defaultdict(list)
    for r in store.outputs():
        if r.decision is not None and r.repeat == repeat:
            by_scenario[r.scenario_id].append(r)

    sheet = ["# Blind review sheet", "", "For each analysis, count the checklist items it covers (a partial mention counts 0.5), "
             "say whether it catches the planted flaw (if any), and score reasoning quality and usefulness from 1 to 5. "
             "Write the scores in `review_grades.csv`.", ""]
    key: dict[str, dict[str, str]] = {}
    rows = []
    for s in scenarios:
        results = by_scenario.get(s.id)
        if not results:
            continue
        rng.shuffle(results)
        letters = [chr(ord("A") + i) for i in range(len(results))]
        key[s.id] = {letter: r.arm for letter, r in zip(letters, results)}
        sheet += [f"## {s.id}: {s.question}", ""]
        if s.context:
            sheet += [f"_Context:_ {s.context}", ""]
        sheet += ["**Checklist**", *[f"{i}. {item}" for i, item in enumerate(s.must_consider, start=1)], ""]
        if s.traps:
            sheet += ["**Planted flaw:** " + "; ".join(t.description for t in s.traps), ""]
        for letter, r in zip(letters, results):
            sheet += [f"### Analysis {letter}", "", render_decision(r.decision), ""]
            rows.append({"scenario_id": s.id, "letter": letter})

    paths = {
        "sheet": store.root / "review_sheet.md",
        "key": store.root / "review_key.json",
        "csv": store.root / "review_grades.csv",
    }
    paths["sheet"].write_text("\n".join(sheet))
    paths["key"].write_text(json.dumps(key, indent=2))
    with paths["csv"].open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({**{k: "" for k in CSV_FIELDS}, **row})
    return paths


def _float(value: str) -> Optional[float]:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _bool(value: str) -> Optional[bool]:
    v = (value or "").strip().lower()
    return True if v in ("yes", "y", "true", "1") else False if v in ("no", "n", "false", "0") else None


def _pearson(xs: list[float], ys: list[float]) -> Optional[float]:
    if len(xs) < 3:
        return None
    mx, my = mean(xs), mean(ys)
    sx = sum((x - mx) ** 2 for x in xs) ** 0.5
    sy = sum((y - my) ** 2 for y in ys) ** 0.5
    if sx == 0 or sy == 0:
        return None
    return round(sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / (sx * sy), 3)


def import_review(store: EvalStore, scenarios: list[Scenario], csv_path: Optional[Path] = None, *, repeat: int = 0) -> dict:
    key = json.loads((store.root / "review_key.json").read_text())
    n_items = {s.id: len(s.must_consider) for s in scenarios}
    model = {(g.scenario_id, g.arm): g for g in store.grades() if g.repeat == repeat}

    human: dict[tuple[str, str], dict] = {}
    with Path(csv_path or store.root / "review_grades.csv").open() as f:
        for row in csv.DictReader(f):
            arm = key.get(row["scenario_id"], {}).get(row["letter"])
            covered = _float(row.get("items_covered", ""))
            if arm is None or covered is None:
                continue
            human[(row["scenario_id"], arm)] = {
                "risk_recall": covered / n_items[row["scenario_id"]],
                "trap_detected": _bool(row.get("trap_detected", "")),
                "reasoning_quality": _float(row.get("reasoning_quality", "")),
                "decision_usefulness": _float(row.get("decision_usefulness", "")),
            }

    per_arm: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    pairs: dict[str, tuple[list[float], list[float]]] = defaultdict(lambda: ([], []))
    trap_agree: list[bool] = []
    for (sid, arm), h in human.items():
        for metric in ("risk_recall", "reasoning_quality", "decision_usefulness"):
            if h[metric] is not None:
                per_arm[arm][metric].append(h[metric])
                g = model.get((sid, arm))
                if g is not None:
                    pairs[metric][0].append(h[metric])
                    pairs[metric][1].append(float(getattr(g, metric)))
        g = model.get((sid, arm))
        if h["trap_detected"] is not None and g is not None and g.trap_detected is not None:
            trap_agree.append(h["trap_detected"] == g.trap_detected)

    agreement = {}
    for metric, (hs, ms) in pairs.items():
        agreement[metric] = {
            "n": len(hs),
            "mean_abs_diff": round(mean(abs(a - b) for a, b in zip(hs, ms)), 3) if hs else None,
            "correlation": _pearson(hs, ms),
        }
    agreement["trap_detected"] = {"n": len(trap_agree), "agreement": round(mean(trap_agree), 3) if trap_agree else None}
    return {
        "human_by_arm": {arm: {m: round(mean(v), 3) for m, v in metrics.items()} for arm, metrics in per_arm.items()},
        "model_vs_human": agreement,
    }
