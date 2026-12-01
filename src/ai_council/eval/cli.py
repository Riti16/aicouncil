"""``ai-council-eval``: run the Phase 3 evaluation.

    ai-council eval scenarios
    ai-council eval plan   --name pilot --scenarios s04-germany-survey,s06-supplier-prepay
    ai-council eval run    --name pilot --scenarios s04-germany-survey,s06-supplier-prepay
    ai-council eval grade  --name pilot --grader-provider openrouter --grader-model baidu/ernie-5.5-flash-preview:free
    ai-council eval report --name pilot
    ai-council eval review-export --name pilot
    ai-council eval review-import --name pilot

Every command can be rerun: work already done is skipped, so an evaluation can be spread
across several days of free quota.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from ..config import CouncilConfig, data_dir
from ..llm import CouncilLLMError, OpenRouterLLM, create_llm, detect_provider, is_free_model
from .arms import ARMS, calls_per_run
from .human import export_review, import_review
from .report import render_markdown, summarize
from .runner import EvalStore, grade_outputs, plan_calls, run_eval
from .scenarios import load_scenarios

def eval_root() -> Path:
    return data_dir() / "eval"


def _say(line: str) -> None:
    print(line, file=sys.stderr)


def _csv(value: str | None) -> list[str] | None:
    return [v.strip() for v in value.split(",") if v.strip()] if value else None


def _remaining(llm) -> int | None:
    if isinstance(llm, OpenRouterLLM) and is_free_model(llm.model):
        return llm.free_requests_remaining()
    return None


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="ai-council eval", description="Evaluate the AI Council against single-agent baselines.")
    sub = p.add_subparsers(dest="command", required=True)

    def common(sp, *, needs_name=True):
        if needs_name:
            sp.add_argument("--name", required=True, help="Evaluation name; results go to ~/.ai-council/eval/<name>/.")
        sp.add_argument("--scenario-file", type=Path, help="JSON scenario file (default: built-in benchmark).")
        sp.add_argument("--scenarios", help="Comma-separated scenario ids (default: all).")

    sp = sub.add_parser("scenarios", help="List the benchmark scenarios.")
    common(sp, needs_name=False)

    for name in ("plan", "run"):
        sp = sub.add_parser(name, help="Show the call budget." if name == "plan" else "Run the arms (resumable).")
        common(sp)
        sp.add_argument("--arms", help=f"Comma-separated arms (default: {','.join(ARMS)}).")
        sp.add_argument("--repeats", type=int, default=1, help="Runs per scenario and arm (for consistency).")
        sp.add_argument("--pairwise", help="Two arms to compare head to head, e.g. council,single.")
        if name == "run":
            sp.add_argument("--provider", default="auto")
            sp.add_argument("--model")
            sp.add_argument("--judge-model")
            sp.add_argument("--rpm", type=int)
            sp.add_argument("--retry-errors", action="store_true", help="Rerun arm runs that failed earlier.")
            sp.add_argument(
                "--reserve",
                type=int,
                default=0,
                help="Leave this many of today's free requests unused (e.g. for grading).",
            )

    sp = sub.add_parser("grade", help="Grade outputs that have no grade yet (resumable).")
    common(sp)
    sp.add_argument("--grader-provider", default="auto", help="Prefer a different model family from the arms.")
    sp.add_argument("--grader-model")
    sp.add_argument("--rpm", type=int)
    sp.add_argument("--pairwise", help="Two arms to compare head to head, e.g. council,single.")

    sp = sub.add_parser("report", help="Write report.md and report.json.")
    common(sp)
    sp.add_argument("--baseline", default="single")

    sp = sub.add_parser("review-export", help="Write a blinded sheet and CSV for human review.")
    common(sp)
    sp = sub.add_parser("review-import", help="Read the filled-in CSV and compare human and model grades.")
    common(sp)
    sp.add_argument("--csv", type=Path)

    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="  … %(message)s", stream=sys.stderr)
    for noisy in ("httpx", "httpx2", "google_genai", "google_genai.models"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    try:
        scenarios = load_scenarios(args.scenario_file, _csv(args.scenarios))
    except ValueError as e:
        p.error(str(e))

    if args.command == "scenarios":
        for s in scenarios:
            trap = f"  [trap: {', '.join(t.kind.value for t in s.traps)}]" if s.traps else ""
            reviewed = "" if s.reviewed else "  (reference not yet reviewed)"
            print(f"{s.id:24} {s.category:10} {s.question}{trap}{reviewed}")
        return 0

    store = EvalStore(eval_root() / args.name)
    try:
        if args.command in ("plan", "run"):
            arms = _csv(args.arms) or list(ARMS)
            unknown = [a for a in arms if a not in ARMS]
            if unknown:
                p.error(f"unknown arms: {', '.join(unknown)}")
            plan = plan_calls(scenarios, arms, args.repeats, store=store, pairwise=bool(args.pairwise))
            print(json.dumps(plan, indent=2))
            if args.command == "plan":
                return 0

            provider = detect_provider() if args.provider == "auto" else args.provider
            llm = create_llm(provider, args.model, requests_per_minute=args.rpm)
            judge_llm = create_llm(provider, args.judge_model, requests_per_minute=args.rpm) if args.judge_model else None
            if isinstance(judge_llm, OpenRouterLLM) and isinstance(llm, OpenRouterLLM):
                judge_llm.rate_limiter = llm.rate_limiter
            store.write_meta({"provider": provider, "model": llm.model, "judge_model": getattr(judge_llm, "model", None), "arms": arms})

            def can_afford(arm: str) -> bool:
                left = _remaining(llm)
                return left is None or left - args.reserve >= calls_per_run(arm)

            left = _remaining(llm)
            if left is not None:
                _say(f"OpenRouter free requests left today: {left}; the remaining arm runs need {plan['arm_calls']}.")
            status = run_eval(
                store, scenarios, arms, llm, repeats=args.repeats, base_config=CouncilConfig(research=False),
                judge_llm=judge_llm, retry_errors=args.retry_errors, on_progress=_say, can_afford=can_afford,
            )
        elif args.command == "grade":
            provider = detect_provider() if args.grader_provider == "auto" else args.grader_provider
            grader = create_llm(provider, args.grader_model, requests_per_minute=args.rpm)
            _say(f"Grader: {provider} {grader.model}")
            pair = tuple(_csv(args.pairwise)) if args.pairwise else None
            if pair is not None and len(pair) != 2:
                p.error("--pairwise takes exactly two arms")
            status = grade_outputs(store, scenarios, grader, pairwise=pair, on_progress=_say)
        elif args.command == "report":
            summary = summarize(scenarios, store.outputs(), store.grades(), store.pairwise(), baseline=args.baseline)
            (store.root / "report.json").write_text(json.dumps(summary, indent=2))
            markdown = render_markdown(summary)
            (store.root / "report.md").write_text(markdown)
            print(markdown)
            _say(f"Written to {store.root / 'report.md'} and report.json")
            return 0
        elif args.command == "review-export":
            paths = export_review(store, scenarios)
            for label, path in paths.items():
                _say(f"{label}: {path}")
            return 0
        else:  # review-import
            print(json.dumps(import_review(store, scenarios, args.csv), indent=2))
            return 0
    except CouncilLLMError as e:
        _say(f"Stopped: {e}")
        return 1

    _say(f"Done {status.completed}, failed {status.failed}, remaining {status.remaining}.")
    if status.paused:
        _say(f"Paused: {status.reason}\nRerun the same command after the quota resets to continue.")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
