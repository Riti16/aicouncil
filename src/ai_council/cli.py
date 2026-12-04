"""The ``ai-council`` command.

    ai-council                       open the web interface in your browser (default)
    ai-council ask "Should we ...?"  run one session in the terminal
    ai-council models                list the models your key can use
    ai-council eval run --name pilot run the evaluation (see ``ai-council eval --help``)

``ai-council "Should we ...?"`` (a question with no sub-command) also works, as ``ask``.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from pathlib import Path

from .config import MAX_DEBATE_ROUNDS, CouncilConfig, data_dir
from .council import estimate_calls, run_council
from .llm import (
    DEFAULT_GEMINI_MODEL,
    PROVIDERS,
    AnthropicLLM,
    CouncilLLMError,
    GeminiLLM,
    OpenRouterLLM,
    create_llm,
    detect_provider,
    is_free_model,
)
from .render import member_name, render_challenge_line, render_position_line, render_report

EFFORTS = ["low", "medium", "high", "xhigh", "max"]


def _progress(node: str, update: dict) -> None:
    def say(line: str) -> None:
        print(line, file=sys.stderr)

    if node == "frame_problem" and "frame" in update:
        say(f"• Problem framed: {update['frame'].decision_statement}")
    elif node == "research":
        evidence = update.get("evidence", [])
        say(f"• Research: {len(evidence)} evidence items" if evidence else f"• Research: none ({update.get('research_note')})")
    elif node == "opening_statement":
        for a in update.get("assessments", []):
            say(f"• Opening — {render_position_line(a)}")
    elif node == "cross_examine":
        for c in update.get("challenges", []):
            say(f"  ⚔ {c.id} {render_challenge_line(c)[:160]}")
    elif node == "respond_and_revise":
        for r in update.get("responses", []):
            say(f"  ↩ {member_name(r.responder)} {r.response.value.replace('_', ' ')}s {r.challenge_id}")
        for a in update.get("assessments", []):
            say(f"• Round {a.round} — {render_position_line(a)}")
    elif node == "judge" and "verdict" in update:
        v = update["verdict"]
        print(f"• The Judge rules: {v.label.value} (confidence {v.confidence:.2f})", file=sys.stderr)


TOP_HELP = """usage: ai-council [command] [options]

Put a decision before the AI Council: specialised AI agents debate it and a Judge rules.

commands:
  (none)    open the web interface in your browser
  web       the same, with options (--port, --no-browser, --host)
  ask       run one session in the terminal: ai-council ask "Should we ...?"
  models    list the models your API key can use
  eval      evaluate the council against single-model baselines

API keys: set OPENROUTER_API_KEY (free models) and optionally GEMINI_API_KEY (web research),
or paste them into the web page. Sessions are saved in {data}.
"""


COMMANDS = ("web", "ask", "models", "eval", "help")
WEB_FLAGS = ("--port", "--host", "--no-browser", "--data-dir")


def route(args: list[str]) -> tuple[str, list[str]]:
    """Which sub-command the arguments ask for, and the arguments to pass on.

    No arguments, or only web-server flags, means the web interface; a bare question (or
    one of the older terminal flags) means ``ask``."""
    if not args:
        return "web", []
    first = args[0]
    if first in COMMANDS:
        return first, args[1:]
    if first in ("-h", "--help"):
        return "help", args[1:]
    if first.split("=", 1)[0] in WEB_FLAGS:
        return "web", args
    return "ask", args


def main(argv: list[str] | None = None) -> int:
    command, rest = route(list(sys.argv[1:] if argv is None else argv))
    if command == "web":
        from .web.server import main as web_main

        return web_main(rest)
    if command == "help":
        print(TOP_HELP.format(data=data_dir()))
        return 0
    if command == "models":
        return ask_main(["--list-models", *rest])
    if command == "eval":
        from .eval.cli import main as eval_main

        return eval_main(rest)
    return ask_main(rest)


def ask_main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="ai-council ask", description="Put a decision before the AI Council.")
    p.add_argument("question", nargs="?", help="The decision to analyse.")
    p.add_argument("--context-file", type=Path, help="Text/Markdown file with background the council should use.")
    p.add_argument("--out", type=Path, help="Also write the full session record (JSON) to this path.")
    p.add_argument(
        "--provider",
        choices=("auto",) + PROVIDERS,
        default="auto",
        help="LLM provider. 'auto' picks the first with a key set: OpenRouter, Gemini, then Claude.",
    )
    p.add_argument("--model", help="Model id for the council members (default depends on the provider).")
    p.add_argument("--judge-model", help="Model id for the Judge, on the same provider (default: --model).")
    p.add_argument(
        "--research-model",
        default=DEFAULT_GEMINI_MODEL,
        help="Gemini model used for web research when the council runs on another provider "
        "and GEMINI_API_KEY is set (default: %(default)s).",
    )
    p.add_argument("--list-models", action="store_true", help="List the models your key can use, then exit.")
    p.add_argument(
        "--rounds",
        type=int,
        choices=range(0, MAX_DEBATE_ROUNDS + 1),
        default=CouncilConfig.max_rounds,
        help="1 = one debate round (default, at most 14 requests); 0 = no debate (6 requests).",
    )
    p.add_argument("--no-research", action="store_true", help="Skip the web-research step.")
    p.add_argument("--member-effort", choices=EFFORTS, default=CouncilConfig.member_effort)
    p.add_argument("--judge-effort", choices=EFFORTS, default=CouncilConfig.judge_effort)
    p.add_argument("--max-concurrency", type=int, help="Limit simultaneous model calls.")
    p.add_argument(
        "--rpm",
        type=int,
        help="Cap requests per minute (Gemini free tier: 5; OpenRouter free models default to 20).",
    )
    p.add_argument("--no-fallbacks", action="store_true", help="Claude only: disable server-side refusal fallbacks.")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="  … %(message)s", stream=sys.stderr)
    for noisy in ("httpx", "httpx2", "google_genai", "google_genai.models"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    try:
        provider = detect_provider() if args.provider == "auto" else args.provider
        if args.list_models:
            if provider == "anthropic":
                p.error("--list-models supports the OpenRouter and Gemini providers.")
            lister = OpenRouterLLM() if provider == "openrouter" else GeminiLLM()
            print("\n".join(lister.list_models()))
            return 0
        if not args.question:
            p.error("a question is required")

        llm = create_llm(provider, args.model, requests_per_minute=args.rpm)
        if isinstance(llm, AnthropicLLM) and args.no_fallbacks:
            llm.use_fallbacks = False
        judge_llm = create_llm(provider, args.judge_model, requests_per_minute=args.rpm) if args.judge_model else None
        if judge_llm is not None and isinstance(llm, OpenRouterLLM):
            judge_llm.rate_limiter = llm.rate_limiter  # one per-minute budget for the whole key

        research_llm = None
        if not args.no_research and provider != "gemini" and (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")):
            research_llm = GeminiLLM(args.research_model, requests_per_minute=5)

        context = args.context_file.read_text() if args.context_file else None
        config = CouncilConfig(
            max_rounds=args.rounds,
            research=not args.no_research,
            member_effort=args.member_effort,
            judge_effort=args.judge_effort,
            max_concurrency=args.max_concurrency,
        )

        if isinstance(llm, OpenRouterLLM) and is_free_model(llm.model):
            needed = estimate_calls(config, research=False)
            remaining = llm.free_requests_remaining()
            if remaining is not None:
                print(f"OpenRouter free requests left today: {remaining} (this run needs up to {needed}).", file=sys.stderr)
                if remaining < needed:
                    print(
                        "Not enough free requests left for a full run today. Try --rounds 0, wait for the daily reset, "
                        "or use another provider.",
                        file=sys.stderr,
                    )
                    return 1

        research_note = f", research: gemini {research_llm.model}" if research_llm else ""
        judge_note = f", judge: {judge_llm.model}" if judge_llm else ""
        print(f"Convening the council ({provider}: {llm.model}{judge_note}{research_note})…", file=sys.stderr)
        result = run_council(
            args.question,
            context=context,
            llm=llm,
            config=config,
            on_update=_progress,
            research_llm=research_llm,
            judge_llm=judge_llm,
        )
    except CouncilLLMError as e:
        print(f"Council run failed: {e}", file=sys.stderr)
        return 1

    print(render_report(result))
    record = result.model_dump_json(indent=2)
    sessions = data_dir() / "sessions"
    sessions.mkdir(parents=True, exist_ok=True)
    saved = sessions / f"cli-{time.strftime('%Y%m%d-%H%M%S')}.json"
    saved.write_text(record)
    print(f"\nSaved to {saved} (replay it in the web interface).", file=sys.stderr)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(record)
        print(f"Full record also written to {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
