"""FastAPI server for the AI Council interface.

    ai-council                # opens http://127.0.0.1:8000 in your browser

Endpoints
    GET  /api/status                  which keys are set, model, free requests left, roster
    POST /api/keys                    set an API key for this server process (checked, kept in memory only)
    DELETE /api/keys/{provider}       forget a key set from the page
    POST /api/runs                    start a live council run (one at a time: free quotas are small)
    GET  /api/runs/{id}/events        server-sent events for a live run (replays from the start)
    GET  /api/saved                   saved runs that can be replayed
    GET  /api/saved/{name}/events     server-sent events re-enacting a saved run (no model calls)
                                      and, if it was graded live, its comparison with a single AI
    GET  /api/evals                   evaluations (your own, plus a bundled sample)
    GET  /api/evals/{name}            an evaluation's summary and per-scenario grades
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, ValidationError

from ..agents.specs import COUNCIL_MEMBERS
from ..config import MAX_DEBATE_ROUNDS, CouncilConfig, data_dir
from ..council import CouncilResult, estimate_calls, load_council_result, run_council
from ..config import MAIN_BACKUP_MODELS, MIXED_MEMBER_MODELS
from ..eval.live import GRADER_MODELS, LiveComparison, LiveGrader, grading_calls
from ..eval.report import summarize
from ..eval.runner import EvalStore
from ..eval.scenarios import load_scenarios
from ..llm import (
    DEFAULT_GEMINI_MODEL,
    DEFAULT_OPENROUTER_MODEL,
    CouncilLLMError,
    FallbackLLM,
    GeminiLLM,
    LLMClient,
    OpenRouterLLM,
    create_llm,
    detect_provider,
    free_quota_reset,
    is_free_model,
    until_reset,
)
from .events import compare_event, done_event, jsonable, replay_events, update_events

STATIC = Path(__file__).parent / "static"
SAMPLES = Path(__file__).parent / "samples"  # a recorded debate and evaluation, so the page works with no key
NAME = re.compile(r"^[A-Za-z0-9_.-]{1,80}$")
KEY_PROVIDERS = ("openrouter", "gemini")
ENV_NAMES = {"openrouter": ("OPENROUTER_API_KEY",), "gemini": ("GEMINI_API_KEY", "GOOGLE_API_KEY")}


class KeyRequest(BaseModel):
    provider: str = Field(pattern="^(openrouter|gemini)$")
    key: str = Field(min_length=8, max_length=300)


class RunRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    context: Optional[str] = Field(default=None, max_length=8000)
    rounds: int = Field(default=1, ge=0, le=MAX_DEBATE_ROUNDS)
    research: bool = True
    compare: bool = True  # also ask a single AI, and grade both answers
    mix_models: bool = True  # each member on a different free model (OpenRouter only)


@dataclass
class LiveRun:
    id: str
    events: list[dict] = field(default_factory=list)
    finished: bool = False


class _RunLogHandler(logging.Handler):
    """Forwards the council's own log lines (rate-limit waits etc.) into the active run."""

    def __init__(self, sink: Callable[[str], None]) -> None:
        super().__init__(level=logging.INFO)
        self.sink = sink

    def emit(self, record: logging.LogRecord) -> None:
        self.sink(record.getMessage())


Keys = dict[str, Optional[str]]
LLMFactory = Callable[[Keys], tuple[LLMClient, Optional[LLMClient]]]
GraderFactory = Callable[[Keys, LLMClient], LLMClient]
MembersFactory = Callable[[Keys, LLMClient], dict[str, LLMClient]]
KeyChecker = Callable[[str, str], Optional[str]]


def env_key(provider: str) -> Optional[str]:
    return next((os.environ[n] for n in ENV_NAMES[provider] if os.environ.get(n)), None)


def default_llms(keys: Keys) -> tuple[LLMClient, Optional[LLMClient]]:
    """Council model from keys pasted into the page or set in the environment, plus Gemini for
    research when the council runs on another provider."""
    openrouter = keys.get("openrouter") or env_key("openrouter")
    gemini = keys.get("gemini") or env_key("gemini")
    env = dict(os.environ)
    if openrouter:
        env["OPENROUTER_API_KEY"] = openrouter
    if gemini:
        env["GEMINI_API_KEY"] = gemini
    provider = detect_provider(env)
    api_key = {"openrouter": openrouter, "gemini": gemini}.get(provider)
    llm = create_llm(provider, api_key=api_key)
    research = GeminiLLM(DEFAULT_GEMINI_MODEL, api_key=gemini, requests_per_minute=5) if gemini and provider != "gemini" else None
    return llm, research


def default_grader(keys: Keys, llm: LLMClient) -> LLMClient:
    """The model that grades live answers: on OpenRouter, a different model from the one that
    wrote both final answers (same key, same free daily allowance); otherwise the council's own.
    If the grader fails (free models are often rate-limited by their provider), the next model
    on the list takes over."""
    if isinstance(llm, OpenRouterLLM):
        listed = llm.listed_models(GRADER_MODELS, avoid=[llm.model])
        if len(listed) == 1:
            return llm.with_model(listed[0])
        if listed:
            return FallbackLLM([llm.with_model(m, attempts=2) for m in listed], name="The grader")
    return llm


def main_chain(llm: LLMClient) -> LLMClient:
    """The main model (framing, the Judge, the single AI) with MAIN_BACKUP_MODELS behind it: if it
    fails, the next takes over for the rest of the session. Members fall back to this chain too.
    A model OpenRouter reports as down right now is left out."""
    if not isinstance(llm, OpenRouterLLM):
        return llm
    models = llm.listed_models([llm.model, *MAIN_BACKUP_MODELS])
    if not models or models == [llm.model]:
        return llm
    # The first model is retried less when others stand behind it, so a busy one is left sooner.
    return FallbackLLM([llm.with_model(m, attempts=3 if m == llm.model else 2) for m in models], name="The main model")


def default_member_models(keys: Keys, llm: LLMClient) -> dict[str, LLMClient]:
    """A different free model for each member when the council runs on OpenRouter, never the
    main model and never one another member already has. A member whose preferred models are
    not listed today, or are taken, keeps the main model. Each member's other listed models
    are its fallbacks, in order, before the main model (which the member falls back to itself)."""
    if not isinstance(llm, OpenRouterLLM):
        return {}
    own: dict[str, str] = {}
    for agent_id, preferences in MIXED_MEMBER_MODELS.items():
        model = llm.pick_model(preferences, avoid=[llm.model, *own.values()])
        if model:
            own[agent_id] = model
    names = {m.id: m.name for m in COUNCIL_MEMBERS}
    chosen: dict[str, LLMClient] = {}
    for agent_id, model in own.items():
        # A fallback may be shared with another member; it is only used when this one's own fails.
        others = [m for m in llm.listed_models(MIXED_MEMBER_MODELS[agent_id], avoid=[llm.model, *own.values()])]
        chain = [llm.with_model(m, attempts=2) for m in [model, *others]]  # each has a fallback: give up sooner
        chosen[agent_id] = chain[0] if len(chain) == 1 else FallbackLLM(chain, name=names.get(agent_id, agent_id))
    return chosen


def out_of_requests(left: int, needed: int, council: int, req: RunRequest) -> str:
    """Why a session cannot start on today's free requests, when they come back, and what still fits."""
    fits = []
    if req.compare and left >= council:
        fits.append(f'untick "Grade against a single AI" (the council alone needs up to {council})')
    if req.rounds > 0 and left >= estimate_calls(CouncilConfig(max_rounds=0), research=False):
        fits.append(f"choose No debate ({estimate_calls(CouncilConfig(max_rounds=0), research=False)} requests, without grading)")
    fits.append("replay a saved session (free)")
    return (
        f"Not enough free requests left today: {left} left, and this session needs up to {needed}. "
        f"Free requests reset at midnight UTC, in {until_reset()}. Until then you can " + ", or ".join(fits) + "."
    )


def check_key(provider: str, key: str) -> Optional[str]:
    """None if the key works, otherwise a short reason. Makes no model calls."""
    try:
        if provider == "openrouter":
            ok, _ = OpenRouterLLM(api_key=key).check_key()
            return None if ok else "OpenRouter did not accept this key."
        GeminiLLM(api_key=key).list_models()
        return None
    except Exception as e:  # any failure means the key cannot be used
        return f"The key could not be verified ({str(e)[:160]})."


def create_app(
    runs_dir: Optional[Path] = None,
    llm_factory: LLMFactory = default_llms,
    replay_speed: float = 1.0,
    key_checker: KeyChecker = check_key,
    samples_dir: Optional[Path] = SAMPLES,
    grader_factory: GraderFactory = default_grader,
    members_factory: MembersFactory = default_member_models,
) -> FastAPI:
    app = FastAPI(title="AI Council")
    runs_dir = Path(runs_dir) if runs_dir is not None else data_dir()
    runs: dict[str, LiveRun] = {}
    lock = threading.Lock()
    active: dict[str, Optional[str]] = {"id": None}
    saved_dir = runs_dir / "sessions"
    graded_dir = saved_dir / "graded"  # live comparisons with a single AI, one per graded session
    # Keys pasted into the page live only in this process's memory: never written to disk,
    # never logged, never sent back to the browser.
    keys: Keys = {p: None for p in KEY_PROVIDERS}

    # -- API keys -----------------------------------------------------------

    @app.post("/api/keys")
    def set_key(req: KeyRequest) -> dict:
        key = req.key.strip()
        problem = key_checker(req.provider, key)
        if problem:
            raise HTTPException(400, problem)
        keys[req.provider] = key
        return {"ok": True}

    @app.delete("/api/keys/{provider}")
    def forget_key(provider: str) -> dict:
        if provider not in KEY_PROVIDERS:
            raise HTTPException(404, "Unknown provider.")
        keys[provider] = None
        return {"ok": True}

    # -- live runs ----------------------------------------------------------

    def push(run: LiveRun, event: dict) -> None:
        with lock:
            run.events.append(event)

    def execute(
        run: LiveRun,
        req: RunRequest,
        llm: LLMClient,
        research_llm: Optional[LLMClient],
        grader: Optional[LLMClient],
        member_llms: dict[str, LLMClient],
    ) -> None:
        handler = _RunLogHandler(lambda msg: push(run, {"type": "log", "message": msg}))
        logger = logging.getLogger("ai_council")
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        live = None
        main = main_chain(llm)
        if grader is not None:  # the single AI answers and the checklist is written while the council works
            live = LiveGrader(main, grader, req.question, req.context, on_update=lambda c: push(run, compare_event(c)))
            live.start()
        try:
            config = CouncilConfig(max_rounds=req.rounds, research=req.research)
            result = run_council(
                req.question,
                context=req.context,
                llm=main,
                config=config,
                research_llm=research_llm if req.research else None,
                member_llms=member_llms,
                on_update=lambda node, update: [push(run, e) for e in update_events(node, update)],
            )
            saved_dir.mkdir(parents=True, exist_ok=True)
            name = f"web-{time.strftime('%Y%m%d-%H%M%S')}-{run.id[:6]}"
            (saved_dir / f"{name}.json").write_text(result.model_dump_json(indent=2))
            push(run, done_event(result, saved_as=name))
            if live is not None:
                comparison = live.finish(result)
                graded_dir.mkdir(parents=True, exist_ok=True)
                (graded_dir / f"{name}.json").write_text(comparison.model_dump_json(indent=2))
        except CouncilLLMError as e:
            push(run, {"type": "error", "message": str(e)})
        except Exception as e:  # surface unexpected failures to the page rather than hanging it
            push(run, {"type": "error", "message": f"Unexpected error: {e}"})
        finally:
            logger.removeHandler(handler)
            with lock:
                run.finished = True
                active["id"] = None

    @app.post("/api/runs")
    def start_run(req: RunRequest) -> dict:
        with lock:
            if active["id"] is not None:
                raise HTTPException(409, "A council session is already running. Free quotas allow one at a time.")
        try:
            llm, research_llm = llm_factory(keys)
        except CouncilLLMError as e:
            raise HTTPException(400, str(e)) from e
        if isinstance(llm, OpenRouterLLM) and is_free_model(llm.model):
            council = estimate_calls(CouncilConfig(max_rounds=req.rounds), research=False)
            needed = council + (grading_calls(req.rounds > 0) if req.compare else 0)
            left = llm.free_requests_remaining()
            if left is not None and left < needed:
                raise HTTPException(429, out_of_requests(left, needed, council, req))
        grader = grader_factory(keys, llm) if req.compare else None
        member_llms = members_factory(keys, llm) if req.mix_models else {}
        run = LiveRun(id=uuid.uuid4().hex)
        run.events.append({
            "type": "started",
            "question": req.question,
            "context": req.context,
            "models": sorted({getattr(m, "model", "?") for m in [llm, *member_llms.values()]}),
            "planned_models": {agent_id: getattr(m, "model", "?") for agent_id, m in member_llms.items()},
            "rounds": req.rounds,
            "compare": req.compare,
        })
        with lock:
            if active["id"] is not None:
                raise HTTPException(409, "A council session is already running.")
            runs[run.id] = run
            active["id"] = run.id
        threading.Thread(target=execute, args=(run, req, llm, research_llm, grader, member_llms), daemon=True).start()
        return {"id": run.id}

    async def follow(run: LiveRun):
        sent = 0
        while True:
            with lock:
                pending = run.events[sent:]
                finished = run.finished
            for event in pending:
                yield f"data: {json.dumps(event)}\n\n"
            sent += len(pending)
            if finished and not pending:
                break
            await asyncio.sleep(0.25)

    @app.get("/api/runs/{run_id}/events")
    def run_events(run_id: str):
        run = runs.get(run_id)
        if run is None:
            raise HTTPException(404, "No such run.")
        return StreamingResponse(follow(run), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})

    # -- saved runs ---------------------------------------------------------

    def saved_files() -> dict[str, Path]:
        files = {}
        for folder in (samples_dir, runs_dir, saved_dir):
            if folder is None:
                continue
            if folder.is_dir():
                for path in folder.glob("*.json"):
                    files[path.stem] = path
        return files

    def load_saved(name: str) -> CouncilResult:
        path = saved_files().get(name) if NAME.match(name) else None
        if path is None:
            raise HTTPException(404, "No such saved session.")
        try:
            return load_council_result(path.read_text())
        except (ValidationError, ValueError) as e:
            raise HTTPException(422, "That file is not a council session.") from e

    @app.get("/api/saved")
    def list_saved() -> list[dict]:
        items = []
        for name, path in saved_files().items():
            try:
                r = load_council_result(path.read_text())
            except (ValidationError, ValueError):
                continue  # other JSON files
            items.append({
                "name": name,
                "sample": samples_dir is not None and path.parent == samples_dir,
                "question": r.question,
                "verdict": r.verdict.label.value,
                "rounds": r.debate.rounds,
                "models": sorted({c.model for c in r.calls}),
                "modified": path.stat().st_mtime,
            })
        return sorted(items, key=lambda i: (i["sample"], -i["modified"]))  # your own sessions first

    @app.get("/api/saved/{name}/events")
    def saved_events(name: str, speed: float = 1.0):
        result = load_saved(name)
        pace = max(0.0, replay_speed / max(speed, 0.1))

        graded = graded_dir / f"{name}.json"
        comparison = LiveComparison.model_validate_json(graded.read_text()) if graded.exists() else None

        async def stream():
            for pause, event in replay_events(result, name):
                if pause and pace:
                    await asyncio.sleep(pause * pace)
                yield f"data: {json.dumps(event)}\n\n"
            if comparison is not None:
                yield f"data: {json.dumps(compare_event(comparison))}\n\n"

        return StreamingResponse(stream(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})

    # -- evaluations ---------------------------------------------------------

    def eval_dirs() -> dict[str, Path]:
        found = {}
        for root in ((samples_dir / "eval") if samples_dir else None, runs_dir / "eval"):
            if root is not None and root.is_dir():
                for p in root.iterdir():
                    if (p / "outputs.jsonl").exists():
                        found[p.name] = p
        return found

    @app.get("/api/evals")
    def list_evals() -> list[str]:
        dirs = eval_dirs()
        return sorted(dirs, key=lambda n: (n.startswith("sample-"), n))

    @app.get("/api/evals/{name}")
    def get_eval(name: str) -> dict:
        path = eval_dirs().get(name) if NAME.match(name) else None
        if path is None:
            raise HTTPException(404, "No such evaluation.")
        store = EvalStore(path)
        scenarios = load_scenarios()
        outputs, grades = store.outputs(), store.grades()
        summary = summarize(scenarios, outputs, grades, store.pairwise())
        by_id = {s.id: s for s in scenarios}
        rows = []
        for sid in sorted({r.scenario_id for r in outputs}):
            s = by_id.get(sid)
            row = {
                "id": sid,
                "question": s.question if s else sid,
                "traps": [t.kind.value for t in s.traps] if s else [],
                # What the grading was done against, so the page can show a worked example.
                "checklist": s.must_consider if s else [],
                "flaws": [t.description for t in s.traps] if s else [],
                "acceptable_labels": [label.value for label in s.acceptable_labels] if s else [],
                "arms": {},
                "answers": {},
            }
            # Each system's actual answer, so the page can show them side by side.
            for r in outputs:
                if r.scenario_id == sid and r.repeat == 0 and r.decision is not None:
                    row["answers"][r.arm] = {
                        **r.decision.model_dump(mode="json", exclude={"claims"}),
                        "requests": len(r.calls),
                        "tokens": sum(c.input_tokens + c.output_tokens for c in r.calls),
                        "seconds": r.wall_time_s,
                    }
            for g in grades:
                if g.scenario_id == sid and g.repeat == 0:
                    row["arms"][g.arm] = {
                        "risk_recall": g.risk_recall,
                        "trap_detected": g.trap_detected,
                        "reasoning_quality": g.reasoning_quality,
                        "decision_usefulness": g.decision_usefulness,
                        "label": next((r.decision.label.value for r in outputs if r.key == g.key and r.decision), None),
                        "label_acceptable": g.label_acceptable,
                        "coverage": [c.coverage.value for c in g.coverage],
                        "comments": g.comments,
                    }
            rows.append(row)
        models = {
            "answers": sorted({c.model for r in outputs for c in r.calls}),
            "grader": sorted({g.call.model for g in grades}),
        }
        return {"name": name, "summary": summary, "scenarios": rows, "models": models}

    # -- status and page -----------------------------------------------------

    @app.get("/api/status")
    def status() -> dict:
        sources = {p: "page" if keys[p] else "environment" if env_key(p) else None for p in KEY_PROVIDERS}
        sources["anthropic"] = "environment" if os.environ.get("ANTHROPIC_API_KEY") else None
        info: dict = {"keys": sources, "busy": active["id"] is not None, "provider": None, "model": None, "free_requests_left": None}
        try:
            llm, research = llm_factory(keys)
            info["model"] = getattr(llm, "model", None)
            info["provider"] = type(llm).__name__.replace("LLM", "").lower()
            info["research_model"] = getattr(research, "model", None)
            info["can_mix"] = isinstance(llm, OpenRouterLLM)
            if info["can_mix"]:
                info["mix_plan"] = {agent_id: m.model for agent_id, m in members_factory(keys, llm).items()}
            if isinstance(llm, OpenRouterLLM) and is_free_model(llm.model):
                info["free_requests_left"] = llm.free_requests_remaining()
        except CouncilLLMError:
            pass
        if info["model"] is None:  # no key yet: show the models a session would use once one is added
            info["mix_plan"] = {agent_id: models[0] for agent_id, models in MIXED_MEMBER_MODELS.items()}
        info["main_model"] = info["model"] or DEFAULT_OPENROUTER_MODEL
        info["requests_reset_at"] = free_quota_reset().isoformat()
        info["members"] = [
            {"id": m.id, "name": m.name, "title": m.title, "prefix": m.claim_prefix, "objective": m.objective}
            for m in COUNCIL_MEMBERS
        ]
        return jsonable(info)

    @app.middleware("http")
    async def always_fresh_page(request, call_next):
        # The page is small and local: make browsers check for a newer version every time,
        # so an upgraded app never runs with a stale cached script or stylesheet.
        response = await call_next(request)
        if request.url.path == "/" or request.url.path.startswith("/static/"):
            response.headers["Cache-Control"] = "no-cache"
        return response

    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html")

    return app


def _free_port(host: str, start: int) -> int:
    import socket

    for port in range(start, start + 20):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            if sock.connect_ex((host, port)) != 0:
                return port
    raise SystemExit(f"No free port between {start} and {start + 19}; pass --port.")


def main(argv: Optional[list[str]] = None) -> int:  # pragma: no cover - thin launcher
    import argparse
    import webbrowser

    import uvicorn

    p = argparse.ArgumentParser(prog="ai-council", description="Open the AI Council in your browser.")
    p.add_argument("--port", type=int, default=8000, help="Port to serve on (the next free one is used if taken).")
    p.add_argument("--host", default="127.0.0.1", help="Interface to listen on. Keep the default unless you know why.")
    p.add_argument("--no-browser", action="store_true", help="Do not open a browser window.")
    p.add_argument("--data-dir", type=Path, help="Where sessions and evaluations are kept (default ~/.ai-council).")
    args = p.parse_args(argv)
    if args.host not in ("127.0.0.1", "localhost"):
        print("Warning: anyone who can reach this address can use your API keys through the page.")

    port = _free_port(args.host, args.port)
    url = f"http://{'127.0.0.1' if args.host == '0.0.0.0' else args.host}:{port}"
    print(f"AI Council is running at {url}  (press Ctrl+C to stop)")
    if not args.no_browser:
        threading.Timer(1.2, lambda: webbrowser.open(url)).start()
    uvicorn.run(create_app(args.data_dir), host=args.host, port=port, log_level="warning")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
