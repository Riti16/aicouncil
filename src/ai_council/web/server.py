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
from ..eval.report import summarize
from ..eval.runner import EvalStore
from ..eval.scenarios import load_scenarios
from ..llm import (
    DEFAULT_GEMINI_MODEL,
    CouncilLLMError,
    GeminiLLM,
    LLMClient,
    OpenRouterLLM,
    create_llm,
    detect_provider,
    is_free_model,
)
from .events import done_event, jsonable, replay_events, update_events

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
) -> FastAPI:
    app = FastAPI(title="AI Council")
    runs_dir = Path(runs_dir) if runs_dir is not None else data_dir()
    runs: dict[str, LiveRun] = {}
    lock = threading.Lock()
    active: dict[str, Optional[str]] = {"id": None}
    saved_dir = runs_dir / "sessions"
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

    def execute(run: LiveRun, req: RunRequest, llm: LLMClient, research_llm: Optional[LLMClient]) -> None:
        handler = _RunLogHandler(lambda msg: push(run, {"type": "log", "message": msg}))
        logger = logging.getLogger("ai_council")
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        try:
            config = CouncilConfig(max_rounds=req.rounds, research=req.research)
            result = run_council(
                req.question,
                context=req.context,
                llm=llm,
                config=config,
                research_llm=research_llm if req.research else None,
                on_update=lambda node, update: [push(run, e) for e in update_events(node, update)],
            )
            saved_dir.mkdir(parents=True, exist_ok=True)
            name = f"web-{time.strftime('%Y%m%d-%H%M%S')}-{run.id[:6]}"
            (saved_dir / f"{name}.json").write_text(result.model_dump_json(indent=2))
            push(run, done_event(result, saved_as=name))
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
            needed = estimate_calls(CouncilConfig(max_rounds=req.rounds), research=False)
            left = llm.free_requests_remaining()
            if left is not None and left < needed:
                raise HTTPException(
                    429, f"Only {left} free OpenRouter requests left today and this session needs up to {needed}. "
                    "Try 0 debate rounds, replay a saved session, or come back after the daily reset."
                )
        run = LiveRun(id=uuid.uuid4().hex)
        run.events.append({
            "type": "started",
            "question": req.question,
            "context": req.context,
            "models": [getattr(llm, "model", "?")],
            "rounds": req.rounds,
        })
        with lock:
            if active["id"] is not None:
                raise HTTPException(409, "A council session is already running.")
            runs[run.id] = run
            active["id"] = run.id
        threading.Thread(target=execute, args=(run, req, llm, research_llm), daemon=True).start()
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

        async def stream():
            for pause, event in replay_events(result, name):
                if pause and pace:
                    await asyncio.sleep(pause * pace)
                yield f"data: {json.dumps(event)}\n\n"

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
            row = {"id": sid, "question": s.question if s else sid, "traps": [t.kind.value for t in s.traps] if s else [], "arms": {}}
            for g in grades:
                if g.scenario_id == sid and g.repeat == 0:
                    row["arms"][g.arm] = {
                        "risk_recall": g.risk_recall,
                        "trap_detected": g.trap_detected,
                        "reasoning_quality": g.reasoning_quality,
                        "decision_usefulness": g.decision_usefulness,
                        "label": next((r.decision.label.value for r in outputs if r.key == g.key and r.decision), None),
                    }
            rows.append(row)
        return {"name": name, "summary": summary, "scenarios": rows}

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
            if isinstance(llm, OpenRouterLLM) and is_free_model(llm.model):
                info["free_requests_left"] = llm.free_requests_remaining()
        except CouncilLLMError:
            pass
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
