"""FastAPI server for the AI Council interface.

    ai-council-web            # http://127.0.0.1:8000

Endpoints
    GET  /api/status                  providers with keys, default model, free requests left, roster
    POST /api/runs                    start a live council run (one at a time: free quotas are small)
    GET  /api/runs/{id}/events        server-sent events for a live run (replays from the start)
    GET  /api/saved                   saved runs that can be replayed
    GET  /api/saved/{name}/events     server-sent events re-enacting a saved run (no model calls)
    GET  /api/evals                   evaluations under runs/eval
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
from ..config import CouncilConfig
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
NAME = re.compile(r"^[A-Za-z0-9_.-]{1,80}$")


class RunRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    context: Optional[str] = Field(default=None, max_length=8000)
    rounds: int = Field(default=1, ge=0, le=3)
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


LLMFactory = Callable[[], tuple[LLMClient, Optional[LLMClient]]]


def default_llms() -> tuple[LLMClient, Optional[LLMClient]]:
    """Council model from the environment, plus Gemini for research when the council runs elsewhere."""
    provider = detect_provider()
    llm = create_llm(provider)
    research = None
    if provider != "gemini" and (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")):
        research = GeminiLLM(DEFAULT_GEMINI_MODEL, requests_per_minute=5)
    return llm, research


def create_app(runs_dir: Path = Path("runs"), llm_factory: LLMFactory = default_llms, replay_speed: float = 1.0) -> FastAPI:
    app = FastAPI(title="AI Council")
    runs: dict[str, LiveRun] = {}
    lock = threading.Lock()
    active: dict[str, Optional[str]] = {"id": None}
    saved_dir = runs_dir / "web"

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
            llm, research_llm = llm_factory()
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
        for folder in (runs_dir, saved_dir):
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
                "question": r.question,
                "verdict": r.verdict.label.value,
                "rounds": r.debate.rounds,
                "models": sorted({c.model for c in r.calls}),
                "modified": path.stat().st_mtime,
            })
        return sorted(items, key=lambda i: -i["modified"])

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

    eval_root = runs_dir / "eval"

    @app.get("/api/evals")
    def list_evals() -> list[str]:
        if not eval_root.is_dir():
            return []
        return sorted(p.name for p in eval_root.iterdir() if (p / "outputs.jsonl").exists())

    @app.get("/api/evals/{name}")
    def get_eval(name: str) -> dict:
        if not NAME.match(name) or not (eval_root / name / "outputs.jsonl").exists():
            raise HTTPException(404, "No such evaluation.")
        store = EvalStore(eval_root / name)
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
        keys = {
            "openrouter": bool(os.environ.get("OPENROUTER_API_KEY")),
            "gemini": bool(os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")),
            "anthropic": bool(os.environ.get("ANTHROPIC_API_KEY")),
        }
        info: dict = {"keys": keys, "busy": active["id"] is not None, "provider": None, "model": None, "free_requests_left": None}
        try:
            llm, research = llm_factory()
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

    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html")

    return app


def main() -> None:  # pragma: no cover - thin launcher
    import argparse

    import uvicorn

    p = argparse.ArgumentParser(prog="ai-council-web", description="Serve the AI Council interface.")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--runs-dir", type=Path, default=Path("runs"))
    args = p.parse_args()
    uvicorn.run(create_app(args.runs_dir), host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":  # pragma: no cover
    main()
