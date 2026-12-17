"""Claude through the Claude Code command line (``claude -p``), on your own Claude subscription.

No API key and no API billing: each call is one non-interactive Claude Code turn with every
tool, setting file, MCP server and slash command switched off, the role's prompt as the whole
system prompt, and the role's schema as the required output. Sign the CLI in once with
``claude auth login``. For running the council on your own machine with your own account.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Callable, Optional, Sequence

from pydantic import ValidationError

from ..schemas import LLMCall
from .base import CouncilLLMError, LLMResult, T, inline_json_schema
from .openrouter import JSON_INSTRUCTION, extract_json, strict_schema

log = logging.getLogger(__name__)

DEFAULT_CLAUDE_CODE_MODEL = "claude-sonnet-5-5"  # the CLI's "sonnet" alias can lag behind
CALL_TIMEOUT_S = 600
EFFORTS = ("low", "medium", "high", "xhigh", "max")
GAVE_UP_ON_SCHEMA = "error_max_structured_output_retries"

# Variables that would route a child CLI through a parent Claude Code session or an API key
# instead of the user's own subscription login.
_DROP_ENV_PREFIXES = ("CLAUDE_CODE_", "CLAUDE_AGENT_SDK_")
_DROP_ENV = {"CLAUDECODE", "CLAUDE_PID", "CLAUDE_EFFORT", "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_BASE_URL"}

Runner = Callable[[Sequence[str], str, dict, str, float], "subprocess.CompletedProcess[str]"]


def _run(args: Sequence[str], stdin: str, env: dict, cwd: str, timeout: float) -> "subprocess.CompletedProcess[str]":
    return subprocess.run(list(args), input=stdin, capture_output=True, text=True, env=env, cwd=cwd, timeout=timeout)


def find_claude() -> str:
    """The claude command: on PATH, or where its installer puts it (often not on PATH)."""
    found = shutil.which("claude")
    if found:
        return found
    for path in (Path.home() / ".local" / "bin" / "claude", Path.home() / ".claude" / "local" / "claude"):
        if path.exists():
            return str(path)
    return "claude"


def clean_env(env: Optional[dict] = None) -> dict:
    env = dict(os.environ if env is None else env)
    return {k: v for k, v in env.items() if k not in _DROP_ENV and not k.startswith(_DROP_ENV_PREFIXES)}


class ClaudeCodeLLM:
    """A council role played by Claude (Sonnet by default) via ``claude -p``."""

    def __init__(
        self,
        model: str = DEFAULT_CLAUDE_CODE_MODEL,
        *,
        binary: Optional[str] = None,
        timeout_s: float = CALL_TIMEOUT_S,
        runner: Optional[Runner] = None,
    ) -> None:
        self.model = model
        self.binary = binary or find_claude()
        self.timeout_s = timeout_s
        self._run = runner or _run
        self._cwd = tempfile.mkdtemp(prefix="ai-council-claude-")  # no project files or memory to pick up

    def with_model(self, model: str) -> "ClaudeCodeLLM":
        return self if model == self.model else ClaudeCodeLLM(model, binary=self.binary, timeout_s=self.timeout_s, runner=self._run)

    def command(self, *, system: str, schema: Optional[dict], effort: str) -> list[str]:
        """``schema`` None asks for plain text (the JSON fallback)."""
        args = [
            self.binary, "-p",
            "--model", self.model,
            "--output-format", "json",
            "--system-prompt", system,
            "--tools", "",
            "--strict-mcp-config",
            "--setting-sources", "",
            "--disable-slash-commands",
            "--no-session-persistence",
        ]
        if schema is not None:
            args += ["--json-schema", json.dumps(schema)]
        if effort in EFFORTS:
            args += ["--effort", effort]
        return args

    def generate(
        self,
        *,
        system: str,
        prompt: str,
        schema: type[T],
        effort: str,
        node: str,
        agent_id: Optional[str] = None,
    ) -> LLMResult[T]:
        where = f"{node}" + (f"/{agent_id}" if agent_id else "")
        json_schema = strict_schema(inline_json_schema(schema))
        replies = [self._call(where, self.command(system=system, schema=json_schema, effort=effort), prompt)]
        if replies[0].get("subtype") == GAVE_UP_ON_SCHEMA:
            # Claude sometimes submits an empty object several times in a row and Claude Code gives
            # up. Asking once more for plain JSON, checked here, has fixed it.
            log.warning("%s: Claude kept submitting an empty reply; asking once more for plain JSON", where)
            ask = prompt + JSON_INSTRUCTION.format(schema=json.dumps(json_schema))
            replies.append(self._call(where, self.command(system=system, schema=None, effort=effort), ask))
        reply = replies[-1]
        if reply.get("subtype") == GAVE_UP_ON_SCHEMA:
            raise CouncilLLMError(f"{where}: Claude Code failed: {reply.get('subtype')}")

        output = reply.get("structured_output")
        text = str(reply.get("result") or "")
        try:
            parsed = schema.model_validate(output) if isinstance(output, dict) else schema.model_validate_json(extract_json(text))
        except (ValidationError, ValueError) as e:
            raise CouncilLLMError(f"{where}: Claude's reply did not match {schema.__name__}: {str(e)[:300]}") from e

        total = lambda key: sum(int((r.get("usage") or {}).get(key) or 0) for r in replies)
        models = list((reply.get("modelUsage") or {}).keys())
        call = LLMCall(
            node=node,
            agent_id=agent_id,
            model=models[0] if len(models) == 1 else self.model,
            input_tokens=total("input_tokens") + total("cache_creation_input_tokens"),
            output_tokens=total("output_tokens"),
            cache_read_input_tokens=total("cache_read_input_tokens"),
            latency_s=round(sum(r["_latency"] for r in replies), 3),
            cost_usd=0.0,  # covered by the subscription
            request_id=reply.get("session_id"),
        )
        return LLMResult(output=parsed, call=call)

    def _call(self, where: str, args: list[str], prompt: str) -> dict:
        """One ``claude -p`` run, as its JSON result. Errors are raised, except Claude Code giving
        up on the schema, which is returned so the caller can fall back to plain JSON."""
        start = time.perf_counter()
        try:
            proc = self._run(args, prompt, clean_env(), self._cwd, self.timeout_s)
        except FileNotFoundError as e:
            raise CouncilLLMError(f"{where}: the claude command was not found ({e}). Install Claude Code first.") from e
        except subprocess.TimeoutExpired as e:
            raise CouncilLLMError(f"{where}: Claude did not finish within {self.timeout_s:.0f}s.") from e
        try:
            reply = json.loads(proc.stdout or "{}")
        except json.JSONDecodeError:
            reply = {}
        if not isinstance(reply, dict):
            reply = {}
        reply["_latency"] = time.perf_counter() - start
        if reply.get("subtype") == GAVE_UP_ON_SCHEMA:
            return reply
        if proc.returncode != 0 or reply.get("is_error") or len(reply) == 1:
            detail = (str(reply.get("result") or "") or proc.stderr or proc.stdout or "no output").strip()[:400]
            low = detail.lower()
            if "not logged in" in low or "/login" in low or "authentication" in low:
                raise CouncilLLMError(f"{where}: Claude Code is not signed in. Run `claude auth login` first. ({detail})", quota_exhausted=True)
            limit = "usage limit" in low or "limit reached" in low or "hit your limit" in low
            raise CouncilLLMError(f"{where}: Claude Code failed: {detail}", quota_exhausted=limit)
        return reply
