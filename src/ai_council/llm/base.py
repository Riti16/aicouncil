"""Provider-neutral LLM interface.

Agents depend on the small ``LLMClient`` protocol, not on a vendor SDK, so the graph runs
unchanged against Gemini, Claude, or a scripted fake in tests. Every call returns its
telemetry (tokens, latency, estimated cost) alongside the parsed output, which the
evaluation layer uses to compare the council's cost with a single-agent baseline.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Generic, Optional, Protocol, TypeVar

from pydantic import BaseModel

from ..schemas import Finding, LLMCall

T = TypeVar("T", bound=BaseModel)

# USD per million tokens (input, output), as published by each provider on 2026-11-30.
# Used for cost estimates only; unknown models are reported as $0.
PRICING: dict[str, tuple[float, float]] = {
    # Anthropic
    "claude-fable-5-2": (8.00, 40.00),
    "claude-opus-5-5": (4.00, 20.00),
    "claude-opus-5": (5.00, 25.00),
    "claude-opus-4-8": (5.00, 25.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-sonnet-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
    # Google (paid tier; thinking tokens bill as output)
    "gemini-4-carbon": (4.00, 20.00),  # $2 / $10 until 2026-11-30
    "gemini-4-argon": (4.00, 20.00),  # $2 / $10 until 2026-11-30
    "gemini-4-neon": (3.00, 15.00),
    "gemini-4-hydrogen": (1.50, 7.50),
    "gemini-3.8-flash": (0.75, 3.75),
    "gemini-3.6-flash": (0.75, 3.75),
    "gemini-3.5-flash-lite": (0.30, 2.50),
}
CACHE_READ_MULTIPLIER = 0.1


class CouncilLLMError(RuntimeError):
    """A model call produced no usable output (API error, refusal, truncation, invalid JSON).

    ``quota_exhausted`` marks errors that retrying soon will not fix, so callers can stop
    the run instead of carrying on into calls that are bound to fail too.
    """

    def __init__(self, message: str, *, quota_exhausted: bool = False) -> None:
        super().__init__(message)
        self.quota_exhausted = quota_exhausted


@dataclass
class LLMResult(Generic[T]):
    output: T
    call: LLMCall


@dataclass
class ResearchResult:
    findings: list[Finding]
    call: LLMCall


class SupportsResearch(Protocol):
    """Optional capability: answer a prompt with live web search and return sourced findings."""

    def research(self, *, system: str, prompt: str, effort: str, node: str) -> ResearchResult: ...


class LLMClient(Protocol):
    model: str

    def generate(
        self,
        *,
        system: str,
        prompt: str,
        schema: type[T],
        effort: str,
        node: str,
        agent_id: Optional[str] = None,
    ) -> LLMResult[T]: ...


class RateLimiter:
    """Allows at most ``per_minute`` call starts in any rolling 60-second window.

    Shared by every thread that uses one client, so parallel council members queue for
    slots instead of tripping a provider's requests-per-minute quota.
    """

    def __init__(self, per_minute: int, window_s: float = 60.0) -> None:
        if per_minute < 1:
            raise ValueError("per_minute must be at least 1")
        self.window_s = window_s
        self._starts: deque[float] = deque(maxlen=per_minute)  # reserved start times, oldest first
        self._lock = threading.Lock()

    def acquire(self) -> float:
        """Block until a slot is free; returns how long the caller waited."""
        with self._lock:
            now = time.monotonic()
            start = now
            if len(self._starts) == self._starts.maxlen:
                start = max(now, self._starts[0] + self.window_s)
            self._starts.append(start)
        wait = start - now
        if wait > 0:
            time.sleep(wait)
        return wait


def estimate_cost(model: str, input_tokens: int, output_tokens: int, cache_read_tokens: int = 0) -> float:
    in_price, out_price = PRICING.get(model, (0.0, 0.0))
    return (
        input_tokens * in_price
        + cache_read_tokens * in_price * CACHE_READ_MULTIPLIER
        + output_tokens * out_price
    ) / 1_000_000


def inline_json_schema(model: type[BaseModel]) -> dict:
    """Pydantic's JSON schema with every ``$ref`` replaced by its definition."""
    schema = model.model_json_schema()
    defs = schema.pop("$defs", {})

    def resolve(node: Any) -> Any:
        if isinstance(node, dict):
            if "$ref" in node:
                target = resolve(defs[node["$ref"].rsplit("/", 1)[-1]])
                return {**target, **{k: resolve(v) for k, v in node.items() if k != "$ref"}}
            return {k: resolve(v) for k, v in node.items()}
        if isinstance(node, list):
            return [resolve(v) for v in node]
        return node

    return resolve(schema)
