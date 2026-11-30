"""Gemini via the Google GenAI SDK (``google-genai``)."""

from __future__ import annotations

import logging
import re
import time
from typing import Any, Optional

from pydantic import BaseModel, ValidationError

from ..schemas import Finding, LLMCall, Source
from .base import CouncilLLMError, LLMResult, RateLimiter, ResearchResult, T, estimate_cost, inline_json_schema

log = logging.getLogger("ai_council")

DEFAULT_GEMINI_MODEL = "gemini-4-hydrogen"

# Council effort levels -> Gemini thinking levels.
THINKING_LEVELS = {"low": "LOW", "medium": "MEDIUM", "high": "HIGH", "xhigh": "XHIGH", "max": "XHIGH"}

# Finish reasons that mean the model declined or was stopped by a content filter.
BLOCKED_FINISH_REASONS = {"SAFETY", "RECITATION", "BLOCKLIST", "PROHIBITED_CONTENT", "SPII", "MODEL_ARMOR"}

# Transient server errors are retried by the SDK. 429s are handled here instead, because the
# SDK's short backoff ignores the delay the server asks for and burns quota retrying early.
SDK_RETRY_STATUS_CODES = [408, 500, 502, 503, 504]
RATE_LIMIT_ATTEMPTS = 6
# Research is optional, so a rate-limited search gets one retry rather than several minutes of them.
RESEARCH_ATTEMPTS = 2
# A call with no answer after this long fails instead of hanging the whole run.
REQUEST_TIMEOUT_S = 180
MAX_RATE_LIMIT_WAIT_S = 120.0


class GeminiLLM:
    """Gemini with JSON-schema structured output.

    The Pydantic schema is sent as ``response_json_schema`` with ``$ref``s inlined, and the
    reply is validated against the same model on return. Council effort maps to Gemini's
    ``thinking_level``; if a model rejects thinking configuration, the client drops it for
    the rest of the run instead of failing.

    Rate limits: on a 429 the call waits as long as the server asks and retries, unless the
    daily quota is exhausted. ``requests_per_minute`` paces calls up front so that parallel
    members stay under a known quota (the free tier allows a handful per minute).
    """

    def __init__(
        self,
        model: str = DEFAULT_GEMINI_MODEL,
        *,
        max_output_tokens: int = 16000,
        api_key: Optional[str] = None,
        requests_per_minute: Optional[int] = None,
        client=None,
    ) -> None:
        if client is None:
            from google import genai
            from google.genai import types

            client = genai.Client(
                api_key=api_key,
                http_options=types.HttpOptions(
                    timeout=REQUEST_TIMEOUT_S * 1000,  # milliseconds
                    retry_options=types.HttpRetryOptions(attempts=5, http_status_codes=SDK_RETRY_STATUS_CODES),
                ),
            )
        self._client = client
        self.model = model
        self.max_output_tokens = max_output_tokens
        self._send_thinking = True
        self._limiter = RateLimiter(requests_per_minute) if requests_per_minute else None

    def list_models(self) -> list[str]:
        """Model ids this API key can call for text generation."""
        names = []
        for m in self._client.models.list():
            if "generateContent" in (m.supported_actions or []):
                names.append(m.name.removeprefix("models/"))
        return sorted(names)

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
        config = {
            "system_instruction": system,
            "response_mime_type": "application/json",
            "response_json_schema": inline_json_schema(schema),
            "max_output_tokens": self.max_output_tokens,
        }
        start = time.perf_counter()
        response = self._call(where, prompt, config, effort)
        latency = time.perf_counter() - start
        self._check_response(where, response)
        try:
            parsed = schema.model_validate_json(response.text or "")
        except ValidationError as e:
            raise CouncilLLMError(f"{where}: response did not match {schema.__name__}: {e}") from e
        return LLMResult(output=parsed, call=self._telemetry(response, node, agent_id, latency))

    def research(self, *, system: str, prompt: str, effort: str, node: str) -> ResearchResult:
        """Answer with Google Search grounding; each grounded sentence becomes a finding."""
        where = node
        config = {
            "system_instruction": system,
            "tools": [{"google_search": {}}],
            "max_output_tokens": self.max_output_tokens,
        }
        start = time.perf_counter()
        response = self._call(where, prompt, config, effort, attempts=RESEARCH_ATTEMPTS)
        latency = time.perf_counter() - start
        self._check_response(where, response)
        findings = findings_from_grounding(getattr(response.candidates[0], "grounding_metadata", None))
        return ResearchResult(findings=findings, call=self._telemetry(response, node, None, latency))

    def _check_response(self, where: str, response) -> None:
        feedback = getattr(response, "prompt_feedback", None)
        if feedback is not None and getattr(feedback, "block_reason", None):
            raise CouncilLLMError(f"{where}: prompt blocked ({_enum_name(feedback.block_reason)}).")
        candidates = response.candidates or []
        if not candidates:
            raise CouncilLLMError(f"{where}: model returned no candidates.")
        finish = _enum_name(candidates[0].finish_reason)
        if finish in BLOCKED_FINISH_REASONS:
            raise CouncilLLMError(f"{where}: model declined (finish_reason={finish}).")
        if finish == "MAX_TOKENS":
            raise CouncilLLMError(
                f"{where}: output hit max_output_tokens={self.max_output_tokens} before completing."
            )

    def _telemetry(self, response, node: str, agent_id: Optional[str], latency: float) -> LLMCall:
        usage = response.usage_metadata
        prompt_tokens = getattr(usage, "prompt_token_count", None) or 0
        cached = getattr(usage, "cached_content_token_count", None) or 0
        output_tokens = (getattr(usage, "candidates_token_count", None) or 0) + (
            getattr(usage, "thoughts_token_count", None) or 0
        )
        input_tokens = max(prompt_tokens - cached, 0)  # prompt_token_count includes cached tokens
        served_by = getattr(response, "model_version", None) or self.model
        return LLMCall(
            node=node,
            agent_id=agent_id,
            model=served_by,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cache_read_input_tokens=cached,
            latency_s=round(latency, 3),
            cost_usd=round(estimate_cost(served_by, input_tokens, output_tokens, cached), 6),
            request_id=getattr(response, "response_id", None),
        )

    def _call(
        self, where: str, prompt: str, base_config: dict[str, Any], effort: str, attempts: int = RATE_LIMIT_ATTEMPTS
    ):
        from google.genai import errors

        def config() -> dict[str, Any]:
            cfg = dict(base_config)
            if self._send_thinking:
                cfg["thinking_config"] = {"thinking_level": THINKING_LEVELS.get(effort, "MEDIUM")}
            return cfg

        for attempt in range(1, attempts + 1):
            if self._limiter is not None:
                waited = self._limiter.acquire()
                if waited > 1:
                    log.info("%s: waited %.0fs for a request slot (--rpm)", where, waited)
            try:
                return self._client.models.generate_content(model=self.model, contents=prompt, config=config())
            except errors.ClientError as e:
                if e.code == 400 and self._send_thinking and "thinking" in str(e).lower():
                    self._send_thinking = False  # this model does not accept thinking_level
                    continue
                if e.code == 429 and attempt < attempts and not _quota_exhausted(e):
                    delay = _retry_delay(e, attempt)
                    log.info("%s: rate-limited by Gemini, retrying in %.0fs (attempt %d)", where, delay, attempt)
                    time.sleep(delay)
                    continue
                raise _api_error(where, e) from e
            except errors.APIError as e:
                raise _api_error(where, e) from e
            except Exception as e:  # transport errors from httpx/httpx2, e.g. a timed-out request
                if "timeout" in type(e).__name__.lower():
                    raise CouncilLLMError(
                        f"{where}: Gemini did not answer within {REQUEST_TIMEOUT_S}s. The API may be overloaded "
                        "or throttling this key; try again later or with another --model."
                    ) from e
                raise
        raise CouncilLLMError(f"{where}: gave up after {attempts} attempts.")


def findings_from_grounding(metadata) -> list[Finding]:
    """Turn Gemini grounding metadata into findings: each supported text segment, with its pages."""
    if metadata is None:
        return []
    chunks = metadata.grounding_chunks or []
    by_statement: dict[str, list[Source]] = {}
    for support in metadata.grounding_supports or []:
        text = (getattr(support.segment, "text", None) or "").strip()
        if not text:
            continue
        sources = by_statement.setdefault(text, [])
        for i in support.grounding_chunk_indices or []:
            web = getattr(chunks[i], "web", None) if 0 <= i < len(chunks) else None
            if web is None or not web.uri:
                continue
            source = Source(title=web.title or web.domain or web.uri, url=web.uri)
            if source not in sources:
                sources.append(source)
    return [Finding(statement=text, sources=srcs) for text, srcs in by_statement.items() if srcs]


def _api_error(where: str, e: Any) -> CouncilLLMError:
    hint = ""
    exhausted = e.code == 429 and _quota_exhausted(e)
    if e.code == 404:
        hint = " Run `ai-council --list-models` to see the model ids your key can use."
    elif e.code in (400, 401, 403) and "key" in str(e).lower():
        hint = " Check that GEMINI_API_KEY holds your real key."
    elif exhausted:
        hint = (
            " The quota for this model is used up until it resets: try another model with --model "
            "(each has its own free-tier quota), or enable billing."
        )
    elif e.code == 429:
        hint = " Pace requests with --rpm (the free tier allows about 5 per minute per model)."
    return CouncilLLMError(f"{where}: Gemini API error {e.code}: {e.message}{hint}", quota_exhausted=exhausted)


def _quota_exhausted(e: Any) -> bool:
    """A 429 that waiting a minute will not fix: a daily quota, or a server-requested wait that long."""
    text = str(getattr(e, "details", "") or e).lower()
    if "per day" in text or "perday" in text:
        return True
    requested = _server_retry_delay(e)
    return requested is not None and requested > MAX_RATE_LIMIT_WAIT_S


def _retry_delay(e: Any, attempt: int) -> float:
    """Seconds to wait before retrying a 429: the server's requested delay if given, else backoff."""
    requested = _server_retry_delay(e)
    delay = requested if requested is not None else 5.0 * 2 ** (attempt - 1)
    return min(delay + 1.0, MAX_RATE_LIMIT_WAIT_S)


def _server_retry_delay(e: Any) -> Optional[float]:
    details = getattr(e, "details", None)
    if isinstance(details, dict):
        for item in details.get("error", {}).get("details", []) or []:
            if isinstance(item, dict) and str(item.get("@type", "")).endswith("RetryInfo"):
                seconds = _parse_duration(str(item.get("retryDelay", "")))
                if seconds is not None:
                    return seconds
    match = re.search(r"retry in ((?:[\d.]+\s*[hms]\s*)+)", str(getattr(e, "message", "") or ""))
    return _parse_duration(match.group(1)) if match else None


def _parse_duration(text: str) -> Optional[float]:
    """'41918s', '12.5s', '1m30s' or '11h38.7s' -> seconds."""
    parts = re.findall(r"([\d.]+)\s*([hms])", text)
    if not parts:
        return None
    unit = {"h": 3600.0, "m": 60.0, "s": 1.0}
    return sum(float(value) * unit[u] for value, u in parts)


def _enum_name(value: Any) -> str:
    return str(getattr(value, "name", None) or getattr(value, "value", None) or value or "")
