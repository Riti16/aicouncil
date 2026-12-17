"""OpenRouter via its OpenAI-compatible HTTP API, aimed at the free (``:free``) models.

Free models differ a lot in what they support, so the adapter reads each model's
capabilities from OpenRouter's public model list and picks the strongest way to get
schema-valid JSON:

1. ``structured_outputs`` supported: send a strict JSON schema and route only to
   providers that honour it (``provider.require_parameters``).
2. otherwise ``response_format`` supported: ask for a JSON object and put the schema in
   the prompt.
3. otherwise: schema in the prompt only.

Every reply is validated against the Pydantic schema. If it does not validate, the model
gets one chance to repair it, with the validation error quoted back.

No identifying headers (app name, referrer) are sent.
"""

from __future__ import annotations

import copy
import json
import logging
import math
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from typing import Any, Iterable, Optional

import httpx
from pydantic import ValidationError

from ..schemas import LLMCall
from .base import CouncilLLMError, LLMResult, RateLimiter, T, estimate_cost, inline_json_schema

log = logging.getLogger("ai_council")

API_BASE = "https://openrouter.ai/api/v1"
DEFAULT_OPENROUTER_MODEL = "nvidia/nemotron-3.5-super-vl:free"

# OpenRouter's limit for free models: 20 requests per minute (and 50 or 1000 per day).
FREE_REQUESTS_PER_MINUTE = 20
REQUEST_TIMEOUT_S = 180  # longest silence allowed while waiting for a reply
# Longest a whole request may take. OpenRouter keeps a slow request's connection alive by
# sending blank padding, so the silence timeout alone can wait forever on a stuck model.
REQUEST_DEADLINE_S = 360
ATTEMPTS = 5
MAX_RATE_LIMIT_WAIT_S = 120.0

# Council effort -> OpenRouter's unified reasoning effort.
REASONING_EFFORT = {"low": "low", "medium": "medium", "high": "high", "xhigh": "high", "max": "high"}

JSON_INSTRUCTION = (
    "\n\nReply with one JSON object that conforms to this JSON Schema, and nothing else "
    "(no prose, no code fences):\n{schema}"
)
REPAIR_INSTRUCTION = (
    "That reply did not conform to the required JSON Schema:\n{error}\n\n"
    "Reply again with only the corrected JSON object."
)


def is_free_model(model_id: str) -> bool:
    return model_id.endswith(":free") or model_id == "openrouter/free"


def free_quota_reset(now: Optional[datetime] = None) -> datetime:
    """When OpenRouter's daily free-request counter resets: the next midnight UTC."""
    now = now or datetime.now(timezone.utc)
    return (now + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)


def until_reset(now: Optional[datetime] = None) -> str:
    """How long until the free requests reset, e.g. "6 h 12 min"."""
    now = now or datetime.now(timezone.utc)
    minutes = max(1, math.ceil((free_quota_reset(now) - now).total_seconds() / 60))
    hours, minutes = divmod(minutes, 60)
    return f"{hours} h {minutes} min" if hours else f"{minutes} min"


class OpenRouterLLM:
    def __init__(
        self,
        model: str = DEFAULT_OPENROUTER_MODEL,
        *,
        api_key: Optional[str] = None,
        max_tokens: int = 32000,  # free models cost nothing per token; reasoning models need room
        requests_per_minute: Optional[int] = None,
        http_client: Optional[httpx.Client] = None,
    ) -> None:
        api_key = api_key or os.environ.get("OPENROUTER_API_KEY")
        if not api_key:
            raise CouncilLLMError("OPENROUTER_API_KEY is not set.")
        self.model = model
        self.max_tokens = max_tokens
        self._http = http_client or httpx.Client(timeout=REQUEST_TIMEOUT_S)
        self._headers = {"Authorization": f"Bearer {api_key}"}
        if requests_per_minute is None and is_free_model(model):
            requests_per_minute = FREE_REQUESTS_PER_MINUTE
        # Public so several clients on one key (members, Judge) can share one per-minute budget.
        self.rate_limiter = RateLimiter(requests_per_minute) if requests_per_minute else None
        self.attempts = ATTEMPTS
        self._models: Optional[list[dict]] = None
        self._up: dict[str, bool] = {}  # shared with with_model copies

    # -- model information ---------------------------------------------------

    def _model_list(self) -> list[dict]:
        if self._models is None:
            resp = self._http.get(f"{API_BASE}/models")
            if resp.status_code != 200:
                raise CouncilLLMError(f"Could not read OpenRouter's model list (HTTP {resp.status_code}).")
            self._models = resp.json().get("data", [])
        return self._models

    def _model_info(self) -> dict:
        info = next((m for m in self._model_list() if m.get("id") == self.model), None)
        if info is None:
            raise CouncilLLMError(
                f"OpenRouter has no model {self.model!r}. Run `ai-council --provider openrouter --list-models`."
            )
        return info

    def with_model(self, model: str, *, attempts: Optional[int] = None) -> "OpenRouterLLM":
        """Another model on the same key, sharing this client's connection, model list and
        per-minute request budget (OpenRouter's free limits are per account, not per model).
        ``attempts`` caps retries, e.g. for a model that has a fallback: failed attempts may
        count against the daily free requests."""
        if model == self.model and attempts in (None, self.attempts):
            return self
        if is_free_model(self.model) and not is_free_model(model):
            raise CouncilLLMError(f"{model} is not a free model; AI Council only uses free models here.")
        other = copy.copy(self)
        other.model = model
        other.attempts = attempts or self.attempts
        return other

    def pick_model(self, preferences: Iterable[str], *, avoid: Iterable[str] = ()) -> Optional[str]:
        """The first of ``preferences`` that OpenRouter lists today, skipping ``avoid``. Free
        models come and go, so this reads the public model list (no request quota used)."""
        listed = self.listed_models(preferences, avoid=avoid)
        return listed[0] if listed else None

    def listed_models(self, preferences: Iterable[str], *, avoid: Iterable[str] = ()) -> list[str]:
        """Those of ``preferences`` that OpenRouter lists today as free and that are up right
        now, in order, skipping ``avoid``."""
        try:
            listed = {m.get("id") for m in self._model_list()}
        except (CouncilLLMError, httpx.HTTPError):
            return []
        skip = set(avoid)
        wanted = [m for m in dict.fromkeys(preferences) if m in listed and m not in skip and is_free_model(m)]
        self.check_up(wanted)
        return [m for m in wanted if self._up.get(m, True)]

    def check_up(self, models: Iterable[str]) -> None:
        """Read OpenRouter's public status for each model (no key, no request quota): a model
        is down only if every provider serving it is reported down right now. Anything unclear
        counts as up. Remembered for this client and its with_model copies."""
        todo = [m for m in dict.fromkeys(models) if m not in self._up]
        if not todo:
            return
        with ThreadPoolExecutor(max_workers=len(todo)) as pool:
            for model, up in zip(todo, pool.map(self._is_up, todo)):
                self._up[model] = up
        for model in todo:
            if not self._up[model]:
                log.info("%s is down right now (OpenRouter's status page), so it is skipped", model)

    def _is_up(self, model: str) -> bool:
        try:
            resp = self._http.get(f"{API_BASE}/models/{model.replace(':', '%3A')}/endpoints")
            endpoints = ((resp.json() or {}).get("data") or {}).get("endpoints") if resp.status_code == 200 else None
        except (httpx.HTTPError, ValueError, AttributeError):
            return True
        if not endpoints:
            return True
        return not all(_endpoint_down(e) for e in endpoints)

    def list_models(self) -> list[str]:
        """Free models, those that support strict JSON-schema output first."""
        rows = []
        for m in self._model_list():
            pricing = m.get("pricing") or {}
            free = is_free_model(m.get("id", "")) or (
                str(pricing.get("prompt")) == "0" and str(pricing.get("completion")) == "0"
            )
            outputs = (m.get("architecture") or {}).get("output_modalities") or ["text"]
            if not free or outputs != ["text"]:  # skip audio/image generators
                continue
            params = set(m.get("supported_parameters") or [])
            mode = "json-schema" if "structured_outputs" in params else "json-mode" if "response_format" in params else "prompt-json"
            rows.append((mode != "json-schema", m["id"], mode))
        return [f"{model_id:55} {mode}" for _, model_id, mode in sorted(rows)]

    def check_key(self) -> tuple[bool, Optional[int]]:
        """(key accepted, free requests left today). Makes no model calls."""
        resp = self._http.get(f"{API_BASE}/key", headers=self._headers)
        if resp.status_code != 200:
            return False, None
        return True, self.free_requests_remaining()

    def free_requests_remaining(self) -> Optional[int]:
        """Free-model requests left today for this key, if OpenRouter reports it."""
        try:
            resp = self._http.get(f"{API_BASE}/key", headers=self._headers)
        except httpx.HTTPError:
            return None
        if resp.status_code != 200:
            return None
        data = resp.json().get("data", resp.json())
        counter = data.get("free_model_daily_requests") or {}
        remaining = counter.get("remaining")
        return int(remaining) if isinstance(remaining, (int, float)) else None

    # -- generation -------------------------------------------------------------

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
        info = self._model_info()
        params = set(info.get("supported_parameters") or [])
        json_schema = inline_json_schema(schema)

        body: dict[str, Any] = {"model": self.model}
        max_out = (info.get("top_provider") or {}).get("max_completion_tokens")
        body["max_tokens"] = min(self.max_tokens, max_out) if max_out else self.max_tokens
        user_prompt = prompt
        if "structured_outputs" in params:
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": schema.__name__, "strict": True, "schema": strict_schema(json_schema)},
            }
        else:
            if "response_format" in params:
                body["response_format"] = {"type": "json_object"}
            user_prompt += JSON_INSTRUCTION.format(schema=json.dumps(json_schema))
        if "reasoning" in params:
            body["reasoning"] = {"effort": REASONING_EFFORT.get(effort, "medium")}
        # Only route to providers that support every parameter sent (most importantly the schema).
        body["provider"] = {"require_parameters": True}

        messages = [{"role": "system", "content": system}, {"role": "user", "content": user_prompt}]
        start = time.perf_counter()
        data = self._post(where, {**body, "messages": messages})
        content = self._content(where, data)
        usage = [data.get("usage") or {}]
        try:
            parsed = schema.model_validate_json(extract_json(content))
        except ValidationError as e:
            log.info("%s: reply did not match %s, asking the model to repair it", where, schema.__name__)
            messages += [
                {"role": "assistant", "content": content},
                {"role": "user", "content": REPAIR_INSTRUCTION.format(error=str(e)[:2000])},
            ]
            data = self._post(where, {**body, "messages": messages})
            content = self._content(where, data)
            usage.append(data.get("usage") or {})
            try:
                parsed = schema.model_validate_json(extract_json(content))
            except ValidationError as e2:
                raise CouncilLLMError(f"{where}: reply did not match {schema.__name__} after a repair attempt: {e2}") from e2
        latency = time.perf_counter() - start

        input_tokens = sum(int(u.get("prompt_tokens") or 0) for u in usage)
        output_tokens = sum(int(u.get("completion_tokens") or 0) for u in usage)
        reported = [u.get("cost") for u in usage if isinstance(u.get("cost"), (int, float))]
        served_by = data.get("model") or self.model
        cost = sum(reported) if reported else estimate_cost(served_by, input_tokens, output_tokens)
        call = LLMCall(
            node=node,
            agent_id=agent_id,
            model=served_by,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            latency_s=round(latency, 3),
            cost_usd=round(float(cost), 6),
            request_id=data.get("id"),
        )
        return LLMResult(output=parsed, call=call)

    def _content(self, where: str, data: dict) -> str:
        choices = data.get("choices") or []
        if not choices:
            raise CouncilLLMError(f"{where}: OpenRouter returned no choices.")
        choice = choices[0]
        finish = choice.get("finish_reason")
        if finish == "length":
            raise CouncilLLMError(f"{where}: output hit the token limit before completing.")
        if finish == "content_filter":
            raise CouncilLLMError(f"{where}: model declined (content filter).")
        if choice.get("error"):
            raise CouncilLLMError(f"{where}: provider error: {choice['error'].get('message', choice['error'])}")
        content = (choice.get("message") or {}).get("content") or ""
        if not content.strip():
            raise CouncilLLMError(f"{where}: model returned an empty reply.")
        return content

    def _send(self, body: dict) -> httpx.Response:
        """POST a chat completion, giving up once the whole request takes longer than
        REQUEST_DEADLINE_S, however much keep-alive padding arrives meanwhile."""
        deadline = time.monotonic() + REQUEST_DEADLINE_S
        with self._http.stream("POST", f"{API_BASE}/chat/completions", json=body, headers=self._headers) as resp:
            chunks = []
            for chunk in resp.iter_bytes():
                chunks.append(chunk)
                if time.monotonic() > deadline:
                    raise httpx.ReadTimeout(f"no complete reply after {REQUEST_DEADLINE_S}s")
            headers = {k: v for k, v in resp.headers.items() if k.lower() not in ("content-encoding", "content-length", "transfer-encoding")}
            return httpx.Response(resp.status_code, headers=headers, content=b"".join(chunks), request=resp.request)

    def _post(self, where: str, body: dict) -> dict:
        for attempt in range(1, self.attempts + 1):
            if self.rate_limiter is not None:
                waited = self.rate_limiter.acquire()
                if waited > 1:
                    log.info("%s: waited %.0fs for a request slot", where, waited)
            try:
                resp = self._send(body)
            except httpx.TimeoutException as e:
                raise CouncilLLMError(
                    f"{where}: the model did not finish in time ({e}); the free model may be overloaded."
                ) from e
            except httpx.TransportError as e:
                if attempt < self.attempts:
                    time.sleep(_backoff(attempt))
                    continue
                raise CouncilLLMError(f"{where}: could not reach OpenRouter ({e}).") from e

            data = _json_or_empty(resp)
            error = data.get("error") if isinstance(data.get("error"), dict) else None
            status = resp.status_code if resp.status_code != 200 else _error_status(error)
            if status == 200 and not error:
                return data

            message = _error_message(error, resp.text)
            if status == 429:
                wait = _rate_limit_wait(resp)
                if _daily_limit(message) or (wait is not None and wait > MAX_RATE_LIMIT_WAIT_S):
                    raise CouncilLLMError(
                        f"{where}: the free OpenRouter requests for today are used up ({message}). "
                        f"They reset at midnight UTC, in {until_reset()}. Until then you can replay saved sessions for free.",
                        quota_exhausted=True,
                    )
                if attempt < self.attempts:
                    delay = min((wait if wait is not None else _backoff(attempt)) + 1.0, MAX_RATE_LIMIT_WAIT_S)
                    log.info("%s: rate-limited by OpenRouter, retrying in %.0fs (attempt %d)", where, delay, attempt)
                    time.sleep(delay)
                    continue
            elif status in (408, 502, 503, 504) or status >= 500:
                if attempt < self.attempts:
                    log.info("%s: OpenRouter error %d, retrying (attempt %d)", where, status, attempt)
                    time.sleep(_backoff(attempt))
                    continue
            raise CouncilLLMError(f"{where}: OpenRouter error {status}: {message}{_hint(status, message)}")
        raise CouncilLLMError(f"{where}: gave up after {self.attempts} attempts.")


def strict_schema(schema: dict) -> dict:
    """The schema as strict structured output expects it: every object closed with
    ``additionalProperties: false``. Some providers (e.g. Meta's and Google's for Muse Ember)
    refuse a strict schema without it. Free-form maps keep their own additionalProperties."""
    if isinstance(schema, list):
        return [strict_schema(v) for v in schema]
    if not isinstance(schema, dict):
        return schema
    out = {k: strict_schema(v) for k, v in schema.items()}
    if "properties" in out and "additionalProperties" not in out:
        out["additionalProperties"] = False
    return out


def _error_message(error: Optional[dict], text: str) -> str:
    """OpenRouter's error message. When it is only "Provider returned error", the provider's
    own reason is in the metadata; add it, shortened, so a failure can be told apart."""
    if not error:
        return text[:300]
    message = str(error.get("message") or text[:300])
    meta = error.get("metadata") if isinstance(error.get("metadata"), dict) else {}
    raw = meta.get("raw")
    if raw:
        if not isinstance(raw, str):
            raw = json.dumps(raw)
        provider = meta.get("provider_name")
        message += f" ({provider + ': ' if provider else ''}{' '.join(raw.split())[:240]})"
    return message


_THINKING = re.compile(r"<think(?:ing)?>.*?</think(?:ing)?>", re.DOTALL | re.IGNORECASE)


def extract_json(text: str) -> str:
    """The JSON object in a reply, tolerating code fences, a sentence around it, or a
    reasoning model's <think> block (which may itself contain braces) before it."""
    text = _THINKING.sub("", text).strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.DOTALL)
    if fenced:
        text = fenced.group(1)
    # The longest piece of the reply that parses as a JSON object.
    decoder, best, i = json.JSONDecoder(), "", text.find("{")
    while i != -1:
        try:
            obj, end = decoder.raw_decode(text, i)
        except ValueError:
            i = text.find("{", i + 1)
            continue
        if isinstance(obj, dict) and end - i > len(best):
            best = text[i:end]
        i = text.find("{", end)
    if best:
        return best
    start, end = text.find("{"), text.rfind("}")
    return text[start : end + 1] if start != -1 and end > start else text


def _endpoint_down(endpoint: dict) -> bool:
    """Recent uptime decides when OpenRouter reports it: 0 over the last 5 minutes means every
    recent request failed, and anything above 0 means it is answering (a negative status can sit
    alongside 100% uptime). With no recent uptime, a negative status means it is out of rotation."""
    recent = endpoint.get("uptime_last_5m")
    if isinstance(recent, (int, float)):
        return recent == 0
    status = endpoint.get("status")
    return isinstance(status, (int, float)) and status < 0


def _json_or_empty(resp: httpx.Response) -> dict:
    try:
        data = resp.json()
    except ValueError:
        return {}
    return data if isinstance(data, dict) else {}


def _error_status(error: Optional[dict]) -> int:
    """Status for an error object inside an HTTP 200 body (OpenRouter does this for some provider failures)."""
    if not error:
        return 200
    try:
        return int(error.get("code"))
    except (TypeError, ValueError):
        return 502


def _rate_limit_wait(resp: httpx.Response) -> Optional[float]:
    retry_after = resp.headers.get("retry-after")
    if retry_after:
        try:
            return float(retry_after)
        except ValueError:
            pass
    reset = resp.headers.get("x-ratelimit-reset")
    if reset:
        try:
            reset_s = float(reset) / (1000.0 if float(reset) > 1e11 else 1.0)  # epoch ms or s
            return max(0.0, reset_s - time.time())
        except ValueError:
            pass
    return None


def _daily_limit(message: str) -> bool:
    m = message.lower()
    return "per-day" in m or "per day" in m or "daily" in m


def _backoff(attempt: int) -> float:
    return min(2.0 * 2 ** (attempt - 1), 30.0)


def _hint(status: int, message: str) -> str:
    if status == 401:
        return " Check that OPENROUTER_API_KEY holds your real key."
    if status == 402:
        return " OpenRouter reports a negative balance; free models need the balance to be at least zero."
    if status in (400, 404) and ("model" in message.lower() or "endpoint" in message.lower()):
        return " Run `ai-council --provider openrouter --list-models` to see free models and what they support."
    return ""
