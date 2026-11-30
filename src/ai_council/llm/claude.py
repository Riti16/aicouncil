"""Claude via the Anthropic SDK."""

from __future__ import annotations

import time
from typing import Optional

from ..schemas import LLMCall
from .base import CouncilLLMError, LLMResult, T, estimate_cost

DEFAULT_CLAUDE_MODEL = "claude-opus-5-5"


class AnthropicLLM:
    """Claude with structured outputs.

    Uses ``beta.messages.parse`` so the response is validated against the Pydantic schema,
    and opts into server-side refusal fallbacks so a safety decline on the primary model is
    retried on a fallback model within the same call rather than failing the council run.
    """

    FALLBACK_BETA = "server-side-fallback-2026-07-01"

    def __init__(
        self,
        model: str = DEFAULT_CLAUDE_MODEL,
        *,
        max_tokens: int = 16000,
        use_fallbacks: bool = True,
        client=None,
    ) -> None:
        if client is None:
            import anthropic

            client = anthropic.Anthropic()
        self._client = client
        self.model = model
        self.max_tokens = max_tokens
        self.use_fallbacks = use_fallbacks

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
        import anthropic

        extra = {"betas": [self.FALLBACK_BETA], "fallbacks": "default"} if self.use_fallbacks else {}
        where = f"{node}" + (f"/{agent_id}" if agent_id else "")
        start = time.perf_counter()
        try:
            response = self._client.beta.messages.parse(
                model=self.model,
                max_tokens=self.max_tokens,
                system=system,
                messages=[{"role": "user", "content": prompt}],
                output_format=schema,
                output_config={"effort": effort},
                **extra,
            )
        except anthropic.APIStatusError as e:
            raise CouncilLLMError(f"{where}: Anthropic API error {e.status_code}: {e.message}") from e
        except anthropic.APIConnectionError as e:
            raise CouncilLLMError(f"{where}: could not reach the Anthropic API ({e}).") from e
        latency = time.perf_counter() - start

        if response.stop_reason == "refusal":
            details = getattr(response, "stop_details", None)
            category = getattr(details, "category", None) if details else None
            raise CouncilLLMError(f"{where}: model declined (category={category}).")
        if response.stop_reason == "max_tokens":
            raise CouncilLLMError(f"{where}: output hit max_tokens={self.max_tokens} before completing.")
        parsed = response.parsed_output
        if parsed is None:
            raise CouncilLLMError(f"{where}: response did not contain a parsable {schema.__name__}.")

        usage = response.usage
        served_by = response.model or self.model
        input_tokens = usage.input_tokens or 0
        output_tokens = usage.output_tokens or 0
        cache_read = getattr(usage, "cache_read_input_tokens", 0) or 0
        call = LLMCall(
            node=node,
            agent_id=agent_id,
            model=served_by,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cache_read_input_tokens=cache_read,
            latency_s=round(latency, 3),
            cost_usd=round(estimate_cost(served_by, input_tokens, output_tokens, cache_read), 6),
            request_id=getattr(response, "_request_id", None),
        )
        return LLMResult(output=parsed, call=call)
