"""LLM providers. ``create_llm`` picks one from the arguments or the API keys in the environment."""

from __future__ import annotations

import os
from typing import Mapping, Optional

from .base import (
    PRICING,
    CouncilLLMError,
    FallbackLLM,
    LLMClient,
    LLMResult,
    RateLimiter,
    ResearchResult,
    SupportsResearch,
    estimate_cost,
    retry_when_busy,
)
from .claude import DEFAULT_CLAUDE_MODEL, AnthropicLLM
from .claude_code import DEFAULT_CLAUDE_CODE_MODEL, ClaudeCodeLLM
from .gemini import DEFAULT_GEMINI_MODEL, GeminiLLM
from .openrouter import DEFAULT_OPENROUTER_MODEL, OpenRouterLLM, free_quota_reset, is_free_model, until_reset

PROVIDERS = ("openrouter", "gemini", "anthropic", "claude-code")


def detect_provider(env: Mapping[str, str] = os.environ) -> str:
    """The first provider with a key set: OpenRouter, then Gemini, then Claude.

    OpenRouter comes first because its free models allow the most requests per day."""
    if env.get("OPENROUTER_API_KEY"):
        return "openrouter"
    if env.get("GEMINI_API_KEY") or env.get("GOOGLE_API_KEY"):
        return "gemini"
    if env.get("ANTHROPIC_API_KEY") or env.get("ANTHROPIC_AUTH_TOKEN"):
        return "anthropic"
    raise CouncilLLMError(
        "No API key found. Set OPENROUTER_API_KEY (free models), GEMINI_API_KEY (Google AI Studio) "
        "or ANTHROPIC_API_KEY (Claude), "
        "or pass --provider."
    )


def create_llm(
    provider: str = "auto",
    model: Optional[str] = None,
    *,
    requests_per_minute: Optional[int] = None,
    api_key: Optional[str] = None,
) -> LLMClient:
    if provider == "auto":
        provider = detect_provider()
    if provider == "openrouter":
        return OpenRouterLLM(model or DEFAULT_OPENROUTER_MODEL, api_key=api_key, requests_per_minute=requests_per_minute)
    if provider == "gemini":
        return GeminiLLM(model or DEFAULT_GEMINI_MODEL, api_key=api_key, requests_per_minute=requests_per_minute)
    if provider == "anthropic":
        return AnthropicLLM(model or DEFAULT_CLAUDE_MODEL)
    if provider == "claude-code":  # your Claude subscription through the claude CLI; never auto-detected
        return ClaudeCodeLLM(model or DEFAULT_CLAUDE_CODE_MODEL)
    raise ValueError(f"Unknown provider {provider!r}; choose one of {PROVIDERS}.")


__all__ = [
    "AnthropicLLM",
    "ClaudeCodeLLM",
    "CouncilLLMError",
    "DEFAULT_CLAUDE_MODEL",
    "DEFAULT_CLAUDE_CODE_MODEL",
    "DEFAULT_GEMINI_MODEL",
    "DEFAULT_OPENROUTER_MODEL",
    "FallbackLLM",
    "GeminiLLM",
    "OpenRouterLLM",
    "is_free_model",
    "LLMClient",
    "LLMResult",
    "PRICING",
    "PROVIDERS",
    "RateLimiter",
    "ResearchResult",
    "SupportsResearch",
    "create_llm",
    "detect_provider",
    "estimate_cost",
    "retry_when_busy",
]
