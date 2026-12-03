"""Optional GroqCloud text generation for the existing guarded medical RAG pipeline.

This replaces only the answer GENERATOR. The existing local PubMedBERT
embeddings, MedCPT reranker, intent classifier, retrieval gate, and output
checks remain in GuardedChatbot.

Groq Free plan is rate-limited. Do not send real patient identifiers or PHI
without an appropriate privacy/compliance review of the entire deployment.
"""
from __future__ import annotations

import os
from .groq_reliability import SDKTransport, RequestManager, ROOT
from .groq_daily_usage import ProviderDailyUsage

from .generation import SYSTEM_PROMPT, format_sources
from .citation_format import citation_format_guide
from .structured_claims import STRICT_MODELS, structured_prompt, structured_response_format, render_model_claims
from .types import Passage

GROQ_ENDPOINT = "https://api.groq.com/openai/v1/chat/completions"
DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"


def _completion_limit() -> int:
    value = os.environ.get("MEDICAL_CLOUD_MAX_TOKENS", "1024")
    try:
        limit = int(value)
    except ValueError as exc:
        raise ValueError("MEDICAL_CLOUD_MAX_TOKENS must be an integer") from exc
    if not 256 <= limit <= 4096:
        raise ValueError("MEDICAL_CLOUD_MAX_TOKENS must be between 256 and 4096")
    return limit


def _comparison_guide(question: str, passages: list[Passage]) -> str:
    """Use the Step 4 guide if installed; otherwise use conservative instructions."""
    from .comparison import detect_comparison

    topics = detect_comparison(question)
    if topics is None:
        return ""
    try:
        from .source_alignment import comparison_source_guide
    except ModuleNotFoundError as exc:
        if exc.name != "guardrails.source_alignment":
            raise
        return (
            "\nFor comparisons, separately describe each condition using its own cited "
            "sources. A claim that compares both conditions must cite sources for "
            "BOTH. Do not invent facts or make treatment recommendations."
        )
    return comparison_source_guide(passages, topics)


class GroqGenerator:
    """Groq cloud model adapter matching guardrails.generation.Generator."""

    def __init__(self, model: str = DEFAULT_GROQ_MODEL,
                 timeout: float = 90.0, api_key: str | None = None, *, transport=None):
        self.api_key = api_key or os.environ.get("GROQ_API_KEY", "")
        if not self.api_key.strip():
            raise ValueError(
                "GROQ_API_KEY is missing. Get a key at https://console.groq.com/keys "
                "and set $env:GROQ_API_KEY in PowerShell."
            )
        if timeout <= 0:
            raise ValueError("Groq timeout must be positive")
        self.model = model
        if model not in STRICT_MODELS:
            raise ValueError("Groq strict structured output is not supported by this model. Use openai/gpt-oss-20b or openai/gpt-oss-120b.")
        self.timeout = timeout
        self.name = f"groq:{model}"
        _completion_limit()  # Validate configuration before loading the SDK.
        daily_usage = (ProviderDailyUsage.for_key(ROOT / 'data/api_usage/groq_provider_usage.sqlite3', self.api_key, model)
                       if transport is None else None)
        self._manager = RequestManager(transport if transport is not None else SDKTransport(self.api_key, timeout), daily_usage=daily_usage)

    def usage_snapshot(self):
        return self._manager.snapshot()

    def usage_status(self):
        return self._manager.usage_status()

    def close(self):
        close = getattr(self._manager.transport, "close", None)
        if close: close()

    def generate(self, question: str, passages: list[Passage]) -> str:
        prompt = (
            SYSTEM_PROMPT
            + _comparison_guide(question, passages)
            + citation_format_guide()
            + structured_prompt()
            + "\n\nSources:\n"
            + format_sources(passages)
        )
        body = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": prompt},
                {"role": "user", "content": question},
            ],
            "temperature": 0.2,
            "stream": False,
            "max_completion_tokens": _completion_limit(),
            "response_format": structured_response_format(),
        }
        if self.model in ("openai/gpt-oss-20b", "openai/gpt-oss-120b"):
            body["reasoning_effort"] = "low"
            body["include_reasoning"] = False
        elif self.model == "qwen/qwen3.8-27b":
            body["reasoning_effort"] = "none"
            body["reasoning_format"] = "hidden"

        result = self._manager.request(body)

        try:
            choice = result["choices"][0]
            answer = choice["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError("Unexpected Groq response format.") from exc

        if choice.get("finish_reason") == "length":
            raise RuntimeError(
                "Groq stopped at the token limit; answer was discarded to avoid "
                "publishing incomplete medical claims. Increase MEDICAL_CLOUD_MAX_TOKENS."
            )
        if not isinstance(answer, str) or not answer.strip():
            raise RuntimeError("Groq returned no final answer text.")
        # Every citation is supplied explicitly by the model as an integer.
        # Step 4 validates the resulting sentence against the cited source.
        return render_model_claims(answer, passages)
