"""Optional GroqCloud text generation for the existing guarded medical RAG pipeline.

This replaces only the answer GENERATOR. The existing local PubMedBERT
embeddings, MedCPT reranker, intent classifier, retrieval gate, and output
checks remain in GuardedChatbot.

Groq Free plan is rate-limited. Do not send real patient identifiers or PHI
without an appropriate privacy/compliance review of the entire deployment.
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request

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
                 timeout: float = 90.0, api_key: str | None = None):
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

        request = urllib.request.Request(
            GROQ_ENDPOINT,
            data=json.dumps(body).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
                "User-Agent": "Custom-Medical-Chatbot/1.0",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                result = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            # Do not echo arbitrary provider error bodies or API-key-bearing headers.
            if exc.code == 401:
                message = "Groq rejected the API key (HTTP 401). Check GROQ_API_KEY."
            elif exc.code == 429:
                message = "Groq free-tier limit reached (HTTP 429). Retry later or use --provider ollama."
            elif exc.code == 404:
                message = f"Groq model {self.model!r} was not found (HTTP 404)."
            else:
                message = f"Groq API returned HTTP {exc.code}. Check provider/model availability."
            raise RuntimeError(message) from exc
        except urllib.error.URLError as exc:
            raise RuntimeError("Cannot reach Groq API. Check internet connectivity.") from exc
        except TimeoutError as exc:
            raise RuntimeError("Groq API request timed out.") from exc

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
