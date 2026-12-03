"""Offline cloud-adapter tests; no API key, network, GPU, or model downloads needed."""
from __future__ import annotations

import io
import json
import urllib.error
from unittest.mock import Mock

import pytest

from guardrails.cloud_generation import DEFAULT_GROQ_MODEL, GroqGenerator
from guardrails.types import Passage


PASSAGES = [
    Passage("a", "Asthma narrows the airways and may cause wheezing.",
            "About Asthma", "CDC", "https://www.cdc.gov/asthma/about/", 15.0),
    Passage("p", "Pneumonia is a lung infection and may cause fever.",
            "Pneumonia Overview", "NIH", "https://www.nhlbi.nih.gov/health/pneumonia", 15.0),
]


class Response:
    def __init__(self, data):
        self.buffer = io.BytesIO(json.dumps(data).encode("utf-8"))

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        self.buffer.close()

    def read(self):
        return self.buffer.read()


def test_key_is_required_and_not_sent_if_missing(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(ValueError, match="GROQ_API_KEY"):
        GroqGenerator()


def test_sends_trusted_sources_and_returns_only_final_answer(monkeypatch):
    sent = {}

    def fake_open(request, timeout):
        sent["url"] = request.full_url
        sent["headers"] = dict(request.header_items())
        sent["body"] = json.loads(request.data)
        sent["timeout"] = timeout
        return Response({
            "choices": [{"finish_reason": "stop", "message": {
                "content": json.dumps({"claims": [{"text": "Asthma can cause wheezing.", "citations": [1]}]}), "reasoning": "private text"}}]
        })

    monkeypatch.setattr("guardrails.cloud_generation.urllib.request.urlopen", fake_open)
    monkeypatch.setenv("MEDICAL_CLOUD_MAX_TOKENS", "1024")
    model = GroqGenerator(api_key="fake-test-key")
    output = model.generate("What is asthma?", PASSAGES)
    assert output == "Asthma can cause wheezing. [1]"
    assert sent["url"].startswith("https://api.groq.com/openai/v1/chat/completions")
    assert sent["headers"]["Authorization"] == "Bearer fake-test-key"
    assert sent["body"]["model"] == DEFAULT_GROQ_MODEL
    assert sent["body"]["max_completion_tokens"] == 1024
    assert sent["body"]["reasoning_effort"] == "low"
    assert sent["body"]["response_format"]["json_schema"]["strict"] is True
    assert sent["body"]["include_reasoning"] is False
    assert "Asthma narrows the airways" in sent["body"]["messages"][0]["content"]
    assert sent["body"]["messages"][1]["content"] == "What is asthma?"


def test_comparison_includes_source_specific_instructions(monkeypatch):
    captured = {}

    def fake_open(request, timeout):
        captured["payload"] = json.loads(request.data)
        return Response({"choices": [{"finish_reason": "stop", "message": {
            "content": json.dumps({"claims": [ {"text": "Asthma narrows airways.", "citations": [1]}, {"text": "Pneumonia is an infection.", "citations": [2]} ]})}}]})

    monkeypatch.setattr("guardrails.cloud_generation.urllib.request.urlopen", fake_open)
    GroqGenerator(api_key="fake-key").generate("Compare asthma and pneumonia", PASSAGES)
    prompt = captured["payload"]["messages"][0]["content"]
    assert "Asthma" in prompt and "Pneumonia" in prompt
    assert "[1]" in prompt and "[2]" in prompt


def test_truncated_answer_is_discarded(monkeypatch):
    monkeypatch.setattr("guardrails.cloud_generation.urllib.request.urlopen", lambda *_args, **_kwargs: Response({
        "choices": [{"finish_reason": "length", "message": {"content": "Asthma is"}}]
    }))
    with pytest.raises(RuntimeError, match="token limit"):
        GroqGenerator(api_key="fake").generate("What is asthma?", PASSAGES)


@pytest.mark.parametrize("status,expected", [(401, "API key"), (429, "free-tier limit"), (404, "not found")])
def test_errors_are_safe_and_actionable(monkeypatch, status, expected):
    def fake_open(request, timeout):
        raise urllib.error.HTTPError(request.full_url, status, "error", {}, io.BytesIO(b"secret: private"))

    monkeypatch.setattr("guardrails.cloud_generation.urllib.request.urlopen", fake_open)
    with pytest.raises(RuntimeError, match=expected) as info:
        GroqGenerator(api_key="secret-key").generate("What is asthma?", PASSAGES)
    assert "secret-key" not in str(info.value)
    assert "private" not in str(info.value)


def test_unexpected_response_fails_closed(monkeypatch):
    monkeypatch.setattr("guardrails.cloud_generation.urllib.request.urlopen", lambda *_args, **_kwargs: Response({
        "choices": [{"message": {"content": ""}}]
    }))
    with pytest.raises(RuntimeError, match="no final answer"):
        GroqGenerator(api_key="fake").generate("What is asthma?", PASSAGES)


def test_output_token_bounds(monkeypatch):
    monkeypatch.setenv("MEDICAL_CLOUD_MAX_TOKENS", "99")
    with pytest.raises(ValueError, match="between 256 and 4096"):
        GroqGenerator(api_key="fake").generate("What is asthma?", PASSAGES)
