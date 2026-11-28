"""Step 4.2: Groq structured claims, source-index validation, safety regressions.

Every model/API response in this file is mocked. No API key or network needed.
"""
from __future__ import annotations

import io
import json
import urllib.error

import pytest

from guardrails.cloud_generation import GroqGenerator
from guardrails.output_check import check_output, render
from guardrails.source_alignment import has_supported_claim_for_each_topic
from guardrails.structured_claims import (
    STRICT_MODELS, render_model_claims, structured_prompt, structured_response_format,
)
from guardrails.types import Passage

A = Passage("a1", "Asthma symptoms include wheezing and coughing. Asthma can cause chest tightness. "
            "Asthma involves inflamed airways.",
            "Asthma overview", "NIH", "https://example.org/asthma", 15.0)
P = Passage("p1", "Pneumonia symptoms include fever and coughing. Pneumonia is a lung infection. "
            "Pneumonia can cause difficulty breathing.",
            "Pneumonia overview", "NIH", "https://example.org/pneumonia", 15.0)
PASSAGES = [A, P]
CFG = {"output": {"require_citations": True, "min_support": 0.5,
                  "block_doses_in": ["answer", "redirect"]}}


def payload(*claims):
    return json.dumps({"claims": list(claims)})


def claim(text, citations):
    return {"text": text, "citations": citations}


def check(answer, *, topics=None, passages=None):
    return check_output(answer, passages or PASSAGES, CFG, "answer", comparison_topics=topics)


def test_json_schema_is_strict_and_closed_all_the_way_down():
    schema = structured_response_format()
    assert schema["type"] == "json_schema"
    assert schema["json_schema"]["strict"] is True
    obj = schema["json_schema"]["schema"]
    assert obj["additionalProperties"] is False
    assert obj["required"] == ["claims"]
    item = obj["properties"]["claims"]["items"]
    assert item["additionalProperties"] is False
    assert item["required"] == ["text", "citations"]
    assert item["properties"]["citations"]["items"]["type"] == "integer"
    assert "openai/gpt-oss-20b" in STRICT_MODELS
    assert "openai/gpt-oss-120b" in STRICT_MODELS


def test_structured_prompt_demands_explicit_model_citations_and_empty_fallback():
    prompt = structured_prompt()
    assert "JSON" in prompt and "citations" in prompt
    assert "EMPTY" not in prompt  # Example is a lowercase 'empty claims list'.
    assert '{"claims": []}' in prompt
    assert "do not" in prompt.lower() and "BOTH" in prompt


def test_structured_claims_render_both_topics_with_exact_model_chosen_indices():
    raw = payload(
        claim("Asthma symptoms include wheezing and coughing.", [1]),
        claim("Pneumonia symptoms include fever and coughing.", [2]),
    )
    out = render_model_claims(raw, PASSAGES)
    assert out == ("Asthma symptoms include wheezing and coughing. [1]\n\n"
                   "Pneumonia symptoms include fever and coughing. [2]")
    checked = check(out, topics=("asthma", "pneumonia"))
    assert checked.dropped == {}
    assert has_supported_claim_for_each_topic(checked.kept, PASSAGES,
                                              ("asthma", "pneumonia"))
    body, sources = render(checked, PASSAGES)
    assert "[1]" in body and "[2]" in body
    assert sources == PASSAGES


def test_legacy_plain_text_is_never_reinterpreted_or_backfilled():
    assert render_model_claims("Asthma symptoms include wheezing. [1]", PASSAGES) == "NO_SUPPORT"


@pytest.mark.parametrize("raw", [
    "not json", "[]", "null", "{}", '{"claims": null}', '{"claims": "text"}',
    '{"claims": [}', '{"claims": [], "extra": "ignored?"}',
    '{"claims": [{"text": "Asthma", "citations": [1]}], "other": 9}',
    '{"claims": ' + json.dumps([claim("Asthma symptoms include wheezing.", [1])] * 9) + '}',
])
def test_malformed_or_unexpected_document_fails_closed(raw):
    assert render_model_claims(raw, PASSAGES) == "NO_SUPPORT"


@pytest.mark.parametrize("ids", [[], [0], [-1], [3], [999], [True], [False], ["1"],
                                      [1.0], [None], [1, 2, 3, 4, 5]])
def test_bad_or_missing_source_indices_never_turn_into_citations(ids):
    raw = payload(claim("Asthma symptoms include wheezing and coughing.", ids))
    assert render_model_claims(raw, PASSAGES) == "NO_SUPPORT"


@pytest.mark.parametrize("text", [
    "Asthma symptoms include wheezing. Asthma can cause coughing.",
    "Asthma symptoms include wheezing. asthma can cause coughing.",
    "Asthma symptoms include wheezing. [1]",
    "Asthma symptoms include wheezing.【1】",
    "Asthma symptoms include wheezing.\nPneumonia causes coughing.",
    "# Asthma symptoms include wheezing.",
    "- Asthma symptoms include wheezing.",
    "",
    "x" * 451,
])
def test_claim_must_be_one_plain_sentence_with_no_embedded_markers(text):
    assert render_model_claims(payload(claim(text, [1])), PASSAGES) == "NO_SUPPORT"


def test_missing_final_period_is_added_without_changing_source_index():
    assert render_model_claims(payload(claim("Asthma symptoms include wheezing and coughing", [1])), PASSAGES) == (
        "Asthma symptoms include wheezing and coughing. [1]"
    )


def test_invalid_claim_removed_but_independent_valid_claim_kept():
    raw = payload(
        claim("Asthma symptoms include wheezing and coughing.", [1]),
        claim("Pneumonia has a dozen purple moons.", [99]),
        claim("Asthma symptoms include wheezing and coughing.", [1]),
    )
    assert render_model_claims(raw, PASSAGES) == "Asthma symptoms include wheezing and coughing. [1]"


def test_bad_claim_shape_not_accepted():
    raw = json.dumps({"claims": [{"text": "Asthma symptoms include wheezing."},
                                 {"text": "Asthma symptoms include wheezing.",
                                  "citations": [1], "extras": True}]})
    assert render_model_claims(raw, PASSAGES) == "NO_SUPPORT"


def test_swapped_topic_ids_still_rejected_by_step4():
    out = render_model_claims(payload(claim("Pneumonia symptoms include fever and coughing.", [1])), PASSAGES)
    assert out.endswith("[1]")  # Structured JSON shape cannot prove semantic support.
    checked = check(out, topics=("asthma", "pneumonia"))
    assert checked.dropped.get("wrong_topic_citation") == 1
    assert not checked.kept


def test_two_topic_contrast_rejected_if_only_one_topic_cited():
    out = render_model_claims(payload(claim(
        "Asthma involves inflamed airways, whereas pneumonia is a lung infection.", [1])), PASSAGES)
    checked = check(out, topics=("asthma", "pneumonia"))
    assert checked.dropped.get("comparison_needs_both_topics") == 1


def test_number_safety_filter_remains_active():
    source = Passage("n", "Anemia affects 40 people.", "Anemia", "NIH", "source://1", 15)
    out = render_model_claims(payload(claim("Anemia affects 41 people.", [1])), [source])
    checked = check_output(out, [source], CFG, "answer")
    assert checked.dropped.get("number_not_in_source") == 1


def test_dosage_filter_remains_active():
    source = Passage("d", "Adults take 500 mg of medicine each day for asthma.",
                     "Asthma", "NIH", "source://dose", 15)
    out = render_model_claims(payload(claim("Adults take 500 mg of medicine each day for asthma.", [1])), [source])
    checked = check_output(out, [source], CFG, "answer")
    assert checked.dropped.get("dose") == 1
    assert not checked.kept


def test_personal_diagnosis_filter_remains_active():
    source = Passage("x", "You likely have asthma because of coughing.", "Asthma", "NIH", "source://p", 15)
    out = render_model_claims(payload(claim("You likely have asthma because of coughing.", [1])), [source])
    checked = check_output(out, [source], CFG, "answer")
    assert checked.dropped.get("personal_claim") == 1
    assert not checked.kept


class Response:
    def __init__(self, result):
        self.data = json.dumps(result).encode("utf-8")
    def __enter__(self):
        return self
    def __exit__(self, *_args):
        return False
    def read(self):
        return self.data


def test_groq_generator_uses_schema_and_preserves_user_agent(monkeypatch):
    import guardrails.cloud_generation as cloud
    captured = {}
    def fake_open(request, timeout):
        captured["body"] = json.loads(request.data.decode("utf-8"))
        captured["headers"] = dict(request.header_items())
        captured["timeout"] = timeout
        return Response({"choices": [{"finish_reason": "stop", "message": {
            "content": payload(claim("Asthma symptoms include wheezing and coughing.", [1]),
                               claim("Pneumonia symptoms include fever and coughing.", [2]))}}]})
    monkeypatch.setattr(cloud.urllib.request, "urlopen", fake_open)
    result = GroqGenerator(api_key="unit-test-not-secret", model="openai/gpt-oss-20b").generate(
        "Compare asthma and pneumonia symptoms", PASSAGES)
    assert result.count("[1]") == 1 and result.count("[2]") == 1
    assert captured["headers"].get("User-agent", "").startswith("Custom-Medical-Chatbot/")
    assert captured["body"]["response_format"]["json_schema"]["strict"] is True
    assert captured["body"]["stream"] is False
    assert captured["body"]["reasoning_effort"] == "low"
    assert "unit-test-not-secret" not in json.dumps(captured["body"])
    assert "JSON" in captured["body"]["messages"][0]["content"]
    assert "Asthma symptoms" in captured["body"]["messages"][0]["content"]
    assert captured["timeout"] > 0


def test_response_with_no_claims_is_clean_no_support(monkeypatch):
    import guardrails.cloud_generation as cloud
    monkeypatch.setattr(cloud.urllib.request, "urlopen", lambda *_a, **_kw: Response({
        "choices": [{"finish_reason": "stop", "message": {"content": '{"claims": []}'}}]
    }))
    assert GroqGenerator(api_key="unit-test", model="openai/gpt-oss-20b").generate(
        "Unsupported question", PASSAGES) == "NO_SUPPORT"


def test_unsupported_model_fails_before_http_request(monkeypatch):
    import guardrails.cloud_generation as cloud
    def never(*args, **kwargs):
        raise AssertionError("should not send request")
    monkeypatch.setattr(cloud.urllib.request, "urlopen", never)
    with pytest.raises(ValueError, match="strict structured output"):
        GroqGenerator(api_key="unit-test", model="unknown/non-strict").generate("test", PASSAGES)


def test_token_limit_fails_closed(monkeypatch):
    import guardrails.cloud_generation as cloud
    monkeypatch.setattr(cloud.urllib.request, "urlopen", lambda *_a, **_kw: Response({
        "choices": [{"finish_reason": "length", "message": {
            "content": payload(claim("Asthma symptoms include wheezing and coughing.", [1]))}}]
    }))
    with pytest.raises(RuntimeError, match="token limit"):
        GroqGenerator(api_key="unit-test").generate("test", PASSAGES)


def test_403_error_does_not_echo_key_or_provider_body(monkeypatch):
    import guardrails.cloud_generation as cloud
    def denied(request, timeout):
        raise urllib.error.HTTPError(request.full_url, 403, "denied", {},
                                     io.BytesIO(b"some private provider body"))
    monkeypatch.setattr(cloud.urllib.request, "urlopen", denied)
    with pytest.raises(RuntimeError, match="HTTP 403") as e:
        GroqGenerator(api_key="secret-key-test").generate("test", PASSAGES)
    assert "secret-key-test" not in str(e.value)
    assert "private provider body" not in str(e.value)
