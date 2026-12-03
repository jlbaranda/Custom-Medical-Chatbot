"""Step 4.1: accept unambiguous bracket glyphs, NEVER attach missing citations.

Uses only synthetic/source-like example passages: no model or network required.
"""
from __future__ import annotations
from groq_test_support import install_fake

import json

from guardrails.citation_format import normalize_citation_marks, citation_format_guide
from guardrails.output_check import check_output, render
from guardrails.source_alignment import has_supported_claim_for_each_topic
from guardrails.types import Passage


ASTHMA = Passage(
    "asthma-1",
    "Asthma is a chronic condition of the airways. Asthma can cause coughing and wheezing. "
    "Asthma symptoms include wheezing and chest tightness. Cold air can trigger asthma.",
    "Asthma overview", "NIH", "https://example.org/asthma", 15.5,
)
PNEUMONIA = Passage(
    "pneumonia-1",
    "Pneumonia is an infection of the lungs. Pneumonia symptoms include cough, "
    "fever and chills. Pneumonia can cause trouble breathing.",
    "Pneumonia overview", "NIH", "https://example.org/pneumonia", 15.8,
)
CFG = {"output": {"require_citations": True, "min_support": 0.5,
                  "block_doses_in": ["answer", "redirect"]}}


def _check(answer, *, passages=None, topics=None):
    return check_output(answer, passages or [ASTHMA], CFG, "answer", comparison_topics=topics)


def test_corner_citations_converted_only_when_unambiguous():
    draft = "A【1】 B【 12 】 C【1,2】 D【1-2】 E[3]"
    assert normalize_citation_marks(draft) == "A[1] B[12] C【1,2】 D【1-2】 E[3]"


def test_normalization_is_idempotent():
    once = normalize_citation_marks("Asthma can cause coughing and wheezing.【1】")
    assert normalize_citation_marks(once) == once


def test_source_like_groq_corner_citation_survives_existing_checks():
    result = _check("Asthma can cause coughing and wheezing.【1】")
    body, sources = render(result, [ASTHMA])
    assert result.dropped == {}
    assert result.cited_ids == [1]
    assert "coughing and wheezing." in body and "[1]" in body
    assert sources == [ASTHMA]


def test_standalone_citation_does_not_rescue_preceding_uncited_sentence():
    result = _check("Asthma can cause coughing and wheezing.\n[1]")
    assert result.kept == []
    assert result.dropped == {"uncited": 1}


def test_citation_at_end_of_bullet_section_not_attached_to_prior_bullets():
    result = _check("- Asthma can cause coughing.\n- Wheezing may occur.\n[1][2]")
    assert result.kept == []
    assert result.dropped.get("uncited") == 2


def test_ambiguous_corner_citation_not_converted_or_trusted():
    result = _check("Asthma can cause coughing and wheezing.【1,2】")
    assert result.kept == []
    assert result.dropped.get("uncited") == 1


def test_nonexistent_corner_source_index_remains_rejected():
    result = _check("Asthma can cause coughing and wheezing.【9】")
    assert result.kept == []
    assert result.dropped.get("bad_citation") == 1


def test_wrong_topic_citation_still_rejected():
    result = _check("Pneumonia symptoms include cough, fever and chills.【1】",
                    passages=[ASTHMA, PNEUMONIA], topics=("asthma", "pneumonia"))
    assert result.kept == []
    assert result.dropped.get("wrong_topic_citation") == 1


def test_both_topics_keep_independently_cited_evidence():
    result = _check("Asthma can cause coughing and wheezing.【1】\n"
                    "Pneumonia symptoms include cough, fever and chills.【2】",
                    passages=[ASTHMA, PNEUMONIA], topics=("asthma", "pneumonia"))
    assert result.dropped == {}
    assert len(result.kept) == 2
    assert has_supported_claim_for_each_topic(result.kept, [ASTHMA, PNEUMONIA],
                                              ("asthma", "pneumonia"))


def test_uncited_heading_dropped_even_if_subsequent_fact_has_citation():
    result = _check("Asthma symptoms\nAsthma can cause coughing and wheezing.【1】")
    assert result.dropped.get("uncited") == 1
    assert len(result.kept) == 1


def test_dose_filter_not_bypassed_by_corner_citation():
    dose = Passage("dose", "Adults take 500 mg of medication daily for asthma.",
                   "Asthma", "NIH", "https://example.org/dose", 15)
    result = _check("Adults take 500 mg of medication daily for asthma.【1】",
                    passages=[dose])
    assert result.kept == []
    assert result.dropped.get("dose") == 1


def test_personal_claim_filter_not_bypassed_by_corner_citation():
    personal = Passage("personal", "You likely have asthma because of coughing.",
                       "Asthma", "NIH", "https://example.org/personal", 15)
    result = _check("You likely have asthma because of coughing.【1】",
                    passages=[personal])
    assert result.kept == []
    assert result.dropped.get("personal_claim") == 1


def test_prompt_emphasizes_claim_by_claim_evidence_and_no_fabrication():
    guide = citation_format_guide()
    assert "ASCII square brackets" in guide
    assert "every" in guide.lower()
    assert "never invent" in guide.lower()
    assert "separate line" in guide
    assert "condition" in guide


def test_cloud_payload_adds_format_instructions_without_network(monkeypatch):
    from guardrails.cloud_generation import GroqGenerator
    import guardrails.cloud_generation as cloud

    captured = {}

    class Reply:
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return False
        def read(self):
            return json.dumps({"choices": [{"message": {"content": json.dumps({"claims": [{"text": "Asthma can cause coughing and wheezing.", "citations": [1]}]})},
                                             "finish_reason": "stop"}]}).encode()

    def fake_open(request, timeout=None):
        captured["request"] = request
        captured["body"] = json.loads(request.data.decode())
        return Reply()

    install_fake(monkeypatch, fake_open)
    generator = GroqGenerator(model="openai/gpt-oss-20b", api_key="test-only-not-real")
    result = generator.generate("How does asthma cause wheezing?", [ASTHMA])
    assert result.startswith("Asthma")
    prompt = captured["body"]["messages"][0]["content"]
    assert "STRICT CITATION OUTPUT FORMAT" in prompt
    assert "ASTHMA" not in prompt  # formatting guide does not change source text
    assert "Asthma overview" in prompt
    assert "Bearer test-only-not-real" == captured["request"].get_header("Authorization")
    assert "test-only-not-real" not in json.dumps(captured["body"])


def test_local_ollama_payload_also_gets_format_instructions(monkeypatch):
    import guardrails.generation as generation
    captured = {}

    class Reply:
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return False
        def read(self):
            return json.dumps({"message": {"content": "Asthma can cause coughing and wheezing. [1]"}}).encode()

    def fake_open(req, timeout=None):
        captured["body"] = json.loads(req.data.decode())
        return Reply()

    monkeypatch.setattr(generation.urllib.request, "urlopen", fake_open)
    answer = generation.OllamaGenerator(model="qwen-test").generate("What is asthma?", [ASTHMA])
    assert answer.startswith("Asthma")
    assert "STRICT CITATION OUTPUT FORMAT" in captured["body"]["messages"][0]["content"]
