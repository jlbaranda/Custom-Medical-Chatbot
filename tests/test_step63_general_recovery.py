"""Non-diagnostic information: never auto-approve an unsupported paraphrase."""
from __future__ import annotations

from guardrails.answer_quality import retry_incomplete_diagnosis
from guardrails.output_check import check_output
from guardrails.types import Passage

CONFIG = {"retrieval": {"candidates": 8, "top_k": 4, "min_rerank_score": 9.5},
          "output": {"block_doses_in": ["answer", "redirect"],
                     "require_citations": True, "min_support": .5}}
SOURCE = Passage(
    chunk_id="kidney:chunk:1", title="Definition & Facts for Kidney Stones",
    source_url="https://www.niddk.nih.gov/health-information/urologic-diseases/kidney-stones",
    publisher="NIDDK",
    text="Kidney stones form when certain minerals crystallize in concentrated urine. "
         "Inadequate hydration can increase the risk of developing kidney stones "
         "because urine becomes more concentrated.",
    score=15.2,
)


def run(question="What causes kidney stones?", draft=None, passages=None):
    passages = passages or [SOURCE]
    draft = draft or (
        "Kidney stones form when certain minerals crystallize in concentrated urine. [1]\n\n"
        "Low fluid intake can raise the risk of kidney stones. [1]")
    check = check_output(draft, passages, CONFIG, "answer")
    report = retry_incomplete_diagnosis(
        question=question, passages=passages, original_check=check,
        config=CONFIG, action="answer", retriever=None, reranker=None, generator=None)
    return check, report


def test_rejected_wording_can_be_replaced_only_with_direct_source_text():
    check, retry = run()
    assert len(check.kept) == 1
    assert check.dropped == {"unsupported": 1}
    assert retry.attempted and retry.adopted
    assert retry.method == "validated_source_excerpts"
    assert retry.accepted_before == 1 and retry.accepted_after == 2
    assert retry.selection_method == "original_cited_passages_only"
    assert "Inadequate hydration can increase the risk of developing kidney stones" in retry.draft
    assert "Low fluid intake" not in retry.draft
    assert retry.check.dropped == {}
    assert retry.verified_added_claims == 1
    assert retry.retrieval_ms == retry.generation_ms == 0


def test_source_title_mismatch_prevents_claim_recovery():
    unrelated = Passage(SOURCE.chunk_id, SOURCE.text, "Gout", SOURCE.publisher,
                        SOURCE.source_url, SOURCE.score)
    check, retry = run(passages=[unrelated])
    assert check.dropped.get("unsupported")
    assert not retry.adopted
    assert retry.reason == "no_matching_source_authored_fact"


def test_no_factual_discovery_without_unsupported_drop():
    draft = "Kidney stones form when certain minerals crystallize in concentrated urine. [1]"
    check, retry = run(draft=draft)
    assert not check.dropped
    assert not retry.attempted and not retry.adopted


def test_unsupported_hallucination_does_not_become_verified():
    draft = ("Kidney stones form when certain minerals crystallize in concentrated urine. [1]\n\n"
             "Magic magnets can cure kidney stones immediately. [1]")
    check, retry = run(draft=draft)
    assert check.dropped.get("unsupported")
    assert not retry.adopted
    assert retry.reason == "no_matching_source_authored_fact"


def test_unsupported_dosage_or_number_is_not_recovered():
    draft = ("Kidney stones form when certain minerals crystallize in concentrated urine. [1]\n\n"
             "A 900 mg treatment for kidney stones is always effective. [1]")
    check, retry = run(draft=draft)
    assert check.dropped
    assert not retry.adopted


def test_negation_reversal_does_not_lead_to_rescue():
    draft = ("Kidney stones form when certain minerals crystallize in concentrated urine. [1]\n\n"
             "Low fluid intake does not raise the risk of kidney stones. [1]")
    check, retry = run(draft=draft)
    assert check.dropped.get("unsupported")
    assert not retry.adopted


def test_no_general_recovery_for_personal_medical_request():
    check, retry = run(question="What causes my kidney stones?")
    assert not retry.adopted
    assert retry.reason == "personal_context_not_eligible"


def test_general_question_without_supported_source_cannot_succeed():
    check, retry = run(draft="Magical cures remove kidney stones immediately. [1]")
    assert not check.kept
    assert not retry.adopted


def test_general_recovery_can_be_disabled_globally(monkeypatch):
    monkeypatch.setenv("MEDICAL_DIAGNOSIS_RETRY", "0")
    check, retry = run()
    assert not retry.attempted and not retry.adopted
    assert retry.reason == "disabled_by_environment"


def test_general_recovery_has_independent_disable_switch(monkeypatch):
    monkeypatch.setenv("MEDICAL_STEP63_GENERAL_RECOVERY", "0")
    check, retry = run()
    assert not retry.adopted and not retry.attempted
    assert retry.reason == "general_recovery_disabled_by_environment"
