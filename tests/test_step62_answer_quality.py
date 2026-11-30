"""Offline Step 6.2 regression tests. No Ollama/Groq calls or model downloads."""
from __future__ import annotations

import pytest

from guardrails.answer_quality import (
    diagnostic_subquery, diagnostic_test_coverage, is_diagnosis_question,
    retry_incomplete_diagnosis, support_audit,
)
from guardrails.output_check import check_output
from guardrails.types import Passage


CONFIG = {
    "retrieval": {
        "candidates": 8, "top_k": 4,
        "min_rerank_score": 9.5, "min_rerank_score_redirect": 8.0,
        "rerank_keep_margin": 2.0,
    },
    "output": {"block_doses_in": ["answer", "redirect"],
               "require_citations": True, "min_support": 0.5},
}


def p(chunk, title, text, score=15.0):
    return Passage(chunk, text, title, "NIH", f"https://nih.gov/{chunk}", score)


HISTORY = p("stroke-overview", "Stroke diagnosis overview",
            "Stroke diagnosis begins with a medical history and physical examination. "
            "A clinician reviews stroke symptoms and medical history.")
IMAGING = p("stroke-imaging", "Stroke diagnosis and imaging tests",
            "Imaging scans such as CT scans and MRI scans are used in stroke diagnosis "
            "to identify bleeding in the brain and evaluate brain tissue.")
GOUT = p("gout", "Gout overview", "Gout may produce joint pain and swelling.")


class FakeRetriever:
    def __init__(self, returns=None):
        self.returns = [IMAGING] if returns is None else returns
        self.queries = []

    def search(self, question, k):
        self.queries.append(question)
        return self.returns[:k]


class FakeReranker:
    def __init__(self, score=15.0):
        self.score = score
        self.queries = []

    def rerank(self, question, passages):
        self.queries.append(question)
        return [p.__class__(p.chunk_id, p.text, p.title, p.publisher,
                            p.source_url, self.score) for p in passages]


class FakeGenerator:
    def __init__(self, text=None):
        self.text = text or (
            "Stroke diagnosis begins with a medical history and physical examination. [1]\n\n"
            "CT scans and MRI scans are used in stroke diagnosis to evaluate brain tissue. [2]"
        )
        self.calls = 0
        self.last_passages = []

    def generate(self, question, passages):
        self.calls += 1
        self.last_passages = passages
        return self.text


def original_check():
    return check_output("Stroke diagnosis begins with a medical history and physical examination. [1]",
                        [HISTORY], CONFIG, "answer")


def run(question="How is a stroke diagnosed?", passages=None, check=None,
        retriever=None, reranker=None, generator=None, action="answer"):
    passages = [HISTORY] if passages is None else passages
    check = original_check() if check is None else check
    retriever = FakeRetriever() if retriever is None else retriever
    reranker = FakeReranker() if reranker is None else reranker
    generator = FakeGenerator() if generator is None else generator
    result = retry_incomplete_diagnosis(
        question=question, passages=passages, original_check=check,
        config=CONFIG, action=action, retriever=retriever,
        reranker=reranker, generator=generator,
    )
    return result, retriever, reranker, generator


def test_detect_diagnosis_question_without_triggering_unrelated_cause_question():
    assert is_diagnosis_question("How is a stroke diagnosed?")
    assert is_diagnosis_question("What tests diagnose asthma?")
    assert not is_diagnosis_question("What causes kidney stones?")
    assert "stroke" in diagnostic_subquery("How is a stroke diagnosed?")
    assert "laboratory tests" in diagnostic_subquery("How is a stroke diagnosed?")


def test_more_grounded_diagnostic_evidence_is_used_and_kept_cited():
    result, retriever, reranker, generator = run()
    assert result.attempted and result.adopted
    assert result.accepted_before == 1 and result.accepted_after == 2
    assert result.added_chunk_ids == ["stroke-imaging"]
    assert result.diagnostic_tests_after
    # Step 6.4 skips the second Groq request when a validated source sentence
    # already adds the missing diagnostic method.
    assert len(retriever.queries) == len(reranker.queries) == 1
    assert generator.calls == 0 and generator.last_passages == []
    assert result.check and len(result.check.kept) == 2


def test_relevance_threshold_not_lowered_for_expansion():
    generator = FakeGenerator()
    result, _, _, _ = run(reranker=FakeReranker(score=9.49), generator=generator)
    assert result.attempted and not result.adopted
    assert result.reason == "focused_evidence_below_existing_threshold"
    assert generator.calls == 0


def test_wrong_topic_evidence_not_used_even_when_score_is_high():
    result, _, _, generator = run(retriever=FakeRetriever([GOUT]))
    assert result.attempted and not result.adopted
    assert result.reason == "no_new_topic_specific_test_evidence"
    assert generator.calls == 0


def test_retrieval_evidence_without_diagnostic_testing_not_used():
    irrelevant_stroke = p("stroke-history", "Stroke history", "Stroke involves a review of physical symptoms.")
    result, _, _, generator = run(retriever=FakeRetriever([irrelevant_stroke]))
    assert not result.adopted
    assert generator.calls == 0


def test_repeated_evidence_without_new_chunk_not_used():
    result, _, _, generator = run(retriever=FakeRetriever([HISTORY]))
    assert not result.adopted and generator.calls == 0


def test_non_diagnostic_and_redirect_paths_do_not_rerun_model():
    for question, action in [("What causes kidney stones?", "answer"),
                             ("How is a stroke diagnosed?", "redirect")]:
        result, retriever, _, generator = run(question=question, action=action)
        assert not result.attempted and not result.adopted
        assert not retriever.queries and generator.calls == 0


def test_bad_dose_in_original_check_disables_retry():
    unsafe = p("dosing", "Stroke", "Stroke patients take 500 mg of iron every day.")
    check = check_output("Stroke patients take 500 mg of iron every day. [1]", [unsafe], CONFIG, "answer")
    assert check.dropped.get("dose") == 1
    result, _, _, generator = run(passages=[unsafe], check=check)
    assert not result.attempted and generator.calls == 0


def test_retry_never_accepts_a_personal_diagnosis():
    # Its cited source supports some vocabulary, but personal claims remain
    # rejected by the unchanged Step 4 output safety check.
    generator = FakeGenerator(
        "Stroke diagnosis begins with a medical history and physical examination. [1]\n\n"
        "You likely have a stroke diagnosed by CT scans and MRI scans. [2]")
    result, _, _, actual_generator = run(generator=generator)
    # The invalid personal-diagnosis model draft is never requested or used.
    # The separate source-authored excerpt still faces the normal safety checks.
    assert result.adopted and result.method == "validated_source_excerpts"
    assert actual_generator.calls == 0
    assert "you likely" not in result.draft.lower()
    assert not result.check.dropped


def test_retry_does_not_override_unsupported_medical_claim():
    generator = FakeGenerator(
        "Stroke diagnosis begins with a medical history and physical examination. [1]\n\n"
        "Stroke can be diagnosed with an unrelated magical test. [2]")
    result, _, _, _ = run(generator=generator)
    # An unsupported invented test can NEVER appear in the final draft. The
    # independent fallback may still add verbatim, checked publisher evidence.
    assert "magical" not in result.draft
    assert result.adopted and result.method == "validated_source_excerpts"
    assert result.check and len(result.check.kept) == 2


def test_weak_regenerated_answer_can_be_improved_by_literal_source_evidence():
    generator = FakeGenerator("Stroke diagnosis begins with a medical history and physical examination. [1]")
    result, _, _, _ = run(generator=generator)
    assert result.adopted
    assert result.method == "validated_source_excerpts"
    assert result.accepted_after == 2
    assert "CT scans and MRI scans" in result.draft


def test_complete_answer_skips_retry():
    base = [HISTORY, IMAGING]
    existing = check_output(
        "Stroke diagnosis begins with a medical history and physical examination. [1]\n\n"
        "CT scans and MRI scans are used in stroke diagnosis to evaluate brain tissue. [2]\n\n"
        "Imaging scans are used in stroke diagnosis to identify bleeding in the brain. [2]",
        base, CONFIG, "answer")
    assert len(existing.kept) == 3 and diagnostic_test_coverage(existing.kept)
    result, retriever, _, generator = run(passages=base, check=existing)
    assert not result.attempted and not retriever.queries and generator.calls == 0


def test_support_audit_does_not_label_a_rejected_statement_medically_false():
    check = check_output(
        "A magnetic resonance brain study may help in differential diagnosis of stroke. [1]",
        [HISTORY], CONFIG, "answer")
    assert check.dropped.get("unsupported")
    audit = support_audit(check, [HISTORY])
    assert len(audit) == 1
    assert audit[0]["reason"] == "lexical_grounding_below_threshold"
    assert "Not proof of falsehood" in audit[0]["interpretation"]
    assert audit[0]["cited_evidence"][0]["chunk_id"] == "stroke-overview"


def test_optional_retry_error_preserves_original_answer():
    class BrokenReranker:
        def rerank(self, query, passages):
            raise RuntimeError("secret provider error or unavailable model")
    result, _, _, generator = run(reranker=BrokenReranker())
    assert result.attempted and not result.adopted
    assert result.accepted_before == 1
    assert result.reason == "optional_retry_unavailable:RuntimeError"
    assert generator.calls == 0


def test_environment_can_disable_extra_cpu_retrieval(monkeypatch):
    monkeypatch.setenv("MEDICAL_DIAGNOSIS_RETRY", "0")
    result, retriever, _, generator = run()
    assert not result.attempted
    assert result.reason == "disabled_by_environment"
    assert not retriever.queries and generator.calls == 0


def test_already_cited_source_is_preserved_when_new_evidence_added():
    from guardrails.answer_quality import _combined_evidence
    a = p("a", "Stroke background", "Stroke history starts with patient symptoms.")
    b = p("b", "Stroke background", "Stroke may cause sudden loss of muscle strength.")
    c = p("c", "Stroke physical exam", "Stroke diagnosis involves a physical examination.")
    d = p("d", "Stroke lab", "Stroke diagnosis involves reviewing medical test reports.")
    originals = [a, b, c, d]
    accepted = check_output("Stroke diagnosis involves a physical examination. [3]", originals, CONFIG, "answer")
    assert accepted.kept and accepted.cited_ids == [3]
    merged, new = _combined_evidence(originals, [IMAGING], 4, 9.5, {"stroke"}, accepted)
    assert "c" in [source.chunk_id for source in merged]
    assert "stroke-imaging" in new
    assert len(merged) <= 4


def test_if_all_source_slots_needed_no_original_claim_is_displaced():
    from guardrails.answer_quality import _combined_evidence
    originals = [p(str(i), "Stroke diagnosis", "Stroke diagnosis involves a physical exam and imaging.") for i in range(4)]
    all_used = check_output("Stroke diagnosis involves a physical exam and imaging. [1][2][3][4]",
                            originals, CONFIG, "answer")
    assert all_used.kept
    merged, added = _combined_evidence(originals, [IMAGING], 4, 9.5, {"stroke"}, all_used)
    assert merged == [] and added == []


def test_personal_diagnosis_question_is_not_retried_even_if_classifier_mistaken():
    result, retriever, _, generator = run(question="How is my stroke diagnosed?")
    assert not result.attempted and result.reason == "personal_context_not_eligible"
    assert not retriever.queries and generator.calls == 0


def test_four_supported_diagnosis_claims_do_not_force_imaging_in_every_condition():
    no_tests = check_output("Stroke diagnosis begins with a medical history and physical examination. [1]",
                            [HISTORY], CONFIG, "answer")
    # Synthetic accepted claims without CT/MRI: the system must not assume
    # every condition needs an imaging test just because the question says diagnosis.
    no_tests.kept = [("Clinical history is reviewed.", [1])] * 4
    result, retriever, _, generator = run(check=no_tests)
    assert not result.attempted
    assert result.reason == "already_detailed"
    assert not retriever.queries and generator.calls == 0
