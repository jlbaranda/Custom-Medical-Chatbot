"""Step 6.4: bounded, inspectable, source-first diagnosis completion.

Conservative quality augmentation only. Every newly added source chunk must pass
THE EXISTING MedCPT threshold and every newly added answer must pass the
existing output check plus the Step 6.3 individual-span review.

No medical inference from a similarity score. No CUDA, model swap, or database
changes. If evidence cannot be verified, retain the original answer.
"""
from __future__ import annotations

import math
import os
import re
import time
from typing import Any

from .answer_quality import (
    QualityRetry, _INVALID_REASONS, _PERSONAL_CONTEXT,
    _combined_evidence, _topic_terms, diagnostic_test_coverage,
    is_diagnosis_question,
)
from .step63_evidence import candidate_chunks, named_tests, prioritize_verified_candidates
from .step63_quality import _answer_tests, _diagnostic_topic_terms, _evaluate_candidate, _extractive_draft
from .types import Passage

_DIAGNOSTIC_CONTEXT = re.compile(
    r"\b(?:diagnos\w*|imag\w*|scans?|tests?|screen\w*|evaluat\w*|"
    r"measur\w*|detect\w*|examin\w*)\b", re.I
)


def _source_method_names(text: str) -> frozenset[str]:
    """Only tests occurring in a diagnostic sentence, not anywhere in a chunk.

    Chunks may mention a scan under 'treatment', then later mention diagnosis
    of an unrelated disease. Keep the method and clinical relationship local.
    """
    from .generation import split_sentences
    found: set[str] = set()
    for span in split_sentences(text.replace("\n", " ")):
        if _DIAGNOSTIC_CONTEXT.search(span):
            found.update(named_tests(span))
    return frozenset(found)


def _review_ranked(ranked: list[Passage], threshold: float, terms: set[str]) -> list[dict]:
    """In-memory debug metadata only; no query, patient text or source content."""
    eligible = {p.chunk_id for p in prioritize_verified_candidates(ranked, threshold, terms)}
    return [
        {
            "chunk_id": p.chunk_id,
            "score": round(float(p.score), 2),
            "tests": sorted(_source_method_names(p.text)),
            "accepted": p.chunk_id in eligible and bool(_source_method_names(p.text)),
            "reason": ("below_medcpt_threshold" if p.score < threshold else
                       "no_diagnostic_test_in_source_span" if not _source_method_names(p.text) else
                       "topic_or_diagnostic_context_mismatch" if p.chunk_id not in eligible else
                       "eligible"),
        }
        for p in ranked[:12]
    ]


def _safe_rerank(reranker: Any, question: str, candidates: list[Passage]) -> list[Passage]:
    """Bound scoring to real existing candidates; never trust unknown chunk IDs."""
    allowed = {p.chunk_id: p for p in candidates}
    ranked = reranker.rerank(question, candidates)
    result = []
    seen = set()
    for p in ranked:
        if p.chunk_id not in allowed or p.chunk_id in seen or not math.isfinite(p.score):
            continue
        original = allowed[p.chunk_id]
        seen.add(p.chunk_id)
        # Use the original index text, title, URL; only take the scored logit.
        result.append(Passage(original.chunk_id, original.text, original.title,
                              original.publisher, original.source_url, float(p.score)))
    return sorted(result, key=lambda p: -p.score)


def _best_focused(ranked: list[Passage], threshold: float, topic_terms: set[str]) -> list[Passage]:
    passed = prioritize_verified_candidates(ranked, threshold, topic_terms)
    passed = [p for p in passed if _source_method_names(p.text)]
    return sorted(passed, key=lambda p: (-len(_source_method_names(p.text)), -p.score, p.chunk_id))


def _apply_result(report: QualityRetry, method: str, candidate: tuple,
                  originals: list[Passage], merged: list[Passage],
                  baseline_tests: set[str]) -> bool:
    draft, checked, additions, rejections = candidate
    tests = _answer_tests(checked)
    adds_specific = bool(tests - baseline_tests)
    has_more = len(checked.kept) > report.accepted_before
    if not has_more and not adds_specific:
        return False
    report.adopted = True
    report.reason = ("specific_diagnostic_evidence_added" if adds_specific
                     else "more_validated_claims")
    report.method = method
    report.draft = draft
    report.check = checked
    report.passages = merged
    report.accepted_after = len(checked.kept)
    report.diagnostic_tests_after = diagnostic_test_coverage(checked.kept)
    report.specific_tests_after = sorted(tests)
    report.verified_added_claims = additions
    report.rejected_added_claims = rejections
    return True


def retry_step64(*, question: str, passages: list[Passage], original_check: Any,
                 config: dict, action: str, retriever: Any, reranker: Any,
                 generator: Any) -> QualityRetry:
    baseline = _answer_tests(original_check)
    report = QualityRetry(
        accepted_before=len(original_check.kept),
        accepted_after=len(original_check.kept),
        diagnostic_tests_before=diagnostic_test_coverage(original_check.kept),
        diagnostic_tests_after=diagnostic_test_coverage(original_check.kept),
        specific_tests_before=sorted(baseline),
        specific_tests_after=sorted(baseline),
    )
    if os.environ.get("MEDICAL_DIAGNOSIS_RETRY", "1").lower().strip() in {"0", "no", "off", "false"}:
        report.reason = "disabled_by_environment"
        return report
    if action != "answer":
        return report
    if _PERSONAL_CONTEXT.search(question):
        report.reason = "personal_context_not_eligible"
        return report
    if _INVALID_REASONS.intersection(original_check.dropped):
        report.reason = "safety_or_citation_rejection; no_automatic_retry"
        return report
    if not is_diagnosis_question(question):
        from .step63_general_recovery import recover_general_claims
        try:
            return recover_general_claims(question=question, passages=passages,
                                          original_check=original_check, config=config,
                                          action=action, report=report)
        except (RuntimeError, ValueError, TypeError, OSError, KeyError, IndexError) as exc:
            report.reason = f"optional_general_recovery_unavailable:{type(exc).__name__}"
            return report
    if reranker is None or not passages:
        report.reason = "no_reranker_or_evidence"
        return report
    # Step 6.4.1: a cited, already-specific diagnosis answer is not improved
    # by collecting extra tests merely to raise the sentence count. This also
    # avoids another MedCPT call and possibly a Groq request on CPU.
    if (len(original_check.kept) == 2 and baseline and
            diagnostic_test_coverage(original_check.kept) and
            re.search(r"\b(?:physical exam(?:ination)?|medical history|neurological? exam)\b",
                      " ".join(t for t, _ in original_check.kept), re.I)):
        report.reason = "specific_diagnostic_methods_already_supported"
        return report
    if len(original_check.kept) >= 4 or (len(original_check.kept) >= 3 and baseline):
        report.reason = "already_detailed"
        return report
    terms = _diagnostic_topic_terms(question, _topic_terms(question))
    if not terms:
        report.reason = "ambiguous_diagnostic_topic"
        return report
    report.attempted = True
    cfg = config["retrieval"]
    threshold = cfg["min_rerank_score"]  # existing policy; NEVER lower

    try:
        started = time.perf_counter()
        # At most one MedCPT rerank and NO new Ollama embedding when matching
        # candidates already exist. More candidates can cause significant CPU
        # latency due to padding/sequence length; limit is intentional.
        local = candidate_chunks(retriever, passages, terms, limit=8)
        report.local_candidates = len(local)
        report.quality_query_style = "original_user_question"
        if local:
            report.selection_method = "local_index_then_medcpt"
            candidates = local
        else:
            # Only use the slow second embedding when the loaded index contains
            # no matching diagnostic chunks. Never do both routes by default.
            report.selection_method = "focused_vector_then_medcpt"
            if not callable(getattr(retriever, "search", None)):
                report.reason = "no_retrieval_evidence"
                return report
            candidates = retriever.search(question, cfg["candidates"])
        ranked = _safe_rerank(reranker, question, candidates) if candidates else []
        report.local_evidence_review = _review_ranked(ranked, threshold, terms)
        focus = _best_focused(ranked, threshold, terms)
        report.retrieval_ms = round(1000 * (time.perf_counter() - started), 2)
        if not focus:
            report.reason = ("focused_evidence_below_existing_threshold"
                             if ranked and all(p.score < threshold for p in ranked) else
                             "no_new_topic_specific_test_evidence"
                             if ranked else "no_diagnostic_candidates")
            return report
        merged, added = _combined_evidence(passages, focus, cfg["top_k"], threshold,
                                            terms, original_check)
        if not added:
            report.reason = "no_space_for_verified_evidence_or_no_new_chunks"
            return report
        report.added_chunk_ids = added

        # Prefer a short statement from the actual source; do not pay for a
        # second Groq call if the original answer can safely be completed now.
        draft = _extractive_draft(original_check, passages, merged)
        candidate = (_evaluate_candidate(draft, original_check, passages, merged,
                                         config, action, _INVALID_REASONS)
                     if draft else None)
        if candidate and _apply_result(report, "validated_source_excerpts", candidate,
                                       passages, merged, baseline) and (
                                           set(report.specific_tests_after) - baseline):
            report.generation_ms = 0.0
            return report

        # Additional generative attempt only if source extraction did not add
        # a supported named test. A model claim still has to pass BOTH checkers.
        if generator is None or not callable(getattr(generator, "generate", None)):
            report.reason = "no_source_excerpt_and_no_generator"
            return report
        started = time.perf_counter()
        regenerated = generator.generate(question, merged)
        report.generation_ms = round(1000 * (time.perf_counter() - started), 2)
        proposed = _evaluate_candidate(regenerated, original_check, passages, merged,
                                        config, action, _INVALID_REASONS)
        if proposed:
            if _apply_result(report, "regenerated_structured_claims", proposed,
                             passages, merged, baseline):
                return report
        # A non-specific but valid extraction can still be used if a model
        # failed to improve, provided it offers genuinely new cited content.
        if candidate and _apply_result(report, "validated_source_excerpts", candidate,
                                       passages, merged, baseline):
            return report
        report.reason = "no_more_specific_verified_claims"
        return report
    except (RuntimeError, ValueError, TypeError, OSError, TimeoutError, KeyError, IndexError) as exc:
        report.reason = f"optional_retry_unavailable:{type(exc).__name__}"
        return report
