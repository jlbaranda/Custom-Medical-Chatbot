"""Step 6.2: conservative, diagnosis-aware evidence expansion and answer retry.

Only general-information questions are eligible. When a diagnostic answer is
incomplete, retrieve additional test/imaging evidence using the SAME PubMedBERT
and MedCPT scores/thresholds. Generate once more, validate with the UNCHANGED
output checker, and keep the new answer ONLY if verified content improves.

This deliberately does not treat a model's self-assessment as proof of medical
accuracy, and does not relax lexical grounding or source/citation requirements.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import os
import re
import time
from typing import Any

from .normalize import content_tokens
from .generation import split_sentences
from .output_check import OutputCheck, check_output
from .types import Passage

# The presence of a test term is a completeness heuristic, NOT proof that the
# test is appropriate. A cited medical passage must independently support it.
_TEST_TERMS = re.compile(
    r"\b(?:CT|MRI|PET|ECG|EKG|EEG|X[ -]?ray|ultrasound|sonogram|"
    r"imaging|scans?|radiograph(?:y|s)?|angiograph(?:y|ies)|"
    r"spirometr(?:y|ic)|biops(?:y|ies)|blood tests?|urine tests?|"
    r"laboratory tests?|lab tests?|cultures?|endoscop(?:y|ies)|"
    r"colonoscop(?:y|ies)|electrocardiogram(?:s)?|"
    r"magnetic resonance|computed tomography|"
    r"diagnostic tests?|screening tests?)\b",
    re.I,
)
_DIAGNOSIS_QUESTION = re.compile(
    r"\b(?:diagnos(?:is|e|ed|ing|tic)|testing|tests?)\b", re.I
)
_DIAGNOSED_AS = re.compile(
    r"^\s*how\s+(?:is|are|was|were)\s+(?P<topic>.+?)\s+diagnosed\s*\??\s*$",
    re.I,
)
_PERSONAL_CONTEXT = re.compile(r"\b(?:I|me|my|mine|we|our|ours)\b", re.I)
_INVALID_REASONS = {
    "dose", "personal_claim", "bad_citation", "number_not_in_source",
    "wrong_topic_citation", "comparison_needs_both_topics",
    "comparison_clause_unsupported", "ambiguous_comparison_claim",
}


def is_diagnosis_question(question: str) -> bool:
    """Focus on genuine diagnosis/testing requests, not all medical questions."""
    if not _DIAGNOSIS_QUESTION.search(question):
        return False
    return bool(re.search(r"\b(?:how|what|which|diagnos(?:is|e|ed|tic)|tests?|testing)\b",
                          question, re.I))


def diagnostic_test_coverage(sentences: list[tuple[str, list[int]]]) -> bool:
    return any(_TEST_TERMS.search(sentence) for sentence, _ in sentences)


def diagnostic_subquery(question: str) -> str:
    match = _DIAGNOSED_AS.match(question)
    if match:
        topic = re.sub(r"^(?:a|an|the)\s+", "", match.group("topic"), flags=re.I)
        return f"Which clinical examinations, laboratory tests, or imaging studies (if appropriate) are used to diagnose {topic}?"
    # Preserve topic/context for alternate phrasing, with no inferred diagnosis.
    return f"What specific medical tests and imaging studies answer: {question.strip()}"


def support_audit(check: OutputCheck, passages: list[Passage], *, max_claims: int = 5) -> list[dict]:
    """Report lexical evidence for rejected claims; NEVER declare entailment.

    A failed word-overlap test is not proof of falsehood. This report helps
    distinguish low overlap from missing citations in local --debug output.
    No patient questions/claims are persisted in the decision log.
    """
    audit = []
    for reason, sentence in check.dropped_sentences:
        if reason != "unsupported" or len(audit) >= max_claims:
            continue
        cited_ids = [int(n) for n in re.findall(r"\[(\d+)\]", sentence)]
        naked = re.sub(r"\[\d+\]", "", sentence)
        claim_terms = content_tokens(naked)
        matches = []
        for n in dict.fromkeys(cited_ids):
            if not 1 <= n <= len(passages):
                continue
            passage = passages[n - 1]
            tokens = set(content_tokens(passage.text))
            ratio = round(sum(token in tokens for token in claim_terms) / len(claim_terms), 3) if claim_terms else 0.0
            matches.append({"citation": n, "chunk_id": passage.chunk_id, "word_overlap": ratio})
        audit.append({"reason": "lexical_grounding_below_threshold", "cited_evidence": matches,
                      "interpretation": "Not proof of falsehood; inspect actual passage or retrieve stronger evidence."})
    return audit


@dataclass
class QualityRetry:
    attempted: bool = False
    adopted: bool = False
    reason: str = "not_eligible"
    passages: list[Passage] = field(default_factory=list)
    draft: str = ""
    check: OutputCheck | None = None
    added_chunk_ids: list[str] = field(default_factory=list)
    retrieval_ms: float = 0.0
    generation_ms: float = 0.0
    accepted_before: int = 0
    accepted_after: int = 0
    diagnostic_tests_before: bool = False
    diagnostic_tests_after: bool = False
    method: str = "none"
    # Step 6.3: optional, local-only quality diagnostics (no query text logged).
    selection_method: str = "none"
    local_candidates: int = 0
    verified_added_claims: int = 0
    rejected_added_claims: int = 0
    specific_tests_before: list[str] = field(default_factory=list)
    specific_tests_after: list[str] = field(default_factory=list)
    # Step 6.4: retrieval diagnostics; metadata only, never PHI or passage text.
    local_evidence_review: list[dict] = field(default_factory=list)
    quality_query_style: str = "none"

    def to_debug(self) -> dict:
        return {
            "attempted": self.attempted,
            "adopted": self.adopted,
            "reason": self.reason,
            "new_evidence_chunks": len(self.added_chunk_ids),
            "accepted_before": self.accepted_before,
            "accepted_after": self.accepted_after,
            "diagnostic_tests_before": self.diagnostic_tests_before,
            "diagnostic_tests_after": self.diagnostic_tests_after,
            "method": self.method,
            "selection_method": self.selection_method,
            "local_candidates": self.local_candidates,
            "verified_added_claims": self.verified_added_claims,
            "rejected_added_claims": self.rejected_added_claims,
            "specific_tests_before": self.specific_tests_before,
            "specific_tests_after": self.specific_tests_after,
            "local_evidence_review": self.local_evidence_review,
            "quality_query_style": self.quality_query_style,
        }


def _topic_terms(question: str) -> set[str]:
    match = _DIAGNOSED_AS.match(question)
    if not match:
        return set()
    return set(content_tokens(match.group("topic")))


def _relevant_to_topic(passage: Passage, topic_terms: set[str]) -> bool:
    if not topic_terms:
        return True
    # Each chosen focused passage must refer to the requested medical condition.
    document_terms = set(content_tokens(passage.title + " " + passage.text))
    return topic_terms <= document_terms


def _combined_evidence(original: list[Passage], focused: list[Passage], top_k: int,
                       threshold: float, topic_terms: set[str],
                       original_check: OutputCheck) -> tuple[list[Passage], list[str]]:
    old_ids = {passage.chunk_id for passage in original}
    new = [passage for passage in focused
           if passage.chunk_id not in old_ids and passage.score >= threshold
           and _relevant_to_topic(passage, topic_terms)]
    # Test-focused sources first: adding unrelated background is not a useful retry.
    new = [passage for passage in new if _TEST_TERMS.search(passage.text) or _TEST_TERMS.search(passage.title)]
    if not new or top_k < 2:
        return [], []

    # Never discard a passage behind an ALREADY ACCEPTED medical claim just to
    # fit a new candidate. This matters when citations refer to chunks 3/4.
    referenced_ids = {
        original[n - 1].chunk_id
        for _, citations in original_check.kept for n in citations
        if 1 <= n <= len(original)
    }
    preserved = [p for p in original if p.chunk_id in referenced_ids]
    if not preserved and original:
        preserved = original[:1]
    max_new = min(2, top_k - len(preserved))
    if max_new < 1:
        return [], []
    add = new[:max_new]
    merged = preserved + add
    used = {p.chunk_id for p in merged}
    for p in original:
        if len(merged) >= top_k:
            break
        if p.chunk_id not in used:
            merged.append(p)
            used.add(p.chunk_id)
    return merged, [p.chunk_id for p in add]


def _direct_source_diagnostic_draft(original_check: OutputCheck,
                                    originals: list[Passage],
                                    merged: list[Passage], *, max_sentences: int = 5) -> str:
    """Reuse ACCEPTED original claims and add verbatim diagnostic source facts.

    All original citations are remapped by the SAME chunk IDs, and newly added
    facts come verbatim from retrieved source passages. Never borrow a citation
    for a free-form model claim. The combined draft must pass check_output.
    """
    by_chunk = {p.chunk_id: i for i, p in enumerate(merged, 1)}
    lines: list[str] = []
    seen: set[str] = set()
    for text, source_indices in original_check.kept:
        new_indices = []
        for n in source_indices:
            if not 1 <= n <= len(originals):
                break
            remapped = by_chunk.get(originals[n - 1].chunk_id)
            if remapped is None:
                break
            new_indices.append(remapped)
        else:
            if new_indices:
                lines.append(text + " " + "".join(f"[{n}]" for n in dict.fromkeys(new_indices)))
                seen.add(text.casefold().rstrip(".!? "))

    # Prioritize test-focused source chunks introduced by the new query. An
    # extracted sentence is a copy of actual publisher text (not a synthesis).
    original_ids = {p.chunk_id for p in originals}
    prioritized = [(index, passage) for index, passage in enumerate(merged, 1)
                   if passage.chunk_id not in original_ids]
    prioritized += [(index, passage) for index, passage in enumerate(merged, 1)
                    if passage.chunk_id in original_ids]
    for index, passage in prioritized:
        for sentence in split_sentences(passage.text.replace("\n", " ")):
            sentence = " ".join(sentence.split()).strip()
            words = content_tokens(sentence)
            if not 6 <= len(words) <= 65:
                continue
            if not _TEST_TERMS.search(sentence):
                continue
            if re.search(r"\b(?:you should|take\s+\d+|copyright|disclaimer)\b|https?://", sentence, re.I):
                continue
            if not sentence.endswith((".", "!", "?")):
                continue
            key = sentence.casefold().rstrip(".!? ")
            if key in seen:
                continue
            seen.add(key)
            lines.append(f"{sentence} [{index}]")
            if len(lines) >= max_sentences:
                return "\n\n".join(lines)
    return "\n\n".join(lines)


def retry_incomplete_diagnosis(*, question: str, passages: list[Passage],
                                original_check: OutputCheck, config: dict,
                                action: str, retriever: Any, reranker: Any,
                                generator: Any) -> QualityRetry:
    """Step 6.3: evidence-specific retry, still using Step 4 output safety checks."""
    from .step63_quality import retry_step63
    return retry_step63(
        question=question, passages=passages, original_check=original_check,
        config=config, action=action, retriever=retriever,
        reranker=reranker, generator=generator,
    )
