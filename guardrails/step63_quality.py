"""Step 6.3 diagnosis retry: focused index evidence + verified answer completion.

Clinical correctness is NOT inferred from word overlap. This keeps all current
retrieval, citation, dose/personal-claim, and comparison guardrails intact.
The new span-level review is an *additional* hold on proposed retry claims;
it can never turn a rejected output-check claim into an accepted one.
"""
from __future__ import annotations

import os
import time
import re
from collections.abc import Sequence
from typing import Any

from .generation import split_sentences
from .output_check import OutputCheck, check_output
from .types import Passage
from .step63_evidence import candidate_chunks, named_tests, prioritize_verified_candidates
from .step63_claim_review import review_claim, is_novel_claim
from .step641_quality import prepare_source_sentence, complete_sentence, distinct_information




def _diagnostic_topic_terms(question: str, legacy_terms: set[str]) -> set[str]:
    """Handle frequent diagnosis phrasings without guessing a patient condition."""
    if legacy_terms:
        return legacy_terms
    patterns = (
        r"^\s*what\s+(?:specific\s+)?tests?\s+(?:can\s+|help\s+)?(?:doctors?\s+)?diagnos(?:e|ing)\s+(?P<topic>[^?]+)",
        r"^\s*how\s+(?:do|does)\s+(?:doctors?|clinicians?|providers?)\s+diagnos(?:e|ing)\s+(?P<topic>[^?]+)",
        r"^\s*(?:which|what)\s+diagnostic\s+tests?\s+(?:are\s+used\s+)?for\s+(?P<topic>[^?]+)",
    )
    from .normalize import content_tokens
    for pattern in patterns:
        match = re.search(pattern, question, re.I)
        if match:
            phrase = re.sub(r"^(?:a|an|the)\s+", "", match.group("topic"), flags=re.I).strip()
            terms = set(content_tokens(phrase))
            if 1 <= len(terms) <= 5:
                return terms
    return set()

def _answer_tests(check: OutputCheck) -> set[str]:
    return set().union(*(named_tests(text) for text, _ in check.kept)) if check.kept else set()


def _remap_original(check: OutputCheck, old: Sequence[Passage], merged: Sequence[Passage]) -> list[str]:
    by_id = {p.chunk_id: i for i, p in enumerate(merged, 1)}
    saved = []
    for text, citations in check.kept:
        mapped = []
        for number in citations:
            if not 1 <= number <= len(old):
                raise ValueError("invalid original citation")
            found = by_id.get(old[number - 1].chunk_id)
            if found is None:
                raise ValueError("original cited evidence not preserved")
            mapped.append(found)
        if mapped:
            saved.append(f"{text} " + "".join(f"[{i}]" for i in dict.fromkeys(mapped)))
    return saved


def _vet_and_merge(original_check: OutputCheck, originals: list[Passage],
                   proposed: OutputCheck, merged: list[Passage], config: dict,
                   action: str) -> tuple[str, OutputCheck, int, int]:
    """Add only distinct, source-local verified claims; re-run the full gate."""
    lines = _remap_original(original_check, originals, merged)
    seen = [text for text, _ in original_check.kept]
    approved = rejected = 0
    for text, citations in proposed.kept:
        if not citations or not is_novel_claim(text, seen):
            continue
        if not all(1 <= n <= len(merged) for n in citations):
            rejected += 1
            continue
        verdict = review_claim(text, [merged[n - 1] for n in citations])
        if not verdict["verified"]:
            rejected += 1
            continue
        lines.append(text + " " + "".join(f"[{n}]" for n in dict.fromkeys(citations)))
        seen.append(text)
        approved += 1
    draft = "\n\n".join(lines)
    verified = check_output(draft, merged, config, action) if draft else OutputCheck()
    return draft, verified, approved, rejected


def _extractive_draft(original_check: OutputCheck, originals: list[Passage],
                      merged: list[Passage], *, max_sentences: int = 5) -> str:
    """Prefer short, literal topic-specific sentences naming concrete tests."""
    lines = _remap_original(original_check, originals, merged)
    old_text = [text for text, _ in original_check.kept]
    originals_ids = {p.chunk_id for p in originals}
    options = []
    for index, passage in enumerate(merged, 1):
        for sentence in split_sentences(passage.text.replace("\n", " ")):
            sentence = prepare_source_sentence(sentence)
            if not complete_sentence(sentence) or not 6 <= len(sentence.split()) <= 75:
                continue
            if not named_tests(sentence):
                continue
            if re.search(r"\b(?:you should|take\s+\d+|copyright|disclaimer)\b|https?://", sentence, re.I):
                continue
            if sentence[-1:] not in (".", "!", "?"):
                continue
            if (not is_novel_claim(sentence, old_text) or
                    not distinct_information(sentence, old_text)):
                continue
            rank = 4 * len(named_tests(sentence)) + 2 * (passage.chunk_id not in originals_ids)
            rank += bool(re.search(r"\bdiagnos|\bimag|\btest", sentence, re.I))
            options.append((-rank, index, sentence))
    options.sort(key=lambda row: (row[0], row[1]))
    for _, index, sentence in options:
        if len(lines) >= max_sentences:
            break
        if (not is_novel_claim(sentence, old_text) or
                not distinct_information(sentence, old_text)):
            continue
        lines.append(f"{sentence} [{index}]")
        old_text.append(sentence)
    return "\n\n".join(lines)


def _evaluate_candidate(draft: str, original_check: OutputCheck,
                        original_passages: list[Passage], merged: list[Passage],
                        config: dict, action: str, invalid_reasons: set[str]):
    preliminary = check_output(draft, merged, config, action)
    if invalid_reasons.intersection(preliminary.dropped):
        return None
    completed, check, approved, rejected = _vet_and_merge(
        original_check, original_passages, preliminary, merged, config, action)
    if invalid_reasons.intersection(check.dropped):
        return None
    return completed, check, approved, rejected


def retry_step63(*, question: str, passages: list[Passage],
                 original_check: OutputCheck, config: dict, action: str,
                 retriever: Any, reranker: Any, generator: Any):
    """Step 6.4 bounded, evidence-first retry (no second search on local failure)."""
    from .step64_diagnosis import retry_step64
    return retry_step64(
        question=question, passages=passages, original_check=original_check,
        config=config, action=action, retriever=retriever,
        reranker=reranker, generator=generator,
    )
