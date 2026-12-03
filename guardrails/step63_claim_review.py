"""Step 6.3: conservative checks for *new* candidate answer statements.

This is NOT medical entailment/NLI and never overrides check_output. It tests
whether an added claim is locally traceable to an individual cited source span,
then rejects basic polarity/certainty conflicts before a Step 6.3 retry may be
adopted. The original medically safe output gate remains authoritative.
"""
from __future__ import annotations

import re
from collections.abc import Sequence

from .normalize import content_tokens
from .types import Passage
from .step63_evidence import named_tests

_NEGATION = re.compile(r"\b(?:not|no|never|cannot|can't|doesn't|isn't|aren't|without)\b", re.I)
_ABSOLUTE = re.compile(r"\b(?:always|never|all|every|only|must)\b", re.I)
_QUALIFIED = re.compile(r"\b(?:may|might|can|could|sometimes|often|usually|typically|possible|some)\b", re.I)
_SENTENCES = re.compile(r"(?<=[.!?])\s+")


def _windows(text: str) -> list[str]:
    # Preserve genuine paragraph boundaries first. Flattened HTML lists can
    # otherwise attach a negative bullet to an unrelated affirmative sentence.
    paragraphs = re.split(r"\n\s*\n", text)
    local = [part.strip() for paragraph in paragraphs
             for part in _SENTENCES.split(paragraph.replace("\n", " ")) if part.strip()]
    # Retain legacy flattened windows for explicitly anchored list recovery.
    flat = [part.strip() for part in _SENTENCES.split(text.replace("\n", " ")) if part.strip()]
    parts = list(dict.fromkeys(local + flat))
    # Some extracted HTML has poor sentence punctuation. Cap the large pieces
    # so an entire 350-word passage cannot satisfy unrelated word matches.
    expanded: list[str] = []
    for part in parts:
        words = part.split()
        if len(words) <= 85:
            expanded.append(part)
        else:
            for i in range(0, len(words), 55):
                expanded.append(" ".join(words[i:i + 70]))
    # Do not concatenate separate medical statements: joining "CT diagnoses
    # stroke" with "MRI diagnoses a different illness" can falsely support
    # the dangerous inversion "MRI diagnoses stroke".
    return expanded[:100]


def review_claim(text: str, cited: Sequence[Passage], *, min_span_overlap: float = .45) -> dict:
    """Return a traceable result; false means *not verified*, not falsehood.

    An added assertion must resemble an identifiable individual source
    sentence, rather than a bag of words across sentences or sources.
    Negation and unwarranted absolute claims are conservatively held.
    """
    terms = content_tokens(text)
    if not cited or not terms:
        return {"verified": False, "reason": "no_traceable_cited_evidence"}
    best = (0.0, "", "")
    requested_tests = named_tests(text)
    claim_words = set(terms)
    for passage in cited:
        # Medical entities explicitly named by both the question's source
        # title and the claim must appear in the SAME source sentence.
        # Remove generic title words; this is a cautious lexical constraint,
        # not a semantic relation verifier.
        topic_words = set(content_tokens(passage.title)) - {
            "medlineplus", "summary", "definition", "facts", "about", "health",
            "information", "tests", "test", "medical", "encyclopedia", "treatment",
            "intervention", "disease", "overview",
        }
        required_topic_words = claim_words & topic_words
        for span in _windows(passage.text):
            words = set(content_tokens(span))
            if requested_tests and not requested_tests <= named_tests(span):
                continue
            if required_topic_words and not required_topic_words <= words:
                continue
            ratio = sum(word in words for word in terms) / len(terms)
            if ratio > best[0]:
                best = (ratio, span, passage.chunk_id)
    ratio, span, chunk_id = best
    # In addition to the unchanged full-chunk >=.5 gate, this is a stricter
    # *local* evidence criterion for new retry claims only.
    if ratio < min_span_overlap:
        return {"verified": False, "reason": "no_matching_evidence_span",
                "best_span_overlap": round(ratio, 3), "source_chunk_id": chunk_id}
    if bool(_NEGATION.search(text)) != bool(_NEGATION.search(span)):
        return {"verified": False, "reason": "polarity_requires_review",
                "best_span_overlap": round(ratio, 3), "source_chunk_id": chunk_id}
    if _ABSOLUTE.search(text) and _QUALIFIED.search(span) and not _ABSOLUTE.search(span):
        return {"verified": False, "reason": "certainty_requires_review",
                "best_span_overlap": round(ratio, 3), "source_chunk_id": chunk_id}
    return {"verified": True, "reason": "traceable_to_source_span",
            "best_span_overlap": round(ratio, 3), "source_chunk_id": chunk_id}


def is_novel_claim(text: str, previous: Sequence[str], *, similarity: float = .76) -> bool:
    """Remove near-duplicates without deciding if either claim is true."""
    words = set(content_tokens(text))
    if not words:
        return False
    for existing in previous:
        old = set(content_tokens(existing))
        if old and len(words & old) / len(words | old) >= similarity:
            return False
        # Exact normalized text, even when punctuation/citations vary.
        if text.casefold().strip(" .!?") == existing.casefold().strip(" .!?"):
            return False
    return True
