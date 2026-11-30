"""Conservative recovery when a supported, nonpersonal info answer is fully filtered.

Never guesses or manufactures citations. Uses directly extracted source sentences,
then sends them through the normal output checker. Comparison recovery is disabled.
"""
from __future__ import annotations

import re
from .generation import split_sentences
from .normalize import content_tokens
from .types import Passage

_ASPECTS = (
    (re.compile(r"\b(?:diagnos\w*|test\w*|screen\w*|detect\w*)\b", re.I),
     re.compile(r"\b(?:diagnos\w*|test\w*|spirometry|examin\w*|screen\w*|detect\w*)\b", re.I)),
    (re.compile(r"\b(?:symptom\w*|signs?)\b", re.I),
     re.compile(r"\b(?:symptom\w*|signs?|wheez\w*|cough\w*|pain|fever|fatigue)\b", re.I)),
    (re.compile(r"\b(?:caus\w*|trigger\w*|risk factors?)\b", re.I),
     re.compile(r"\b(?:caus\w*|trigger\w*|risk|expos\w*|increas\w*|result\w*)\b", re.I)),
    (re.compile(r"\b(?:prevent\w*|avoid\w*)\b", re.I),
     re.compile(r"\b(?:prevent\w*|avoid\w*|protect\w*|reduc\w*)\b", re.I)),
)


def extract_supported_candidates(question: str, passages: list[Passage], *, max_sentences: int = 3) -> str:
    """Return independently cited verbatim-ish excerpts, not a new model claim.

    No text transformation beyond whitespace/line joining, so an individual
    excerpt must be validated and attributed to its own passage downstream.
    """
    q = set(content_tokens(question))
    if not q:
        return ""
    aspect = next((source for ask, source in _ASPECTS if ask.search(question)), None)
    candidates: list[tuple[float, int, str]] = []
    for number, passage in enumerate(passages, 1):
        for sentence in split_sentences(passage.text.replace("\n", " ")):
            words = set(content_tokens(sentence))
            if not 6 <= len(words) <= 65:
                continue
            shared = q & words
            # A named disease alone must not be enough to fabricate an answer.
            if len(shared) < (2 if len(q) >= 2 else 1):
                continue
            if aspect is not None and not aspect.search(sentence):
                continue
            if re.search(r"https?://|copyright|disclaimer|all rights reserved", sentence, re.I):
                continue
            score = len(shared) / len(q) + 0.03 * len(shared)
            candidates.append((score, number, sentence.strip()))
    candidates.sort(key=lambda row: (-row[0], row[1], row[2]))
    chosen: list[str] = []
    seen: set[str] = set()
    for _, number, sentence in candidates:
        key = sentence.casefold()
        if key in seen:
            continue
        seen.add(key)
        chosen.append(f"{sentence} [{number}]")
        if len(chosen) >= max_sentences:
            break
    return "\n\n".join(chosen)
