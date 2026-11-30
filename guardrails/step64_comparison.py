"""Step 6.4: conservative comparison clause validation and recovery.

Each side of a proposed two-condition contrast must have localized support in
one of ITS OWN cited publisher sentences. Rejected contrasts can contribute
individually supported halves, but never an invented relation or new citation.
The existing citation, dose, number and comparison checks remain mandatory.
"""
from __future__ import annotations

import os
import re

from .output_check import OutputCheck, check_output
from .source_alignment import mentioned_topics
from .comparison import _title_mentions_topic
from .step63_claim_review import is_novel_claim, review_claim
from .step63_evidence import _trusted_source
from .types import Passage

_REFS = re.compile(r"\[(\d+)\]")
_SPLIT = re.compile(r"\s*,?\s*\b(?:whereas|while|but)\b\s*,?\s*", re.I)


def _parse_contrast(raw: str, cited: list[int], passages: list[Passage],
                    topics: tuple[str, str]) -> list[tuple[str, list[int]]] | None:
    if not cited or any(not 1 <= n <= len(passages) for n in cited):
        return None
    plain = _REFS.sub("", raw).strip().rstrip(".!? ")
    pieces = _SPLIT.split(plain, maxsplit=1)
    if len(pieces) != 2 or len(mentioned_topics(plain, topics)) != 2:
        return None
    result: list[tuple[str, list[int]]] = []
    seen = set()
    for piece in pieces:
        named = mentioned_topics(piece, topics)
        if len(named) != 1:
            return None
        topic = next(iter(named))
        if topic in seen:
            return None
        seen.add(topic)
        same_topic = [n for n in cited
                      if _title_mentions_topic(passages[n - 1].title, topic)
                      and _trusted_source(passages[n - 1].source_url)]
        if not same_topic:
            return None
        sentence = piece.strip(" ,;:")
        if not sentence:
            return None
        result.append((sentence[0].upper() + sentence[1:] + ".", same_topic))
    return result


def _supported_part(sentence: str, cites: list[int], passages: list[Passage],
                    config: dict, action: str, topics: tuple[str, str]) -> bool:
    draft = sentence + " " + "".join(f"[{n}]" for n in cites)
    checked = check_output(draft, passages, config, action, comparison_topics=topics)
    if len(checked.kept) != 1 or checked.dropped:
        return False
    # Superlatives and exclusive/absolute qualifiers require the wording to
    # actually appear in a cited source, not just a high overall word overlap.
    qualifiers = re.findall(r"\b(?:primarily|biggest|greatest|only|always|never)\b", sentence, re.I)
    if qualifiers:
        source_text = " ".join(passages[n - 1].text for n in cites).lower()
        if any(not re.search(r"\b" + re.escape(q.lower()) + r"\b", source_text)
               for q in qualifiers):
            return False
    # A stricter, *individual-sentence* lexical check for salvaged content.
    # Bag-of-words across the whole article is not enough. This is NOT NLI.
    return review_claim(sentence, [passages[n - 1] for n in cites],
                        min_span_overlap=.70)["verified"]


def recover_comparison_clauses(check: OutputCheck, passages: list[Passage],
                               config: dict, action: str,
                               topics: tuple[str, str]) -> dict:
    report = {"attempted": False, "added": 0, "removed": 0,
              "reason": "no_eligible_contrast"}
    if os.environ.get("MEDICAL_STEP64_COMPARISON_REVIEW", "1").lower().strip() in {
        "0", "false", "off", "no"
    }:
        report["reason"] = "disabled_by_environment"
        return report
    if action != "answer" or not topics or not passages:
        return report

    # Check accepted explicit contrasts against source-local evidence too. The
    # original word-overlap checker can sometimes accept an invented appended
    # clause because enough other words appear elsewhere in a long passage.
    # Keep medically supported contrasts; hold unverifiable ones for review.
    withheld = []
    kept = []
    layouts = []
    for i, (sentence, cites) in enumerate(check.kept):
        split = _parse_contrast(sentence, cites, passages, topics)
        if split and not all(_supported_part(s, ids, passages, config, action, topics)
                             for s, ids in split):
            withheld.append(("comparison_span_not_verified",
                             sentence + " " + "".join(f"[{n}]" for n in cites)))
            report["removed"] += 1
        else:
            kept.append((sentence, cites))
            layouts.append(check.layout[i] if i < len(check.layout) else "paragraph")
    if withheld:
        check.kept[:] = kept
        check.layout[:] = layouts
        for reason, raw in withheld:
            check.drop(reason, raw)

    declined = [(reason, raw) for reason, raw in check.dropped_sentences
                if reason in {"comparison_clause_unsupported", "comparison_span_not_verified"}]
    if not declined:
        return report
    report["attempted"] = True
    seen = [text for text, _ in check.kept]
    recovered: list[tuple[str, list[int]]] = []
    for _, raw in declined[:3]:
        citations = list(dict.fromkeys(int(n) for n in _REFS.findall(raw)))
        parsed = _parse_contrast(raw, citations, passages, topics)
        if not parsed:
            continue
        for sentence, cites in parsed:
            if not is_novel_claim(sentence, seen):
                continue
            if not _supported_part(sentence, cites, passages, config, action, topics):
                continue
            recovered.append((sentence, cites))
            seen.append(sentence)
    for sentence, cites in recovered:
        check.kept.append((sentence, cites))
        check.layout.append("paragraph")
    report["added"] = len(recovered)
    report["reason"] = ("verified_one_topic_claims_recovered" if recovered
                        else "split_clauses_not_independently_supported")
    return report
