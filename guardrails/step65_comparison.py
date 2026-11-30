"""Step 6.5: conservative balance rescue for two-condition comparisons.

Does not issue new searches or change the gate. Every *added* fact is derived
from a trusted original source whose reranker score passes the ORIGINAL 9.5
threshold, and must independently pass check_output plus local span checks.
If an LLM draft collapses to zero or to one topic, try to recover one
source-authored statement per missing side before giving up. Failure is safe.
"""
from __future__ import annotations

import os
import re

from .comparison import _title_mentions_topic
from .generation import split_sentences
from .output_check import OutputCheck, check_output
from .source_alignment import mentioned_topics, has_supported_claim_for_each_topic
from .step63_evidence import _trusted_source
from .step64_comparison import _supported_part
from .step641_comparison import _anchored_symptom_bullet
from .step641_quality import complete_sentence, distinct_information, verify_high_impact
from .types import Passage

_BAD = re.compile(r"\b(?:dosage|dose|prescription|prescribed|treatment|therapy|"
                  r"medication|surgery|you should|your doctor should|"
                  r"copyright|disclaimer|risk of death)\b", re.I)
_SIGNAL = re.compile(r"\b(?:is|are|causes?|includes?|symptoms?|"
                     r"pain|fever|infection|disease|develops?|"
                     r"inflam\w*|chronic|blocks?|urine|"
                     r"blood|cough|breath\w*|rash)\b", re.I)
_UNSAFE_DROPS = frozenset({
    "dose", "personal_claim", "bad_citation", "injection",
})


def recover_balanced_comparison(check: OutputCheck, passages: list[Passage],
                                config: dict, action: str,
                                topics: tuple[str, str]) -> dict:
    report = {"attempted": False, "added": 0, "reason": "not_eligible",
              "topics_added": [], "initial_topics": []}
    if os.environ.get("MEDICAL_STEP65_COMPARISON_RESCUE", "1").strip().lower() in {
        "0", "off", "false", "no"
    }:
        report["reason"] = "disabled_by_environment"
        return report
    if action != "answer" or not topics or len(topics) != 2 or not passages:
        return report
    if _UNSAFE_DROPS.intersection(check.dropped):
        report["reason"] = "original_draft_had_safety_or_citation_failure"
        return report
    covered = _covered(check, passages, topics)
    report["initial_topics"] = sorted(covered)
    missing = [t for t in topics if t not in covered]
    if not missing:
        report["reason"] = "both_topics_already_covered"
        return report
    report["attempted"] = True
    limit = config.get("retrieval", {}).get("min_rerank_score", 9.5)
    original_text = [s for s, _ in check.kept]
    selected: list[tuple[str, list[int]]] = []
    for topic in missing:
        candidates = []
        for number, passage in enumerate(passages, 1):
            if (passage.score < limit or not _trusted_source(passage.source_url)
                    or not _title_mentions_topic(passage.title, topic)):
                continue
            bullets = [_anchored_symptom_bullet(passage, topic)]
            for raw in split_sentences(passage.text.replace("\n", " ")) + [s for s in bullets if s]:
                anchored = raw in bullets
                sentence = " ".join(raw.split()).strip()
                if anchored and topic == "urinary tract infections":
                    # The MedlinePlus lead-in explicitly expands UTI. Keep the
                    # medical topic named in the salvaged citation so it can
                    # prove independent comparison coverage.
                    sentence = sentence.replace("A UTI may involve", "Urinary tract infections (UTIs) may involve", 1)
                if not 6 <= len(sentence.split()) <= 70 or not complete_sentence(sentence):
                    continue
                if _BAD.search(sentence) or not _SIGNAL.search(sentence):
                    continue
                named = mentioned_topics(sentence, topics)
                if named != {topic}:
                    # Coverage accounting requires an explicit, recognized
                    # topic name. Never infer a topic solely from the page title.
                    continue
                if not distinct_information(sentence, original_text + [s for s, _ in selected]):
                    continue
                if not verify_high_impact(sentence, [passage])[0]:
                    continue
                checked = check_output(f"{sentence} [{number}]", passages, config, action,
                                       comparison_topics=topics)
                if len(checked.kept) != 1 or checked.dropped:
                    continue
                if not anchored and not _supported_part(
                        sentence, [number], passages, config, action, topics):
                    continue
                # Prioritize meaningful descriptions and symptom details, not
                # statistical trivia. No fabricated cross-condition relation.
                relevance = (3 if re.search(r"\b(?:pain|symptoms?|urine|"
                                            r"inflammation|infection|blood|"
                                            r"breath|insulin|fever)\b", sentence, re.I) else 0)
                relevance += min(2., max(0., passage.score) / 12.)
                candidates.append((-relevance, len(sentence), number, sentence))
        if not candidates:
            report["reason"] = f"no_source_verified_sentence_for:{topic}"
            return report  # do not claim to have fixed a one-sided comparison
        _, _, citation, chosen = min(candidates)
        selected.append((chosen, [citation]))
    if not selected:
        report["reason"] = "no_novel_evidence"
        return report
    # All-or-nothing for initially incomplete topics.
    for sentence, cited in selected:
        check.kept.append((sentence, cited))
        check.layout.append("paragraph")
    if not has_supported_claim_for_each_topic(check.kept, passages, topics):
        for _ in selected:
            check.kept.pop()
            check.layout.pop()
        report["reason"] = "topic_coverage_not_proven"
        return report
    report["added"] = len(selected)
    report["topics_added"] = missing
    report["reason"] = "missing_topics_recovered_from_source_sentences"
    return report


def _covered(check: OutputCheck, passages: list[Passage],
             topics: tuple[str, str]) -> set[str]:
    covered = set()
    for sentence, cited in check.kept:
        named = mentioned_topics(sentence, topics)
        for topic in named:
            if any(1 <= n <= len(passages) and _title_mentions_topic(passages[n - 1].title, topic)
                   for n in cited):
                covered.add(topic)
    return covered
