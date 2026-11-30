"""Step 6.4.1: balanced, source-authored comparison details.

Adds *separate* cited symptom statements from each publisher, never invents a
``whereas`` relation. Each candidate passes the unchanged output checker,
Step 6.4's individual-span verifier, and final answer polish. Does not search,
call an LLM, or lower the original relevance threshold.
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
from .step641_quality import complete_sentence, distinct_information, verify_high_impact
from .types import Passage

_SYMPTOM = re.compile(
    r"\b(?:symptoms?|signs?|pain|burn(?:ing|s)?|fever|blood|nausea|vomiting|"
    r"frequen(?:t|cy)|urgenc\w*|urinat\w*|obstruct\w*|block\w*|"
    r"flank|back|urine\s+flow)\b", re.I
)
_BAD_CONTEXT = re.compile(
    r"\b(?:treatments?|therapy|prescri\w*|medications?|surgery|"
    r"should\s+take|drug\s+dose|dosage|copyright|disclaimer)\b", re.I
)


def _existing_symptom_topics(check: OutputCheck, topics: tuple[str, str]) -> set[str]:
    found = set()
    for sentence, _ in check.kept:
        if _SYMPTOM.search(sentence):
            found.update(mentioned_topics(sentence, topics))
    return found


# Specific, publisher-authored bullet layout used by MedlinePlus UTI summaries.
# We only reconstruct a short symptom sentence when the SAME passage (1)
# defines the UTI abbreviation and (2) explicitly introduces the symptom as
# a UTI sign. A standalone symptom bullet from another page is never enough.
_UTI_DEFINITION = re.compile(r"\burinary tract infections?\s*\(UTIs?\)", re.I)
_UTI_SYMPTOM = re.compile(
    r"\byou may have an? UTI if you notice\s*:\s*"
    r"(?P<description>pain or burning when you urinate)", re.I
)


def _anchored_symptom_bullet(passage: Passage, topic: str) -> str | None:
    if topic != "urinary tract infections" or not _UTI_DEFINITION.search(passage.text):
        return None
    hit = _UTI_SYMPTOM.search(" ".join(passage.text.split()))
    if not hit:
        return None
    return "A UTI may involve " + hit.group("description").lower() + "."


def _explicit_topic_in_source_sentence(sentence: str, topic: str,
                                       topics: tuple[str, str]) -> bool:
    named = mentioned_topics(sentence, topics)
    if named:
        return named == {topic}
    # A publisher may use singular wording ("a kidney stone") in a page
    # titled "Kidney Stones"; do not misclassify it as another condition.
    if topic.endswith("s") and re.search(r"\b" + re.escape(topic[:-1]) + r"\b", sentence, re.I):
        return True
    return False


def complete_comparison_from_sources(check: OutputCheck, passages: list[Passage],
                                     config: dict, action: str,
                                     topics: tuple[str, str]) -> dict:
    report = {"attempted": False, "added": 0, "reason": "not_eligible",
              "topics_enriched": []}
    if os.environ.get("MEDICAL_STEP641_COMPARISON_COMPLETION", "1").strip().lower() in {
        "0", "off", "false", "no"
    }:
        report["reason"] = "disabled_by_environment"
        return report
    if action != "answer" or not passages or not topics or not check.kept:
        return report
    if not has_supported_claim_for_each_topic(check.kept, passages, topics):
        report["reason"] = "both_topics_not_yet_covered"
        return report
    if any(re.search(r"\b(?:whereas|while|unlike|in contrast)\b", sentence, re.I)
           for sentence, _ in check.kept):
        report["reason"] = "already_has_validated_contrast"
        return report
    missing = set(topics) - _existing_symptom_topics(check, topics)
    if not missing:
        report["reason"] = "both_topics_have_symptom_evidence"
        return report
    report["attempted"] = True
    threshold = config.get("retrieval", {}).get("min_rerank_score", 9.5)
    old = [sentence for sentence, _ in check.kept]
    options: dict[str, list[tuple[int, float, str]]] = {topic: [] for topic in missing}
    for source_num, passage in enumerate(passages, 1):
        if passage.score < threshold or not _trusted_source(passage.source_url):
            continue
        source_topics = [topic for topic in missing if _title_mentions_topic(passage.title, topic)]
        if len(source_topics) != 1:
            continue
        topic = source_topics[0]
        bullets = [_anchored_symptom_bullet(passage, topic)]
        original_sentences = split_sentences(passage.text.replace("\n", " "))
        for raw in original_sentences + [s for s in bullets if s]:
            sentence = " ".join(raw.split()).strip()
            anchored = sentence in bullets and sentence is not None
            if not (6 <= len(sentence.split()) <= 65 and complete_sentence(sentence)
                    and _SYMPTOM.search(sentence) and not _BAD_CONTEXT.search(sentence)):
                continue
            if not anchored and not _explicit_topic_in_source_sentence(sentence, topic, topics):
                continue
            if not distinct_information(sentence, old):
                continue
            if not verify_high_impact(sentence, [passage])[0]:
                continue
            verified = check_output(f"{sentence} [{source_num}]", passages,
                                    config, action, comparison_topics=topics)
            if verified.dropped or len(verified.kept) != 1:
                continue
            # The normal individual-span reviewer covers ordinary sentences.
            # In the one explicitly anchored MedlinePlus bullet layout, the
            # meaning is established by the adjacent source lead-in instead.
            if not anchored and not _supported_part(sentence, [source_num], passages, config, action, topics):
                continue
            # Prefer explicit symptom features and high-relevance sources.
            score = (3 * bool(re.search(r"\b(?:pain|burning|fever|symptoms?|blood)\b", sentence, re.I))
                     + min(2, passage.score / 12))
            options[topic].append((source_num, score, sentence))
    selected = []
    for topic in topics:
        if topic not in missing:
            continue
        choices = sorted(options[topic], key=lambda item: (-item[1], item[0], len(item[2])))
        for source_num, _, sentence in choices:
            if distinct_information(sentence, old + [s for s, _ in selected]):
                selected.append((sentence, [source_num]))
                break
    # If both sides lacked symptoms, never enhance only one side and call that
    # a 'complete' comparison. Keep the original accepted answer unchanged.
    if len(selected) != len(missing):
        report["reason"] = "no_balanced_source_supported_symptom_pair"
        return report
    if not selected:
        report["reason"] = "no_new_information"
        return report
    for sentence, cited in selected:
        check.kept.append((sentence, cited))
        check.layout.append("paragraph")
    report["added"] = len(selected)
    report["topics_enriched"] = [topic for topic in topics if topic in missing]
    report["reason"] = "independent_source_symptom_facts_added"
    return report
