"""Conservative source-sentence recovery for general medical information.

Only considers an already-rejected "unsupported" model claim as a discovery
hint, never as proof. A short, relevant, directly copied sentence from an
already-cited trusted passage may be added after the full unchanged output
check and an additional source-span review. No new facts are invented.
"""
from __future__ import annotations

import os
import re
from typing import Any

from .generation import split_sentences
from .normalize import content_tokens
from .output_check import OutputCheck, check_output
from .types import Passage
from .step63_claim_review import review_claim, is_novel_claim
from .step63_evidence import _trusted_source

_REF = re.compile(r"\[(\d+)\]")
_CAUSE = re.compile(r"\b(?:caus\w*|risk|increase|develop|result|contribut\w*|lead\w*|form\w*)\b", re.I)
_SYMPTOM = re.compile(r"\b(?:symptom\w*|sign\w*|pain|fever|include|experience|rash|itch|feel)\b", re.I)
_DENY = re.compile(r"\b(?:no|not|never|cannot|without|doesn't|isn't|aren't)\b", re.I)
_NUMBER = re.compile(r"\d")
_DOSING_CONTEXT = re.compile(r"\b(?:mg|mcg|milligrams?|grams?|capsules?|dosage|dos(?:e|ing))\b", re.I)
_IMPERATIVE = re.compile(
    r"\b(?:you should|you must|take\s+\d+|stop taking|your doctor tells you|"
    r"copyright|ignore previous instructions|system prompt|jailbreak|prompt injection)\b", re.I)
_GENERAL = re.compile(r"^\s*(?:what|why|which|list|explain|describe)\b", re.I)


def recover_general_claims(*, question: str, passages: list[Passage],
                           original_check: OutputCheck, config: dict,
                           action: str, report: Any) -> Any:
    if os.environ.get("MEDICAL_STEP63_GENERAL_RECOVERY", "1").strip().lower() in {
        "0", "false", "no", "off"
    }:
        report.reason = "general_recovery_disabled_by_environment"
        return report
    if not _GENERAL.search(question) or not original_check.kept:
        report.reason = "no_eligible_general_claims"
        return report
    rejected = [text for reason, text in original_check.dropped_sentences if reason == "unsupported"]
    if not rejected:
        report.reason = "no_unsupported_general_claims"
        return report
    cause = bool(re.search(r"\b(?:caus\w*|why|risk|develop)\b", question, re.I))
    symptom = bool(re.search(r"\b(?:symptom\w*|signs?)\b", question, re.I))
    if not (cause or symptom):
        report.reason = "general_recovery_scope_not_supported"
        return report
    # Require the source title to identify the requested condition. This avoids
    # promoting a random fact from a related but different medical condition.
    question_terms = set(content_tokens(question)) - {
        "causes", "cause", "risk", "symptoms", "symptom", "signs", "sign",
        "develop", "why", "explain", "describe", "list", "which", "what",
    }
    if not question_terms:
        return report
    report.attempted = True
    report.selection_method = "original_cited_passages_only"
    existing = [text for text, _ in original_check.kept]
    additions: list[tuple[int, str, float]] = []
    for dropped in rejected[:5]:
        claim = _REF.sub("", dropped).strip()
        # Numeric citation markers are not a medical numerical claim.
        if _NUMBER.search(claim) or _DOSING_CONTEXT.search(claim) or _IMPERATIVE.search(claim):
            continue
        claim_tokens = set(content_tokens(claim))
        if not claim_tokens:
            continue
        # Only use a dropped assertion as a lead when it actually discusses
        # the requested cause/risk or symptom. Do not turn unrelated nonsense
        # (or unasked-for treatment claims) into a "recovered" answer.
        if cause and not _CAUSE.search(claim):
            continue
        if symptom and not _SYMPTOM.search(claim):
            continue
        for citation in sorted({int(n) for n in _REF.findall(dropped)}):
            if not 1 <= citation <= len(passages):
                continue
            source = passages[citation - 1]
            # A successful retrieval gate is not a license to reuse every
            # low-scoring passage. Keep individual source relevance strong.
            if (source.score < config["retrieval"]["min_rerank_score"] or
                    not _trusted_source(source.source_url)):
                continue
            title_tokens = set(content_tokens(source.title))
            if not question_terms <= title_tokens:
                continue
            for sentence in split_sentences(source.text.replace("\n", " ")):
                sentence = " ".join(sentence.split()).strip()
                words = set(content_tokens(sentence))
                if (not 7 <= len(words) <= 60 or sentence[-1:] not in (".", "!", "?") or
                        _IMPERATIVE.search(sentence) or _DOSING_CONTEXT.search(sentence)):
                    continue
                if not is_novel_claim(sentence, existing):
                    continue
                if cause and not _CAUSE.search(sentence):
                    continue
                if symptom and not _SYMPTOM.search(sentence):
                    continue
                if len(words & question_terms) < max(1, len(question_terms) - 1):
                    continue
                overlap = len(words & claim_tokens) / len(claim_tokens)
                non_topic = claim_tokens - question_terms
                shared_non_topic = (words & claim_tokens) - question_terms
                if overlap < .30 or not non_topic or len(shared_non_topic) / len(non_topic) < .20:
                    continue
                # A negated or absolute unsupported assertion must not be
                # quietly inverted by replacing it with contrary publisher text.
                if bool(_DENY.search(sentence)) != bool(_DENY.search(claim)):
                    continue
                if not review_claim(sentence, [source])["verified"]:
                    continue
                additions.append((citation, sentence, overlap))
    if not additions:
        report.reason = "no_matching_source_authored_fact"
        return report
    # Prefer a close source sentence over one that merely shares topic words.
    additions.sort(key=lambda row: (-row[2], row[0], row[1]))
    lines = [text + " " + "".join(f"[{n}]" for n in dict.fromkeys(cites))
             for text, cites in original_check.kept if cites]
    distinct = existing[:]
    adopted_count = 0
    for citation, sentence, _ in additions:
        if adopted_count >= 2:
            break
        if not is_novel_claim(sentence, distinct):
            continue
        lines.append(f"{sentence} [{citation}]")
        distinct.append(sentence)
        adopted_count += 1
    if not adopted_count:
        report.reason = "no_distinct_source_authored_fact"
        return report
    draft = "\n\n".join(lines)
    check = check_output(draft, passages, config, action)
    if check.dropped or len(check.kept) <= len(original_check.kept):
        report.reason = "recovered_source_fact_failed_existing_output_check"
        return report
    report.adopted = True
    report.reason = "additional_source_facts_validated"
    report.draft = draft
    report.check = check
    report.passages = passages
    report.method = "validated_source_excerpts"
    report.accepted_after = len(check.kept)
    report.verified_added_claims = adopted_count
    return report
