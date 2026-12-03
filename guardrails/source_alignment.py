"""Lightweight citation-to-topic alignment for two-condition comparisons.

This is NOT a semantic fact checker. The existing output safety rules, lexical
support check, numeric constraints, and clinician-reviewed evaluation remain
necessary. Alignment only prevents obvious wrong-topic citation references.
"""
from __future__ import annotations

import re
from typing import Sequence

from .comparison import TOPIC_ALIASES, _title_mentions_topic
from .topic_catalog import topic_aliases
from .types import Passage
from .normalize import content_tokens

_BOTH_SIDES_REQUIRED = re.compile(
    r"\b(?:whereas|while|unlike|versus|vs\.?|compared (?:with|to))\b",
    re.IGNORECASE,
)
_TRANSITION = re.compile(r"\b(?:in contrast|on the other hand)\b", re.IGNORECASE)


def mentioned_topics(text: str, topics: tuple[str, str]) -> set[str]:
    """Explicitly named supported conditions in an individual claim."""
    found: set[str] = set()
    from .step613c_comparison import claim_mentions
    for topic in topics:
        explicit = claim_mentions(text, topic)
        if explicit is not None:
            if explicit:
                found.add(topic)
            continue
        if any(re.search(r"\b" + re.escape(alias) + r"\b", text, re.IGNORECASE)
               for alias in topic_aliases(topic, TOPIC_ALIASES)):
            found.add(topic)
    return found


def _matches(passage: Passage, topic: str) -> bool:
    return _title_mentions_topic(passage.title, topic)


def comparison_citation_error(
    sentence: str, cited_ids: Sequence[int], passages: Sequence[Passage], topics: tuple[str, str]
) -> str | None:
    """Require the right topic's cited evidence for each explicitly named claim.

    If a claim contrasts two topics, require sources from both. We deliberately
    avoid inferring implicit conditions from pronouns: those remain a limitation
    and should be caught by manual/semantic evaluation.
    """
    mentioned = mentioned_topics(sentence, topics)
    cited = [passages[n - 1] for n in cited_ids]
    contrast = bool(_BOTH_SIDES_REQUIRED.search(sentence))
    transition = bool(_TRANSITION.search(sentence))

    # Avoid accepting a context-free comparison ('in contrast, the infection...')
    # as supported by a single source when the comparison target is missing.
    if (contrast or transition) and not mentioned:
        return "ambiguous_comparison_claim"

    if len(mentioned) == 2 or (contrast and mentioned):
        if not all(any(_matches(p, topic) for p in cited) for topic in topics):
            return "comparison_needs_both_topics"
        return None

    if len(mentioned) == 1:
        topic = next(iter(mentioned))
        # One-condition claims must not be attributed only to the other side;
        # reject extra opposite-condition citations as well.
        if not cited or any(not _matches(p, topic) for p in cited):
            return "wrong_topic_citation"
    return None


def has_supported_claim_for_each_topic(
    accepted: Sequence[tuple[str, list[int]]],
    passages: Sequence[Passage],
    topics: tuple[str, str],
) -> bool:
    """No one-sided comparisons: both named topics must survive output checks."""
    covered: set[str] = set()
    for sentence, cited_ids in accepted:
        for topic in mentioned_topics(sentence, topics):
            if any(_matches(passages[n - 1], topic) for n in cited_ids):
                covered.add(topic)
    return all(topic in covered for topic in topics)


def comparison_source_guide(passages: Sequence[Passage], topics: tuple[str, str]) -> str:
    """Machine-derived source-number map for the generation prompt.

    Labels use the same numbered passages later used by the output checker.
    """
    labels = []
    for i, passage in enumerate(passages, 1):
        matched = [topic for topic in topics if _matches(passage, topic)]
        labels.append(f"[{i}] = {', '.join(matched) if matched else 'unclassified'}")
    return (
        "\n\nTwo-condition comparison citation rules:\n"
        + "Source numbers map to conditions: " + "; ".join(labels) + ".\n"
        + "Write a concise, balanced answer: 1-2 supported facts about EACH named "
          "condition, then at most one brief contrast.\n"
        + "Name each condition explicitly; do not rely on 'it' or 'this condition' "
          "to establish what a medical claim describes.\n"
        + "For facts about one condition, cite ONLY sources labeled for that "
          "condition in the source map.\n"
        + "For a sentence claiming a difference between BOTH conditions, cite "
          "at least one source from EACH condition, e.g. [1][3].\n"
        + "Put citations on each factual sentence; never invent source numbers.\n"
        + "If the sources lack evidence for a requested treatment, diagnosis, "
          "or prognosis claim, omit that claim. Do not pad with repeated facts."
    )


def comparison_clause_support_error(
    sentence: str, cited_ids: Sequence[int], passages: Sequence[Passage],
    topics: tuple[str, str], min_support: float,
) -> str | None:
    """Check individually supported halves of an explicit two-condition contrast.

    A single global lexical score can accidentally accept inverted medical
    assertions by pooling asthma and pneumonia vocabulary. Only evaluate
    contrasts that cleanly split into one named condition per clause. This is
    still lexical evidence, not semantic medical fact checking.
    """
    if len(mentioned_topics(sentence, topics)) != 2:
        return None
    pieces = re.split(r"\b(?:whereas|while|but|in contrast)\b", sentence,
                      maxsplit=1, flags=re.IGNORECASE)
    if len(pieces) != 2:
        return None
    for piece in pieces:
        named = mentioned_topics(piece, topics)
        if len(named) != 1:
            return None  # cannot safely attribute the clause to a topic
        topic = next(iter(named))
        source_text = " ".join(
            passages[n - 1].text for n in cited_ids
            if _matches(passages[n - 1], topic)
        )
        source_words = set(content_tokens(source_text))
        claim_words = content_tokens(piece)
        if claim_words and (sum(w in source_words for w in claim_words) / len(claim_words) < min_support):
            return "comparison_clause_unsupported"
    return None
