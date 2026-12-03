"""Evidence-balanced retrieval for explicit two-condition comparisons.

This module only activates for questions that explicitly ask to compare TWO
supported topics. Each topic passes the existing retrieval gate independently.
No thresholds are lowered, and generation is blocked if either topic lacks
sufficient cited evidence.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

# Terms reflect the project's ten MedlinePlus topics; aliases are for retrieval
# recognition only, not statements about medical equivalence or diagnoses.
TOPIC_ALIASES = {
    "diabetes": ("diabetes",),
    "asthma": ("asthma",),
    "high blood pressure": ("high blood pressure", "hypertension"),
    "flu": ("influenza", "flu"),
    "migraine": ("migraines", "migraine"),
    "anemia": ("anaemia", "anemia"),
    "hypothyroidism": ("hypothyroidism", "underactive thyroid"),
    "cholesterol": ("high cholesterol", "cholesterol"),
    "allergy": ("allergies", "allergy"),
    "pneumonia": ("pneumonia",),
}

# Step 6.6: specific subtypes outrank generic catalog entries.
from .step66_topics import ALIASES as SPECIFIC_ALIASES, named_pair, specific_title_match
TOPIC_ALIASES.update(SPECIFIC_ALIASES)
from .step613c_comparison import ALIASES as NEW_ALIASES, explicit_pair, title_match
# New short aliases are used for citation alignment, but query routing requires
# an explicit pair; do not treat every mention of cold as a common cold.
TOPIC_ALIASES.update(NEW_ALIASES)

_COMPARISON = re.compile(
    r"\b(?:compare|comparison|contrasts?|versus|vs\.?|differences?|different|differ|distinguish)\b",
    re.I,
)


def detect_comparison(question: str) -> tuple[str, str] | None:
    """Recognize an explicit comparison between exactly two known topics."""
    if not _COMPARISON.search(question):
        return None
    special = named_pair(question)
    if special is not None:
        return special
    from .topic_catalog import find_named_topics
    pair = explicit_pair(question, TOPIC_ALIASES)
    if pair is not None:
        return pair
    # Preserve the original catalog fallback, including comparisons whose
    # aliases are not in the static list. New ambiguous short aliases must not
    # enter that broad substring-based search.
    defaults = {k: v for k, v in TOPIC_ALIASES.items() if k not in NEW_ALIASES}
    return find_named_topics(question, defaults)


def _topic_question(topic: str, original_question: str) -> str:
    """Search the same aspect of each topic when a comparison names one."""
    if re.search(r"\b(?:symptoms?|signs?)\b", original_question, re.I):
        return f"What are the symptoms of {topic}?"
    if re.search(r"\b(?:diagnos(?:e|is|ed|ing|tic)|tests?|testing)\b", original_question, re.I):
        return f"How is {topic} diagnosed?"
    if re.search(r"\b(?:causes?|triggers?)\b", original_question, re.I):
        return f"What causes {topic}?"
    if re.search(r"\b(?:treatments?|treat(?:ed|ing)?|therap(?:y|ies))\b", original_question, re.I):
        return f"What are the treatments for {topic}?"
    if topic == "common cold":
        return "What is the common cold?"
    if topic in ("fever", "sore throat"):
        return f"What is a {topic}?"
    return f"What is {topic}?"


def _title_mentions_topic(title: str, topic: str) -> bool:
    strict = title_match(title, topic)
    if strict is not None:
        return strict
    specific = specific_title_match(title, topic)
    if specific is not None:
        return specific
    from .topic_catalog import topic_aliases
    return any(re.search(r"\b" + re.escape(alias) + r"\b", title, re.I)
               for alias in topic_aliases(topic, TOPIC_ALIASES))


@dataclass
class ComparisonGateResult:
    passed: bool
    passages: list[Any]
    top_score: float
    coverage: float
    reason: str
    topics: tuple[str, str]
    topic_scores: dict[str, float]
    topic_source_count: dict[str, int]

    def to_dict(self) -> dict:
        return {
            "passed": self.passed,
            "top_score": round(self.top_score, 3) if math.isfinite(self.top_score) else None,
            "coverage": self.coverage,
            "n_passages": len(self.passages),
            "chunk_ids": [p.chunk_id for p in self.passages],
            "reason": self.reason,
            "comparison_topics": list(self.topics),
            "topic_scores": {k: (round(v, 3) if math.isfinite(v) else None)
                              for k, v in self.topic_scores.items()},
            "topic_source_count": self.topic_source_count,
        }


def comparison_retrieval_gate(retriever, original_question: str,
                              config: dict, topics: tuple[str, str],
                              *, redirect: bool, reranker) -> ComparisonGateResult:
    """Get at least one relevant source for EACH topic or fail closed.

    Calls the existing threshold-aware gate for each subquestion. Then selects
    at most two distinct sources from each side (or fewer if top_k < 4).
    This never weakens emergency, intent, reranker, or output safeguards.
    """
    from .retrieval import retrieval_gate  # Deferred to prevent circular import.

    cfg = config["retrieval"]
    strict_pair = any(topic in NEW_ALIASES for topic in topics)
    slots = max(1, cfg["top_k"] // 2)
    selected = []
    seen = set()
    scores: dict[str, float] = {}
    counts: dict[str, int] = {}
    failures = []

    # Search both topics independently, but use shared embedding and MedCPT
    # batches if BOTH components support them. Fakes and BM25 keep the legacy
    # path, and every topic still runs through the same relevance gate.
    questions = [_topic_question(topic, original_question) for topic in topics]
    from .retrieval import reranked_passages_gate
    def gate_ranked(topic, ranked):
        if strict_pair:
            ranked = [p for p in ranked if _title_mentions_topic(p.title, topic)]
        return reranked_passages_gate(ranked, config, redirect)

    if (reranker is not None and callable(getattr(retriever, "search_many", None))
            and callable(getattr(reranker, "rerank_many", None))):
        candidates_by_topic = retriever.search_many(questions, cfg["candidates"])
        if len(candidates_by_topic) != len(questions):
            raise RuntimeError("Batched retriever returned a mismatched number of topics")
        ranked_by_topic = reranker.rerank_many(list(zip(questions, candidates_by_topic)))
        if len(ranked_by_topic) != len(questions):
            raise RuntimeError("Batched reranker returned a mismatched number of topics")
        gates = [gate_ranked(topic, ranked) for topic, ranked in zip(topics, ranked_by_topic)]
    else:
        gates = []
        for topic, question in zip(topics, questions):
            if strict_pair and reranker is not None:
                ranked = reranker.rerank(question, retriever.search(question, cfg["candidates"]))
                gates.append(gate_ranked(topic, ranked))
            elif strict_pair:
                # Apply the lexical gate to matched titles, not incidental hits.
                class FocusedRetriever:
                    def search(self, query, k):
                        return [p for p in retriever.search(query, max(k, cfg["candidates"]))
                                if _title_mentions_topic(p.title, topic)][:k]
                gates.append(retrieval_gate(FocusedRetriever(), question, config, redirect=redirect))
            else:
                gates.append(retrieval_gate(retriever, question, config, redirect=redirect, reranker=reranker))

    for topic, gate in zip(topics, gates):
        scores[topic] = gate.top_score
        strict = strict_pair and reranker is not None
        threshold = cfg.get("min_rerank_score_redirect" if redirect else "min_rerank_score", 9.5)
        topic_passages = []
        for passage in gate.passages:
            source_id = passage.source_url or passage.chunk_id
            if (source_id in seen or not _title_mentions_topic(passage.title, topic)
                    or (strict and not (math.isfinite(passage.score) and passage.score >= threshold))):
                continue
            seen.add(source_id)
            topic_passages.append(passage)
            if len(topic_passages) >= slots:
                break
        counts[topic] = len(topic_passages)
        if not gate.passed:
            failures.append(f"{topic}: {gate.reason}")
        elif not topic_passages:
            failures.append(f"{topic}: no topic-specific cited source passed the gate")
        selected.extend(topic_passages)

    passed = not failures
    # The weakest of the two independent relevance scores determines support.
    weakest_score = min(scores.values()) if scores else float("-inf")
    return ComparisonGateResult(
        passed=passed,
        passages=selected if passed else [],
        top_score=weakest_score,
        coverage=1.0 if passed else 0.0,
        reason="comparison: evidence for both topics" if passed else "comparison blocked: " + "; ".join(failures),
        topics=topics,
        topic_scores=scores,
        topic_source_count=counts,
    )
