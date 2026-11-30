"""Step 6.5: privacy-minimal reasons for unsuccessful *informational* RAG.

Only metadata is included: scores, source IDs, publisher/title, drop codes,
and topic coverage. Neither patient text nor passage text is persisted here.
The existing application DecisionLog remains text-free.
"""
from __future__ import annotations

from collections import Counter

from .source_alignment import mentioned_topics


def failure_diagnostics(stage: str, gate, config: dict, *, check=None,
                        passages=None, comparison_topics=None) -> dict:
    passages = list(passages if passages is not None else getattr(gate, "passages", []))
    cfg = config.get("retrieval", {})
    minimum = cfg.get("min_rerank_score")
    topics = tuple(comparison_topics or getattr(gate, "topics", ()) or ())
    selected = list(getattr(check, "kept", ()) or ())
    covered = set()
    for sentence, cites in selected:
        for topic in mentioned_topics(sentence, topics) if len(topics) == 2 else ():
            if any(1 <= n <= len(passages) and
                   passage_topic(passages[n - 1], topic) for n in cites):
                covered.add(topic)
    return {
        "stage": stage,
        "retrieval_passed": bool(getattr(gate, "passed", False)),
        "retrieval_reason": str(getattr(gate, "reason", "unknown"))[:240],
        "top_score": _safe_float(getattr(gate, "top_score", None)),
        "min_medcpt_score": minimum,
        "passages": [
            {"chunk_id": p.chunk_id, "score": round(float(p.score), 3),
             "title": p.title[:130], "publisher": p.publisher[:100],
             "meets_min_score": minimum is None or float(p.score) >= minimum}
            for p in passages[:8]
        ],
        "output_dropped": dict(getattr(check, "dropped", {}) or {}),
        "output_kept": len(selected),
        "comparison_topics": list(topics),
        "comparison_topics_with_validated_claims": sorted(covered),
        "comparison_topics_missing_claims": [t for t in topics if t not in covered],
        "topic_source_count": dict(getattr(gate, "topic_source_count", {}) or {}),
        "topic_scores": {str(k): _safe_float(v) for k, v in
                         (getattr(gate, "topic_scores", {}) or {}).items()},
    }


def _safe_float(value):
    try:
        x = float(value)
    except (TypeError, ValueError):
        return None
    return round(x, 3) if -1e100 < x < 1e100 else None


def passage_topic(passage, topic: str) -> bool:
    from .comparison import _title_mentions_topic
    return _title_mentions_topic(passage.title, topic)
