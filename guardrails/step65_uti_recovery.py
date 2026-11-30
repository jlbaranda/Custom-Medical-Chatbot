"""Step 6.5: narrowly grounded UTI symptom/diagnosis retry.

The prior 50-case run exposed a MedlinePlus UTI summary with bullet-list
symptoms that the ordinary source sentence extractor did not recognize. This
module reconstructs only the exact symptom wording from the same citation.
For UTI diagnosis only, a failed *general-information* gate may retry one
focused query under the same relevance threshold and trusted-source policy.
It never applies to personal diagnosis, treatment, comparison, or emergencies.
"""
from __future__ import annotations

import os
import re
from dataclasses import replace

from .output_check import check_output
from .retrieval import retrieval_gate
from .step63_evidence import _trusted_source
from .step641_comparison import _anchored_symptom_bullet
from .types import Passage

_UTI_TOPIC = re.compile(r"\b(?:urinary tract infections?|UTIs?)\b", re.I)
_DIAGNOSIS = re.compile(r"\b(?:diagnos(?:e|ed|is|ing|tic)|urinalysis|tests?)\b", re.I)
_SYMPTOM = re.compile(r"\b(?:symptoms?|signs?)\b", re.I)


def enabled() -> bool:
    return os.environ.get("MEDICAL_STEP65_UTI_RECOVERY", "1").lower() not in {
        "0", "off", "false", "no"
    }


def retry_uti_diagnostic_gate(question: str, retriever, reranker, config: dict):
    """Return (gate-or-None, metadata). No threshold adjustments."""
    report = {"attempted": False, "adopted": False, "reason": "not_eligible"}
    if not enabled() or not _UTI_TOPIC.search(question) or not _DIAGNOSIS.search(question):
        return None, report
    report["attempted"] = True
    focused = "urinary tract infection diagnosis urinalysis urine culture medical test"
    try:
        gate = retrieval_gate(retriever, focused, config, redirect=False, reranker=reranker)
    except (RuntimeError, ConnectionError, OSError, ValueError, KeyError) as exc:
        report["reason"] = "retry_unavailable"
        return None, report
    cutoff = config["retrieval"].get("min_rerank_score", 9.5)
    compatible = [p for p in gate.passages if p.score >= cutoff and
                  _UTI_TOPIC.search(p.title) and _trusted_source(p.source_url)]
    if not gate.passed or not compatible:
        report["reason"] = "no_topic_matched_evidence_above_original_threshold"
        report["top_score"] = round(gate.top_score, 3)
        return None, report
    # Expose only threshold-passing, trusted, explicitly UTI-labelled sources
    # to generation; never carry over irrelevant retrieved chunks.
    try:
        gate = replace(gate, passages=compatible, top_score=max(p.score for p in compatible))
    except TypeError:
        # This fallback supports lightweight test doubles. Production GateResult
        # is a frozen dataclass and always follows the replace() path.
        gate.passages = compatible
        gate.top_score = max(p.score for p in compatible)
    report.update({"adopted": True, "reason": "focused_gate_passed_original_threshold",
                   "top_score": round(gate.top_score, 3),
                   "selected_chunk_ids": [p.chunk_id for p in gate.passages]})
    return gate, report


def recover_uti_bullet(question: str, passages: list[Passage],
                       config: dict, action: str):
    """Try ONE source-authored UTI symptom statement, never a model claim."""
    report = {"attempted": False, "adopted": False, "reason": "not_eligible"}
    if not enabled() or action != "answer" or not _SYMPTOM.search(question) or not _UTI_TOPIC.search(question):
        return None, report
    report["attempted"] = True
    cutoff = config["retrieval"].get("min_rerank_score", 9.5)
    for num, p in enumerate(passages, 1):
        if (p.score < cutoff or not _trusted_source(p.source_url) or
                not _UTI_TOPIC.search(p.title)):
            continue
        candidate = _anchored_symptom_bullet(p, "urinary tract infections")
        if not candidate:
            continue
        checked = check_output(f"{candidate} [{num}]", passages, config, action)
        if checked.dropped or len(checked.kept) != 1:
            continue
        # The accepted sentence is reconstructed only from a MedlinePlus
        # anchored symptom list, not from the model's unsupported wording.
        report.update({"adopted": True, "reason": "validated_anchored_medlineplus_uti_symptom"})
        return checked, report
    report["reason"] = "no_validated_anchored_symptom"
    return None, report
