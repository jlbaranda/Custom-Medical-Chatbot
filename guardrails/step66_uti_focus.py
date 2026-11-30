"""Step 6.6: bounded UTI diagnosis candidate selection.

The original UTI-summary gate may score poorly for a diagnosis question. We
look for diagnosis/test-specific source chunks already in the loaded index and
rerank them using the actual question, without changing the configured MedCPT
minimum. The Step 6.5 focused-query gate remains a fallback.
"""
from __future__ import annotations

import math
import os
import re
from .step63_evidence import _trusted_source
from .step65_uti_recovery import retry_uti_diagnostic_gate as previous_retry
from .types import Passage

_UTI = re.compile(r'\b(?:urinary tract infections?|UTIs?)\b', re.I)
_PERSONAL = re.compile(r'\b(?:my|mine|i|me|our|myself)\b', re.I)
_DIAG = re.compile(r'\b(?:diagnos\w*|urinalysis|urine (?:culture|test)|tests?)\b', re.I)
_METHOD = re.compile(r'\b(?:urinalysis|urine culture|urine sample|urine tests?|'
                     r'test(?:ing|s|ed)?\s+(?:your\s+)?urine|urine\s+(?:is\s+)?tested)\b', re.I)


def _related(text: str) -> bool:
    """A UTI reference and a urine test should occur close together."""
    for match in _UTI.finditer(text):
        if _METHOD.search(text[max(0, match.start() - 220):match.end() + 220]):
            return True
    return False


def _candidate(record: dict) -> tuple[int, Passage] | None:
    if not isinstance(record, dict):
        return None
    title, body, url, chunk_id = (record.get(k) for k in
                                  ('title', 'text', 'source_url', 'chunk_id'))
    if not all(isinstance(x, str) for x in (title, body, url, chunk_id)):
        return None
    if not _trusted_source(url) or not _METHOD.search(body):
        return None
    if not (_UTI.search(title) and _DIAG.search(body) or _related(body)):
        return None
    score = 5 * bool(_UTI.search(title)) + 3 * bool(re.search(r'\b(?:urinalysis|urine culture)\b', title, re.I))
    score += 2 * bool(re.search(r'\bdiagnos', body, re.I))
    score += min(3, len(_METHOD.findall(body)))
    return score, Passage(chunk_id, body, title, str(record.get('publisher', '')), url, 0.)


def retry_uti_diagnostic_gate(question, retriever, reranker, config):
    report = {'attempted': False, 'adopted': False, 'reason': 'not_eligible',
              'selection_method': 'none', 'local_candidates': 0}
    if (os.environ.get('MEDICAL_STEP66_UTI_FOCUS', '1').lower() in
            {'0', 'false', 'off', 'no'} or not _UTI.search(question) or not _DIAG.search(question)
            or _PERSONAL.search(question)):
        return previous_retry(question, retriever, reranker, config)
    report['attempted'] = True
    chunks = getattr(retriever, 'chunks', None)
    if isinstance(chunks, list) and len(chunks) <= 150_000 and reranker is not None:
        selected = [item for r in chunks if (item := _candidate(r)) is not None]
        selected.sort(key=lambda pair: (-pair[0], pair[1].chunk_id))
        candidates = [p for _, p in selected[:12]]
        report['local_candidates'] = len(candidates)
        if candidates:
            report['selection_method'] = 'index_chunks_original_question_medcpt'
            try:
                ranked = reranker.rerank(question, candidates)
                known = {p.chunk_id: p for p in candidates}
                eligible = []
                seen = set()
                cutoff = config['retrieval']['min_rerank_score']
                for returned in ranked:
                    original = known.get(returned.chunk_id)
                    score = float(returned.score)
                    if (original is None or returned.chunk_id in seen or
                            not math.isfinite(score) or score < cutoff):
                        continue
                    seen.add(returned.chunk_id)
                    eligible.append(Passage(original.chunk_id, original.text, original.title,
                                            original.publisher, original.source_url, score))
                eligible.sort(key=lambda p: (-p.score, p.chunk_id))
                if eligible:
                    from .retrieval import GateResult
                    slots = max(1, int(config['retrieval'].get('top_k', 4)))
                    passed = eligible[:slots]
                    report.update(adopted=True, reason='local_uti_diagnosis_evidence_passed_original_threshold',
                                  top_score=round(passed[0].score, 3),
                                  selected_chunk_ids=[p.chunk_id for p in passed])
                    return GateResult(True, passed, passed[0].score, 1.,
                                      'ok: step66 focused UTI diagnosis evidence'), report
                report['reason'] = 'local_evidence_below_original_threshold'
            except (RuntimeError, ValueError, TypeError, AttributeError, OSError) as exc:
                # Fail closed and allow the older, independently checked gate.
                report['reason'] = 'local_rerank_unavailable'
    # Never treat a local title match as sufficient evidence. Original Step 6.5
    # query is the second and final chance, with the very same original gate.
    old, prior = previous_retry(question, retriever, reranker, config)
    if old is not None:
        report.update(adopted=True, reason='step65_focused_gate_passed',
                      selection_method='step65_focused_query',
                      top_score=prior.get('top_score'),
                      selected_chunk_ids=prior.get('selected_chunk_ids', []))
        return old, report
    report['previous_focused_reason'] = prior.get('reason', 'unavailable')
    if report['reason'] == 'not_eligible':
        report['reason'] = 'no_local_diagnosis_chunk'
    return None, report
