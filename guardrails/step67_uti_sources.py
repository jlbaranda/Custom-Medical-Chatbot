"""Opt-in, bounded official-source recovery for GENERAL UTI diagnosis questions.

The ordinary indexed retrieval and Step 6.6 attempts run first. This narrowly
scoped last resort fetches only two exact, pre-reviewed HTTPS pages with static
URLs (never a question, user history or identifier). The response can be used
only if the original medical reranker passes the unchanged policy threshold.
Failures are silent and fail closed. Disable with MEDICAL_STEP67_UTI_SOURCES=0.
"""
from __future__ import annotations

import hashlib
from html.parser import HTMLParser
import math
import os
import re
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from .retrieval import GateResult, reranked_passages_gate
from .types import Passage

URLS = (
    ("https://www.niddk.nih.gov/health-information/urologic-diseases/bladder-infection-uti-in-adults/diagnosis",
     "Diagnosis of Bladder Infection in Adults", "National Institute of Diabetes and Digestive and Kidney Diseases"),
    ("https://medlineplus.gov/ency/article/000521.htm",
     "Urinary tract infection - adults", "MedlinePlus Medical Encyclopedia"),
)
_Q = re.compile(r'\b(?:urinary tract infections?|UTIs?)\b', re.I)
_DIAG = re.compile(r'\b(?:diagnos\w*|urinalysis|urine culture|tests?)\b', re.I)
_PERSONAL = re.compile(r'\b(?:i|me|my|mine|we|our|myself|your|my child|my father)\b', re.I)
_BLOCK = {'script', 'style', 'noscript', 'nav', 'footer', 'form', 'svg'}
_RELEVANT = re.compile(r'\b(?:urinary tract infection|bladder infection|UTI|urinalysis|'
                       r'urine culture|urine sample|diagnos\w*|urine test)\b', re.I)


class _Paragraphs(HTMLParser):
    """Extract source-authored text in paragraph/list units, without nav code."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self._blocked: list[str] = []
        self._tag: str | None = None
        self._depth = 0
        self._buf: list[str] = []

    def handle_starttag(self, tag, attrs):
        if tag in _BLOCK:
            self._blocked.append(tag)
        if self._blocked:
            return
        if self._tag is not None:
            self._depth += 1
        elif tag in {'p', 'li'}:
            self._tag = tag
            self._buf = []

    def handle_endtag(self, tag):
        if self._blocked:
            if tag == self._blocked[-1]:
                self._blocked.pop()
            return
        if self._tag is None:
            return
        if tag == self._tag and self._depth == 0:
            text = ' '.join(' '.join(self._buf).split())
            if text:
                self.parts.append(text)
            self._tag = None
            self._buf = []
        elif self._depth:
            self._depth -= 1

    def handle_data(self, data):
        if self._tag and not self._blocked:
            self._buf.append(data)


def _allowed_url(url: str) -> bool:
    return url in {record[0] for record in URLS} and urlsplit(url).scheme == 'https'


def _fetch_source(url: str) -> str:
    if not _allowed_url(url):
        raise ValueError('unapproved official source URL')
    request = Request(url, headers={'User-Agent': 'MedicalChatbot-SafeSourceLookup/1.0',
                                    'Accept': 'text/html'})
    with urlopen(request, timeout=8) as response:
        final = response.geturl()
        if not _allowed_url(final):
            raise ValueError('unexpected source redirect')
        if 'text/html' not in response.headers.get('Content-Type', '').lower():
            raise ValueError('source is not HTML')
        payload = response.read(450_001)
        if len(payload) > 450_000:
            raise ValueError('source too large')
    return payload.decode('utf-8', errors='replace')


def _passage(url: str, title: str, publisher: str, html: str) -> Passage | None:
    if not _allowed_url(url):
        return None
    parser = _Paragraphs()
    parser.feed(html)
    selected: list[str] = []
    count = 0
    for paragraph in parser.parts:
        if (not 35 <= len(paragraph) <= 950 or not _RELEVANT.search(paragraph)
                or re.search(r'\b(?:copyright|all rights reserved|privacy policy|cookie)\b', paragraph, re.I)):
            continue
        # Only show non-navigation portions of official pages to the model.
        words = len(paragraph.split())
        if count + words > 390:
            break
        selected.append(paragraph)
        count += words
        if len(selected) >= 9:
            break
    content = '\n'.join(selected)
    if len(selected) < 2 or not re.search(r'\b(?:urinalysis|urine culture|urine sample|urine test)\b', content, re.I):
        return None
    digest = hashlib.sha256((url + '\n' + content).encode()).hexdigest()[:16]
    return Passage(f'step67_official_uti:{digest}:chunk:0', content, title, publisher, url, 0.)


def retry_curated_uti_diagnosis(question: str, reranker, config: dict,
                                 *, fetch=None):
    """Return (GateResult|None, metadata); no score/claims are synthesized."""
    report = {'attempted': False, 'adopted': False, 'reason': 'not_eligible',
              'official_pages_read': 0, 'candidates': 0}
    if (os.getenv('MEDICAL_STEP67_UTI_SOURCES', '0').lower() not in {'1', 'true', 'on', 'yes'}
            or not _Q.search(question) or not _DIAG.search(question)
            or _PERSONAL.search(question) or reranker is None):
        return None, report
    report['attempted'] = True
    fetch = fetch or _fetch_source
    candidates = []
    for url, title, publisher in URLS:
        try:
            html = fetch(url)
            passage = _passage(url, title, publisher, html)
        except (OSError, UnicodeError, ValueError, RuntimeError, TypeError):
            passage = None
        if passage is not None:
            candidates.append(passage)
            report['official_pages_read'] += 1
    report['candidates'] = len(candidates)
    if not candidates:
        report['reason'] = 'no_approved_source_content'
        return None, report
    try:
        ranked = reranker.rerank(question, candidates)
    except (RuntimeError, ValueError, TypeError, OSError):
        report['reason'] = 'medcpt_unavailable'
        return None, report
    originals = {p.chunk_id: p for p in candidates}
    safe = []
    seen = set()
    for result in ranked:
        original = originals.get(getattr(result, 'chunk_id', None))
        score = float(getattr(result, 'score', float('-inf')))
        if original is None or original.chunk_id in seen or not math.isfinite(score):
            continue
        seen.add(original.chunk_id)
        safe.append(Passage(original.chunk_id, original.text, original.title,
                            original.publisher, original.source_url, score))
    safe.sort(key=lambda p: -p.score)
    gate = reranked_passages_gate(safe, config, redirect=False)
    report['top_score'] = round(gate.top_score, 3) if math.isfinite(gate.top_score) else None
    if not gate.passed:
        report['reason'] = 'below_original_medcpt_threshold'
        return None, report
    report['adopted'] = True
    report['reason'] = 'approved_official_source_passed_original_medcpt_threshold'
    report['selected_chunk_ids'] = [p.chunk_id for p in gate.passages]
    return GateResult(True, gate.passages, gate.top_score, gate.coverage,
                      'ok: verified official UTI diagnosis evidence'), report
