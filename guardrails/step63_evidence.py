"""Step 6.3: locate topic-specific diagnostic evidence already in memory.

No model, provider, or index rebuild. Loaded PubMedBERT metadata is scanned for
other chunks of the SAME trusted article / relevant condition, then every
candidate is reranked by the existing MedCPT and MUST exceed the existing
cross-encoder threshold before it can enter a generated answer.
"""
from __future__ import annotations

import re
from collections.abc import Sequence
from urllib.parse import urlparse

from .types import Passage

_DIAG_CONTEXT = re.compile(r"\bdiagnos(?:is|e|ed|ing|tic)|\btest(?:s|ing)?\b|\bscan(?:s)?\b|\bimaging\b", re.I)
_NAMED_TESTS = {
    "ct": re.compile(r"\bCT(?:\s+scan)?\b|\bcomputed tomography\b", re.I),
    "mri": re.compile(r"\bMRI\b|\bmagnetic resonance\b", re.I),
    "spirometry": re.compile(r"\bspirometr\w*\b", re.I),
    "ultrasound": re.compile(r"\bultrasound\b|\bsonograph\w*\b", re.I),
    "xray": re.compile(r"\bX[ -]?ray\b|\bradiograph\w*\b", re.I),
    "ekg": re.compile(r"\bEKG\b|\bECG\b|\belectrocardiogram\b", re.I),
    "echo": re.compile(r"\bechocardiograph\w*\b", re.I),
    "blood_test": re.compile(r"\bblood tests?\b|\bblood work\b", re.I),
    "urine_test": re.compile(r"\burin(?:e|alysis) tests?\b|\burinalysis\b", re.I),
    "biopsy": re.compile(r"\bbiops(?:y|ies)\b", re.I),
    "angiography": re.compile(r"\bangiograph\w*\b", re.I),
    "endoscopy": re.compile(r"\bendoscop\w*\b|\bcolonoscop\w*\b", re.I),
}


def named_tests(text: str) -> frozenset[str]:
    """The names present, not a judgment that these tests are medically useful."""
    return frozenset(name for name, regex in _NAMED_TESTS.items() if regex.search(text))


def _trusted_source(url: str) -> bool:
    parsed = urlparse(url)
    if parsed.scheme != "https":
        return False
    hostname = (parsed.hostname or "").lower()
    return any(hostname == root or hostname.endswith("." + root)
               for root in ("medlineplus.gov", "nih.gov", "cdc.gov", "cancer.gov"))


def _document_id(chunk_id: str) -> str:
    return chunk_id.rsplit(":chunk:", 1)[0] if ":chunk:" in chunk_id else ""


def _matches_topic(record: dict, topic_terms: set[str]) -> bool:
    if not topic_terms:
        return False
    title = str(record.get("title", ""))
    parents = record.get("parent_topics") or []
    if isinstance(parents, str):
        parents = [parents]
    label = " ".join([title, *(str(x) for x in parents if isinstance(x, str))]).lower()
    return all(re.search(r"(?<!\w)" + re.escape(term) + r"(?!\w)", label)
               for term in topic_terms)


def candidate_chunks(retriever: object, originals: Sequence[Passage],
                     topic_terms: set[str], *, limit: int = 12) -> list[Passage]:
    """Get missing same-topic chunks from a loaded index, without a new embed call.

    Does not blindly treat a keyword match as a supported medical claim. These
    candidates still require independent MedCPT reranking and output checks.
    Fail closed for an unknown topic or missing in-memory index metadata.
    """
    if not topic_terms or limit < 1:
        return []
    chunks = getattr(retriever, "chunks", None)
    if not isinstance(chunks, list):
        return []
    # Keep lookup bounded for exceptionally large external indexes.
    if len(chunks) > 150000:
        return []
    old_ids = {p.chunk_id for p in originals}
    original_docs = {_document_id(p.chunk_id) for p in originals
                     if _document_id(p.chunk_id) and
                     all(re.search(r"(?<!\w)" + re.escape(term) + r"(?!\w)", p.title, re.I)
                         for term in topic_terms)}
    choices: list[tuple[int, Passage]] = []
    for record in chunks:
        if not isinstance(record, dict):
            continue
        chunk_id = record.get("chunk_id")
        source_url = record.get("source_url")
        body = record.get("text")
        if (not isinstance(chunk_id, str) or chunk_id in old_ids or
                not isinstance(source_url, str) or not _trusted_source(source_url) or
                not isinstance(body, str) or not _matches_topic(record, topic_terms)):
            continue
        names = named_tests(body)
        if not names and not _DIAG_CONTEXT.search(body):
            continue
        same_document = _document_id(chunk_id) in original_docs
        # Named methods and diagnosis sections outrank general background.
        score = 10 * bool(same_document) + 4 * min(len(names), 3)
        score += 3 * bool(re.search(r"\bhow (?:is|are)\b.{0,65}\bdiagnos", body, re.I))
        score += 2 * bool(re.search(r"\bdiagnostic imaging\b|\b(?:CT|MRI) scans?\b", body, re.I))
        score += 1 * bool(_DIAG_CONTEXT.search(body))
        passage = Passage(chunk_id=chunk_id, text=body,
                          title=str(record.get("title", "")),
                          publisher=str(record.get("publisher", "")),
                          source_url=source_url, score=0.0)
        choices.append((score, passage))
    choices.sort(key=lambda pair: (-pair[0], pair[1].chunk_id))
    return [passage for _, passage in choices[:limit]]


def prioritize_verified_candidates(ranked: Sequence[Passage], threshold: float,
                                   topic_terms: set[str]) -> list[Passage]:
    """Require MedCPT score >= policy threshold, then favor specific tests.

    Scores are never artificially increased. Priority influences which of the
    already qualifying sources is selected, not whether evidence passes.
    """
    accepted = []
    for passage in ranked:
        if passage.score < threshold:
            continue
        title = passage.title.lower()
        if any(not re.search(r"(?<!\w)" + re.escape(t) + r"(?!\w)", title)
               for t in topic_terms):
            continue
        if not _DIAG_CONTEXT.search(passage.text) and not named_tests(passage.text):
            continue
        accepted.append(passage)
    accepted.sort(key=lambda p: (-len(named_tests(p.text)),
                                 -bool(re.search(r"\bdiagnos", p.text, re.I)),
                                 -p.score, p.chunk_id))
    return accepted
