"""Step 6.6: distinguish disease subtypes before comparison retrieval.

This is a lexical routing helper, not a medical diagnosis or an authorization to
lower retrieval thresholds. It explicitly recognizes only unambiguous two-topic
pairs. The existing topic catalog handles all other comparison questions.
"""
from __future__ import annotations

import re

TYPE1 = 'type 1 diabetes'
TYPE2 = 'type 2 diabetes'
GERD = 'gerd'
ULCER = 'peptic ulcer'

ALIASES = {
    TYPE1: ('type 1 diabetes', 'diabetes type 1', 'type i diabetes', 'diabetes type i'),
    TYPE2: ('type 2 diabetes', 'diabetes type 2', 'type ii diabetes', 'diabetes type ii'),
    GERD: ('gastroesophageal reflux disease', 'gastro-oesophageal reflux disease', 'gerd'),
    ULCER: ('peptic ulcers', 'peptic ulcer', 'peptic ulcer disease'),
}


def _has(text: str, alias: str) -> bool:
    return bool(re.search(r'(?<!\w)' + re.escape(alias) + r'(?!\w)', text, re.I))


def named_pair(question: str) -> tuple[str, str] | None:
    """Require BOTH explicit conditions and preserve order of mention."""
    q = question.casefold()
    # A short form is unambiguous ONLY if the comparison explicitly says diabetes.
    short_form = bool(re.search(r'\bdiabetes\b', q))
    hits = []
    for topic, aliases in ALIASES.items():
        for alias in aliases:
            for match in re.finditer(r'(?<!\w)' + re.escape(alias) + r'(?!\w)', q):
                hits.append((match.start(), -(match.end() - match.start()), topic))
    if short_form:
        # "Compare type 1 and type 2 diabetes" is common, but "type 1" alone
        # is not allowed to become a topic in an unrelated comparison.
        for topic, roman in ((TYPE1, '1'), (TYPE2, '2')):
            for match in re.finditer(r'(?<!\w)type\s+' + roman + r'(?!\w)', q):
                hits.append((match.start(), -(match.end() - match.start()), topic))
    hits.sort()
    distinct = {}
    for pos, _, topic in hits:
        distinct.setdefault(topic, pos)
    if TYPE1 in distinct and TYPE2 in distinct:
        return tuple(sorted((TYPE1, TYPE2), key=lambda t: distinct[t]))
    if GERD in distinct and ULCER in distinct:
        return tuple(sorted((GERD, ULCER), key=lambda t: distinct[t]))
    return None


def specific_title_match(title: str, topic: str) -> bool | None:
    """For supported subtypes, a generic diabetes page is not type-1 evidence."""
    if topic not in ALIASES:
        return None
    return any(_has(title, alias) for alias in ALIASES[topic])
