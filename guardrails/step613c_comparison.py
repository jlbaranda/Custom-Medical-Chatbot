"""Explicit medical comparison aliases and conservative source title matching.

No medical facts, new sources, threshold changes or provider dependencies.
"""
from __future__ import annotations
import re

ALIASES = {
    'common cold': ('common cold', 'cold', 'colds'),
    'fever': ('fever', 'fevers'),
    'sore throat': ('sore throat', 'sore throats'),
    'acne': ('acne',),
    'eczema': ('eczema',),
}
# Titles of summary/overview documents only. No substring matching for these
# easily confused topics (e.g. cold sores, hay fever, acne medicines).
_TITLES = {
    'common cold': ('common cold', 'the common cold', 'colds'),
    'fever': ('fever', 'fevers'),
    'sore throat': ('sore throat', 'sore throats'),
    'acne': ('acne',),
    'eczema': ('eczema',),
}


def title_match(title: str, topic: str) -> bool | None:
    if topic not in _TITLES:
        return None
    title = ' '.join(title.casefold().split())
    title = re.sub(r'\s*[-\u2013\u2014]\s*(?:medlineplus(?: summary)?|cdc|nih)\s*$', '', title)
    title = re.sub(r'^(?:about\s+|what is\s+)', '', title).rstrip('?')
    return title in _TITLES[topic]


def explicit_pair(question: str, aliases: dict[str, tuple[str, ...]]) -> tuple[str, str] | None:
    """Recognize exact two-topic wording, not arbitrary occurrences of 'cold'."""
    q = ' '.join(question.casefold().split()).rstrip('?.! ')
    forms = (
        r'(?:what (?:are|is) (?:the )?differences? between|compare|contrast|distinguish between|difference between) (?:the )?(?:(?:symptoms|signs|causes|risk factors|treatments) of )?(.+?) (?:and|with|to|versus|vs\.?) (.+)',
        r'(.+?) (?:versus|vs\.?) (.+)',
        r'how (?:do|does) (.+?) (?:and|differ from) (.+?)(?: differ)?',
        r'how (?:are|is) (.+?) (?:and|different from) (.+?)(?: different)?',
    )
    lookup = {alias.casefold(): topic for topic, names in aliases.items() for alias in names}
    for form in forms:
        m = re.fullmatch(form, q)
        if not m:
            continue
        sides = tuple(lookup.get(re.sub(r'^(?:a|an|the) ', '', s.strip())) for s in m.groups())
        if all(sides) and sides[0] != sides[1] and any(s in ALIASES for s in sides):
            return sides
    return None


def claim_mentions(text: str, topic: str) -> bool | None:
    """Avoid obvious compound-term collisions in claim citation alignment."""
    if topic not in ALIASES:
        return None
    if topic == 'common cold':
        # Bare 'cold' is accepted only in disease-like noun contexts; 'cold
        # weather', 'cold sores', and 'feeling cold' are not a diagnosis/topic.
        return bool(re.search(r'\bcommon colds?\b|\b(?:a|the) cold(?:s)?\b(?![- ](?:sores?|weather|air|temperatures?|water|compress(?:es)?|medicine|medications?|symptoms?\b))|^colds?\s+(?:is|are|can|may|causes?|usually|often)\b', text, re.I))
    if topic == 'fever':
        text = re.sub(r'\b(?:hay|dengue|valley|yellow|scarlet|rheumatic|typhoid|q|breakbone|west nile|rocky mountain spotted) fever\b|\bfever blisters?\b', '', text, flags=re.I)
    return any(re.search(r'(?<!\w)' + re.escape(alias) + r'(?!\w)', text, re.I) for alias in ALIASES[topic])
