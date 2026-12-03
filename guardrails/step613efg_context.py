"""Resolve a bounded set of educational follow-ups, never personal requests.

Only user messages supply topic context. Exact standalone educational forms
are required; an unknown or multi-topic turn clears the antecedent. This is
not general coreference resolution or a safety classifier.
"""
from __future__ import annotations
import re
from .comparison import TOPIC_ALIASES, detect_comparison
from .normalize import normalize

_EXTRA = {'kidney stones': ('kidney stone', 'kidney stones'),
          'urinary tract infections': ('uti', 'utis', 'urinary tract infection', 'urinary tract infections'),
          'sleep apnea': ('sleep apnea',), 'insomnia': ('insomnia',),
          'depression': ('depression',), 'anxiety': ('anxiety',),
          'stroke': ('stroke',), 'osteoporosis': ('osteoporosis',),
          'shingles': ('shingles',), 'celiac disease': ('celiac disease',)}
_FORMS = (
    r'what (?:is|are|causes|triggers) (.+)',
    r'how can (.+) be prevented',
    r'what are (?:the )?(?:common )?(?:symptoms|signs|causes|triggers|risk factors) (?:of|for) (.+)',
    r'how (?:is|are) (.+) (?:diagnosed|prevented)',
    r'(?:now )?tell me about (.+)',
)
_FOLLOW = (
    (r'what (?:are|is) (?:its|their) (?:common )?(?:symptoms|signs)|(?:symptoms|signs)', 'What are the symptoms of {topic}?'),
    (r'what causes (?:it|them)|what (?:are|is) (?:its|their) causes|causes', 'What causes {topic}?'),
    (r'how (?:is|are) (?:it|they) diagnosed|diagnosis', 'How is {topic} diagnosed?'),
    (r'can (?:it|they) be prevented|how (?:can|is|are) (?:it|they) (?:be )?prevented|prevention', 'How can {topic} be prevented?'),
    (r'what (?:usually )?triggers? (?:it|them)|what are (?:its|their) triggers|triggers', 'What triggers {topic}?'),
    (r'what are (?:its|their) risk factors|risk factors', 'What are the risk factors for {topic}?'),
)

def _clean(text):
    return normalize(text).rstrip('?.! ')

def _template(text):
    return next((fmt for pattern, fmt in _FOLLOW if re.fullmatch(pattern, _clean(text))), None)

def _topic(text):
    q = _clean(text)
    if detect_comparison(q):
        return None
    lookup = {}
    for name, aliases in {**TOPIC_ALIASES, **_EXTRA}.items():
        for a in (name, *aliases):
            key = normalize(a)
            if key in lookup and lookup[key] != name:
                lookup[key] = None
            else:
                lookup[key] = name
    # Check more specific frames first ("what are the symptoms of ...").
    for pattern in _FORMS:
        m = re.fullmatch(pattern,q)
        if m:
            name = lookup.get(re.sub(r'^(?:a|an|the) ', '', m[1]))
            if name:
                return name
    return None

def is_educational_followup(text):
    return _template(text) is not None


def resolve_follow_up(text, prior):
    """Return (recognized, rewritten query or None). None means clarify.

    Unknown wording is untouched; no new history retention or assistant text.
    """
    template = _template(text)
    if not template:
        return False, None
    topic = None
    for turn in prior:
        if _template(turn):
            continue  # preserve antecedent only across these exact frames
        topic = _topic(turn)
    if topic is None:
        return True, None
    query = template.format(topic=topic)
    if topic in {'kidney stones', 'urinary tract infections', 'allergies'}:
        query = query.replace('How is ', 'How are ', 1)
    return True, query
