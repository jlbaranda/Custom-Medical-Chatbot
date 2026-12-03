"""Narrow topic matching; source selection is not clinical entailment."""
import re
from .normalize import normalize

# Limit to demonstrated single-condition questions, not comparisons or personal care.
_PAT = re.compile(r'(what causes|what is|what are (?:the )?(?:causes|risk factors) (?:of|for)) (acne|eczema)\??')

def request_topic(query):
    m = _PAT.fullmatch(normalize(query))
    return (m[2], 'risk factors' in m[1]) if m else None

def primary_passages(passages, topic):
    # A different disease with a passing mention is not a primary source.
    return [p for p in passages if re.fullmatch(rf'{topic}(?:\s*[-–—]\s*medlineplus summary)?', p.title.strip(), re.I)]
