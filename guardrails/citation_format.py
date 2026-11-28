"""Small, auditable text-format fixes for generated source citations.

A citation is never created, assigned to an uncited claim, or validated here.
The output gate remains responsible for source indices, topical alignment,
lexical grounding, numbers, dosage restrictions, and personal medical claims.
"""
from __future__ import annotations

import re

# Groq sometimes outputs full-width corner brackets rather than ASCII [n].
# Only a single decimal source index in an unambiguous bracket pair qualifies.
# Do not normalize ranges or grouped numbers (e.g. 【1,2】 or 【1-2】).
_CORNER_CITE = re.compile(r"【\s*([0-9]+)\s*】")


def normalize_citation_marks(text: str) -> str:
    """Convert only recognized alternate bracket glyphs, not their scope."""
    return _CORNER_CITE.sub(r"[\1]", text)


def citation_format_guide() -> str:
    """Append to the generation system prompt for both local and cloud LLMs."""
    return (
        "\n\nSTRICT CITATION OUTPUT FORMAT (applies to every answer):\n"
        "- Use only plain paragraphs with 2-5 short, useful factual sentences. "
        "Avoid headings, labels, bullet lists, and uncited introductions.\n"
        "- Cite EVERY factual sentence individually immediately after its claim, "
        "using only ASCII square brackets like [1] or [2][3].\n"
        "- Do NOT use symbols such as 【1】, parentheses (1), or footnote-style "
        "references; do not place citations on a separate line.\n"
        "- Never put one citation at the end of an entire paragraph, section, "
        "or list to cover earlier uncited sentences.\n"
        "- For questions comparing two conditions, write at least one concise, "
        "independently cited sentence NAMING each condition. Cite its own "
        "sources only. A sentence asserting a difference between BOTH "
        "conditions needs evidence and citations for EACH condition.\n"
        "- Cite only source indices that actually appear in the provided sources; "
        "never invent citations or unsupported clinical details.\n"
        "- A citation does not make an unsupported claim true. If evidence is "
        "insufficient, omit the claim; if nothing can be supported, "
        "respond exactly NO_SUPPORT.\n"
    )
