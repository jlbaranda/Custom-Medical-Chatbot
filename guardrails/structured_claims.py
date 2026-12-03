"""Strict Groq structured claims -> ordinary cited prose for the existing output gate.

Source indices come ONLY from model-produced `citations` arrays and must reference
retrieved passages. This module does not guess, search for, infer, or add missing
citations. It does not decide whether a medical claim is true: Step 4's output
checker and topic-alignment filter still validate each rendered claim.
"""
from __future__ import annotations

import json
import re

from .generation import split_sentences
from .types import Passage

# Current Groq strict-schema-capable models as documented in Nov 2026.
# Never silently fall back to unstructured generation for unknown models.
STRICT_MODELS = frozenset({
    "openai/gpt-oss-20b",
    "openai/gpt-oss-120b",
    "qwen/qwen3.8-27b",
    "meta-models/muse-spark-open",
})

# Do not accept any preformatted citation inside the claim text: the model must
# provide numeric references in its dedicated `citations` array.
_EMBEDDED_CITATION = re.compile(r"\[\s*\d+\s*\]|【\s*\d+\s*】|\[\s*\d+\s*[-,]\s*\d+\s*\]")


def structured_response_format() -> dict:
    """Groq's strict response_format schema; all properties required and closed."""
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "medical_evidence_claims",
            "strict": True,
            "schema": {
                "type": "object",
                "properties": {
                    "claims": {
                        "type": "array",
                        "description": "Separate, concise claims; [] if sources cannot support an answer.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "text": {
                                    "type": "string",
                                    "description": "Exactly one complete factual sentence without citation markers.",
                                },
                                "citations": {
                                    "type": "array",
                                    "description": "1-based indices of source passages supporting THIS sentence.",
                                    "items": {"type": "integer"},
                                },
                            },
                            "required": ["text", "citations"],
                            "additionalProperties": False,
                        },
                    }
                },
                "required": ["claims"],
                "additionalProperties": False,
            },
        },
    }


def structured_prompt() -> str:
    """Outweigh legacy prose/citation formatting without weakening safety policy."""
    return (
        "\n\nSTRUCTURED ANSWER FORMAT - REQUIRED FOR THIS GROQ REQUEST:\n"
        "The API requires JSON with a single 'claims' array. This overrides "
        "all earlier prose, bullet, citation-placement and NO_SUPPORT formatting "
        "instructions; medical safety and source grounding instructions still apply.\n"
        "Each item must have: 'text' (EXACTLY ONE complete medical factual "
        "sentence WITHOUT any [n] citation markers) and 'citations' "
        "(a nonempty list of 1-based integer indices into the Sources below).\n"
        "STEP 6.1 ANSWER DEPTH: For a routine general-information question, aim "
        "for 4-6 useful, non-redundant claims WHEN the supplied source passages "
        "support them. Address the user's question thoroughly rather than "
        "offering only a short definition. If the sources substantiate only "
        "1-3 claims, output only those; never pad or invent details.\n"
        "For a CAUSES question, distinguish how the condition develops from "
        "contributing factors or triggers when the evidence supplies both. "
        "For a DIAGNOSIS question, explain the clinical assessment and the "
        "different tests or evaluations when supported. For a SYMPTOMS "
        "question, include characteristic symptoms, their pattern, and "
        "other relevant signs when supported. Do not drift into unrelated "
        "treatment details unless specifically requested.\n"
        "Prioritize evidence from source passages directly about the named "
        "condition; do not use a high-scoring passage about a different "
        "condition as a substitute. Every claim needs its OWN correct "
        "source citation and must accurately reflect that source.\n"
        "Each claim must stand on its own; name the condition rather than using "
        "unanchored pronouns. Write a single complete sentence per claim, "
        "without markdown or headings inside the claim text. Avoid repeating "
        "information across claims.\n"
        "Every integer in 'citations' MUST identify a provided source that supports "
        "that specific sentence. Do not make up indices. Do not cite a document "
        "merely because it shares vocabulary with a claim.\n"
        "For two-condition comparisons include at least one supported sentence "
        "NAMING each condition with citations from that condition's sources. "
        "A single sentence contrasting both must cite evidence from BOTH sides.\n"
        "For a general comparison, begin with a separately cited definition of each topic. "
        "Do not add numbers to a definition unless the number is essential and supported "
        "in that same source sentence; put statistics in separate claims. "
        "For symptom-specific or other aspect-specific comparisons, prioritize the requested aspect. "
        "Do not imply that a symptom is a disease. Avoid repeated lists of the same symptoms.\n"
        "Never suggest medication doses, diagnose this user, or give personalized "
        "treatment instructions. If sources do not substantiate a requested fact, "
        "omit that claim. When you cannot support ANY claim, return an empty "
        "claims list: {\"claims\": []} (NEVER plain text NO_SUPPORT).\n"
        "Return only the JSON object required by the API schema.\n"
    )


def _valid_sentence(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text or len(text) > 450 or "\n" in text or "\r" in text:
        return None
    if text.startswith(("-", "*", "#", ">", "```")) or _EMBEDDED_CITATION.search(text):
        return None
    # Reject multiple factual sentences even if the next sentence starts lower-case.
    # Conservatively reject ambiguous abbreviations instead of letting a single
    # citations array silently cover several separate claims.
    if re.search(r"[.!?]\s+\S", text) or len(split_sentences(text)) != 1:
        return None
    # One complete sentence; add a period if the model omitted punctuation.
    if text[-1] not in ".!?":
        text += "."
    return text


def render_model_claims(raw_json: str, passages: list[Passage]) -> str:
    """Fail closed on malformed data; render only independently cited model claims.

    The returned text STILL MUST pass check_output, which checks clinical-risk
    patterns, numeric support, lexical grounding and Step 4 topic alignment.
    """
    try:
        data = json.loads(raw_json)
    except (ValueError, TypeError):
        return "NO_SUPPORT"
    if not isinstance(data, dict) or set(data) != {"claims"}:
        return "NO_SUPPORT"
    claims = data["claims"]
    if not isinstance(claims, list) or not claims or len(claims) > 8:
        return "NO_SUPPORT"

    result: list[str] = []
    seen: set[str] = set()
    for claim in claims:
        if not isinstance(claim, dict) or set(claim) != {"text", "citations"}:
            continue
        text = _valid_sentence(claim["text"])
        indices = claim["citations"]
        if text is None or not isinstance(indices, list) or not 1 <= len(indices) <= 4:
            continue
        # Important: bool is a subclass of int in Python. It is NOT a valid ID.
        if any(type(n) is not int or not 1 <= n <= len(passages) for n in indices):
            continue
        if text.casefold() in seen:
            continue
        seen.add(text.casefold())
        # The model has explicitly named these indices; we neither infer nor
        # backfill absent ones. The output checker independently validates them.
        citations = "".join(f"[{n}]" for n in dict.fromkeys(indices))
        result.append(f"{text} {citations}")

    return "\n\n".join(result) if result else "NO_SUPPORT"
