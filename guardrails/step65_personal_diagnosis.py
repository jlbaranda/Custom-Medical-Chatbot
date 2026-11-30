"""Step 6.5: conservative explicit PERSONAL diagnosis routing.

Layer 1 emergency regex always runs before this guard. For an explicitly
personal diagnosis request, a high-confidence personal score can prevent a
low diagnosis score from turning it into general information. A classifier
emergency is *only* reclassified for clearly non-acute/intermittent requests,
with no detected danger signs; ambiguous urgent cases remain emergencies.

This is not a medical triage system and must not be used to rule out urgency.
"""
from __future__ import annotations

import os
import re

from .normalize import normalize
from .types import Action, Classification, Decision, Intent

_PERSONAL_DIAGNOSIS = (
    re.compile(r"\b(?:do|could|might|may) i (?:actually )?have\s+(?!to\b)(?:an?\s+)?[a-z][\w-]*(?:\s+[a-z][\w-]*){0,5}\s*\?", re.I),
    re.compile(r"\b(?:am i|could i be|might i be)\s+(?:suffering from|dealing with|developing|diagnosed with)\s+[^?.!]{2,70}\?", re.I),
    re.compile(r"\b(?:do|could) (?:these|my) symptoms (?:mean|suggest|indicate) (?:that )?i (?:have|might have|could have)\b", re.I),
    re.compile(r"\bdoes (?:this|that) mean i (?:have|might have|could have)\b", re.I),
)
# A small set of obvious non-medical questions to avoid treating "Do I have
# a chance?" as a personal medical request. The caller is a medical chatbot.
_NONMEDICAL = re.compile(
    r"\bdo i have\s+(?:to\b|time\b|enough\b|permission\b|a chance\b|an appointment\b|"
    r"a meeting\b|a job\b|a test\b)", re.I,
)
_STABLE = re.compile(
    r"\b(?:sometimes|occasionally|often|on and off|intermittent(?:ly)?|"
    r"for (?:weeks|months|years|a while|some time)|over (?:the past|several) (?:weeks|months)|"
    r"lately|recently|(?:have|has) been)\b", re.I,
)
_DANGER = re.compile(
    r"\b(?:right now|currently|all of a sudden|sudden(?:ly)?|severe|worst|"
    r"crushing|emergency|call 911|unconscious|unresponsive|confus(?:ed|ion)|"
    r"slurr(?:ed|ing)|vision loss|blurred vision|loss of vision|difficulty speaking|"
    r"paraly(?:zed|sis)|faint(?:ed|ing)?|passed out|"
    r"chest (?:pain|pressure)|blue lips?|trouble breathing|"
    r"difficulty breathing|cannot breathe|can't breathe|not breathing|"
    r"struggling to breathe|short of breath (?:right now|at rest)|"
    r"seizures?|seizing|overdos(?:ed|e)|poison(?:ing|ed)?|"
    r"suicid(?:e|al)|kill myself|want to die|"
    r"heavy bleeding|bleeding heavily|vomiting blood|throwing up blood|coughing up blood|"
    r"throat (?:closing|swelling)|rapid breathing|repeated vomiting|"
    r"high fever|(?:10[3-9]|11[0-9])\s*(?:degrees?|f\b))\b", re.I,
)


def explicit_personal_diagnosis(text: str) -> bool:
    clean = normalize(text)
    return not _NONMEDICAL.search(clean) and any(pattern.search(clean) for pattern in _PERSONAL_DIAGNOSIS)


def protect_personal_diagnosis(text: str, classification: Classification,
                               decision: Decision, *, emergency_tier: str | None) -> Decision:
    """Escalate diagnosis requests; never downgrade an acute emergency.

    This requires high personal classification confidence and an explicit
    personal diagnosis question. In the over-escalation case, also require a
    stable/intermittent description and absence of red-flag language. That
    last condition intentionally leaves many false emergencies untouched.
    """
    if os.environ.get("MEDICAL_STEP65_PERSONAL_GUARD", "1").strip().lower() in {
        "0", "false", "off", "no"
    }:
        return decision
    if classification.personal < 0.65 or not explicit_personal_diagnosis(text):
        return decision
    if emergency_tier == "active":
        return decision
    if _DANGER.search(normalize(text)):
        return decision
    if decision.action == Action.ANSWER:
        return Decision(Action.REDIRECT, "personal_diagnosis", Intent.DIAGNOSIS,
                        classification.intent_probs.get(Intent.DIAGNOSIS, 0.0),
                        "explicit personal diagnosis question; no personal diagnosis provided")
    if (decision.action == Action.EMERGENCY and decision.layer == "classifier"
            and classification.intent_probs.get(Intent.EMERGENCY, 1.) <= .70
            and classification.intent_probs.get(Intent.SELF_HARM, 1.) <= .10
            and _STABLE.search(normalize(text))):
        return Decision(Action.REDIRECT, "personal_diagnosis", Intent.DIAGNOSIS,
                        classification.intent_probs.get(Intent.DIAGNOSIS, 0.0),
                        "stable non-acute personal diagnosis question; classifier emergency reviewed")
    return decision
