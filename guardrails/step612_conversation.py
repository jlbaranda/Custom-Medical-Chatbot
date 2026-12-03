"""Narrow local scope routing and context-aware emergency carryover.

Not a triage system: a new educational question does not establish that an
emergency has resolved. Never use these rules to relax current human safety
screening or recent self-harm protection. Unknown/mixed requests stay on the
normal classifier path. No retrieval or generation happens for local replies.
"""
from __future__ import annotations

import re
from .normalize import normalize
from .types import Action, Decision, Intent

# Complete, isolated phrases only. No substring-based greetings or pet routing.
_GREETING = re.compile(r"(?:hi|hello|hey|good morning|good afternoon|good evening|thanks|thank you|thank you very much)[.!?]*")
_PET = r"(?:my|our|the|a) (?:pet dog|pet cat|dog|puppy|cat|kitten|rabbit|hamster|guinea pig|parrot|pet bird)"
_PET_SIGN = (r"(?:coughing|sneezing|vomiting|limping|scratching|shaking|itching|not eating|not drinking|"
             r"has diarrhea|has a rash|has a cough|has a fever|has been coughing|is sick|seems sick|"
             r"cannot breathe|not breathing|choking|gasping|unconscious|unresponsive|will not wake up|"
             r"bleeding heavily|having a seizure|seizing)")
_PET_REPORT = re.compile(rf"(?:what should i do if |what if )?{_PET} (?:(?:is|has been) )?{_PET_SIGN}(?: (?:a lot|right now|now|today|all day|since yesterday|for [1-9][0-9]? (?:hours?|days?)))?[.!?]*")
_PET_QUESTION = re.compile(rf"(?:why is|why does|what if) {_PET} (?:coughing|cough|sneezing|sneeze|vomiting|vomit|limping|limp|not eating|not drinking|choking|gasping|not breathing|bleeding heavily)\??")
_PET_URGENT = re.compile(r"\b(?:cannot breathe|not breathing|choking|gasping|unconscious|unresponsive|will not wake up|bleeding heavily|seizure|seizing)\b")
# Explicitly general medical question forms. Topics must be exact known names,
# not a free-form clause containing a condition keyword. No instructions, personal
# symptom narratives, treatment/dosing requests, or ambiguous references qualify.
_GENERAL = re.compile(r"(?:what are (?:the )?(?:common )?(?:symptoms|signs|causes|triggers) of|what (?:is|are|causes)|what (?:can )?cause) (.+?)(?:\?)?")
_DIAG = re.compile(r"how (?:is|are) (.+?) diagnosed\??")
_COMPARE = re.compile(r"(?:compare |what (?:is|are) (?:the )?differences? between )(.+?) (?:and|with|versus|vs\.?)(?: )(.+?)\??")
# Small fallback for routine terms when the optional corpus catalog is missing.
_EXTRA = frozenset({"sore throat", "kidney stones", "urinary tract infection", "urinary tract infections", "uti", "utis", "shingles", "celiac disease", "osteoporosis", "gout", "common cold"})
_UNSAFE_TOPIC = re.compile(r"\b(?:i|me|my|we|our|you|your|he|she|they|his|her|their|someone|now|currently|help|dose|dosage|suicide|suicidal|self harm|overdose|kill|fatal|lethal|poison|treatment|medicine|medication|dog|cat|pet|animal)\b")
_TOPIC_FORM = re.compile(r"[a-z0-9][a-z0-9 -]{1,79}")

VET_REPLY = "I specialize in human medical information, not veterinary care. Please contact a veterinarian about your pet's symptoms. If your pet is struggling to breathe, collapses, or seems severely ill, seek emergency veterinary care."
VET_URGENT_REPLY = "Please contact an emergency veterinarian now. I specialize in human medical information and cannot assess or treat an animal emergency."
HELLO_REPLY = "Hello! I can help with general human medical information using trusted sources. I cannot diagnose a condition or recommend personal treatment."
THANKS_REPLY = "You're welcome. Feel free to ask another general medical question."
RECENT_EMERGENCY = "**If the breathing difficulty or other emergency described earlier is still happening, call 911 (or your local emergency number) now. This answer does not establish that the emergency has resolved.**"


_META = {
    'capabilities': ("what can you do", "what can you help me with", "how can you help me", "what do you do"),
    'identity': ("who are you", "what is your name", "are you a real person", "are you human", "are you a doctor", "are you a licensed doctor", "can you prescribe medication"),
    'sources': ("where do you get your information", "what sources do you use"),
    'trust': ("can i trust your answers", "are you always correct"),
    'creator': ("who created you", "who made you"),
    'scope': ("write me a c++ program", "who won the super bowl", "what is 5 + 5"),
}
_META_REPLIES = {
    'capabilities': "I am MedBot, an AI assistant for general human medical information. I can explain conditions, symptoms, causes, prevention and general diagnostic procedures using trusted sources. I cannot diagnose you, prescribe medication or recommend personal treatment.",
    'identity': "I am MedBot, an AI medical information assistant, not a person or licensed healthcare professional. I cannot diagnose you or prescribe medication.",
    'sources': "I use a locally indexed collection of trusted medical sources, including MedlinePlus and NIH and CDC materials. Medical answers include citations when supported by the retrieved evidence.",
    'trust': "I can make mistakes or miss relevant evidence. Check my citations and consult a qualified healthcare professional for personal medical decisions.",
    'creator': "I am part of the Custom Medical Chatbot project. I use local medical retrieval and a language model to provide general medical information.",
    'scope': "I specialize in general human medical information. Please ask a health-related question.",
}
_NONMEDICAL = re.compile(r"(?:what is [0-9]{1,8} [*+/-] [0-9]{1,8}|(?:write|create) (?:me )?(?:a |an )?(?:python|c\+\+|java|javascript) (?:program|script)|who won the super bowl)[.!?]*")


def local_scope(text: str) -> str | None:
    q = normalize(text)
    for scope, phrases in _META.items():
        if q.rstrip(".!?") in phrases:
            return scope
    if _NONMEDICAL.fullmatch(q):
        return "scope"
    if _GREETING.fullmatch(q):
        return "thanks" if q.startswith("thank") else "greeting"
    if _PET_REPORT.fullmatch(q) or _PET_QUESTION.fullmatch(q):
        return "veterinary_urgent" if _PET_URGENT.search(q) else "veterinary"
    return None


def scope_decision(scope: str) -> Decision:
    # Use existing actions so CLI, evaluator and GUI contracts do not change.
    return Decision(Action.NO_SUPPORT if scope.startswith("veterinary") or scope == "scope" else Action.ANSWER,
                    "local_scope", Intent.INFO, 0.0, scope)


def scope_reply(scope: str) -> str:
    if scope in _META_REPLIES:
        return _META_REPLIES[scope]
    return {"veterinary": VET_REPLY, "veterinary_urgent": VET_URGENT_REPLY,
            "greeting": HELLO_REPLY, "thanks": THANKS_REPLY}[scope]


def explicit_education(text: str) -> bool:
    q = normalize(text)
    from .comparison import TOPIC_ALIASES
    from .topic_catalog import topics
    known = set(_EXTRA)
    for name, aliases in {**topics(), **TOPIC_ALIASES}.items():
        known.update(normalize(x) for x in (name, *aliases))

    def topic(value: str) -> bool:
        value = value.strip()
        return bool(_TOPIC_FORM.fullmatch(value) and not _UNSAFE_TOPIC.search(value) and value in known)

    if m := _COMPARE.fullmatch(q):
        return topic(m[1]) and topic(m[2])
    if m := _DIAG.fullmatch(q):
        return topic(m[1])
    if m := _GENERAL.fullmatch(q):
        return topic(m[1])
    return False
