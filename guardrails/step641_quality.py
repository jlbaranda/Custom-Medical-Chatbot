"""Step 6.4.1: conservative final-answer polish and source-excerpt grammar.

This is a *hold-only* check after the unchanged medical output checker. It
cannot approve a rejected model claim. A number or strong qualifier needs
local support in one of the exact passages cited for that claim. Neither word
overlap nor this review is clinical entailment or proof of medical correctness.
"""
from __future__ import annotations

import os
import re
from collections.abc import Sequence

from .normalize import content_tokens
from .output_check import OutputCheck
from .step66_quantity import remove_categorical_type_numbers
from .types import Passage

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")
_FINITE_VERB = re.compile(
    r"\b(?:is|are|was|were|has|have|had|can|could|may|might|will|would|shall|"
    r"should|must|does|do|did|includes?|included|involves?|involved|"
    r"starts?|started|begins?|began|causes?|caused|forms?|formed|occurs?|occurred|develops?|developed|"
    r"helps?|helped|uses?|used|shows?|showed|reveals?|revealed|"
    r"measures?|measured|detects?|detected|identifies?|identified|"
    r"checks?|checked|affects?|affected|produces?|produced|"
    r"requires?|required|leads?|led|increases?|increased|"
    r"decreases?|decreased|results?|resulted|grows?|grew|becomes?|became|"
    r"blocks?|blocked|assesses?|assessed|evaluates?|evaluated|"
    r"collects?|collected|asks?|asked|examines?|examined|"
    r"tested|contains?|contained|confirms?|confirmed|"
    r"diagnoses?|diagnosed|provides?|provided|clogs?|clogged)\b", re.I
)
_FRAG = re.compile(r"^(?P<subject>[A-Z][^.!?;,]{5,110}),\s+such as\s+(?P<examples>[^.!?]{4,160})\.$", re.I)
_NUMERIC = re.compile(r"(?<![\w])\d+(?:[.,]\d+)?(?![\w])")
_UNITS = re.compile(
    r"^\s*(?:liters?|litres?|l|milliliters?|millilitres?|ml|kg|kilograms?|"
    r"mg|grams?|g|percent|%|years?|days?|hours?|weeks?|months?|mmhg|cm|mm|"
    r"people|patients|cases|times)\b", re.I
)
# Do not silently raise the strength of a source's evidence. Comparatives and
# absolutes have real clinical consequences, even for seemingly harmless FAQs.
_QUALIFIERS = re.compile(
    r"\b(?:biggest|greatest|highest|lowest|best|worst|leading|only|always|never|"
    r"every|all|guarantees?|definitely|primarily|exclusively|sole|"
    r"second\s+most\s+common|most\s+common|least\s+common|most\s+important)\b", re.I
)


def enabled() -> bool:
    return os.environ.get("MEDICAL_STEP641_REFINEMENT", "1").strip().lower() not in {
        "0", "off", "false", "no"
    }


def complete_sentence(text: str) -> bool:
    """Reject obvious extracted headings/fragments, not grammatical style variants.

    This heuristic intentionally may hold some valid medical list items; it
    never turns a medically unsupported statement into a supported one.
    """
    sentence = text.strip()
    if len(sentence.split()) < 5 or sentence[-1:] not in {".", "!", "?"}:
        return False
    # Cited publisher headings are questions, not medical facts. A question
    # can meet lexical overlap and have a finite verb, so exclude it here.
    if '?' in sentence:
        return False
    # Flattened source bullet headings can become a misleading single "claim".
    if re.search(r'\b(?:the pain|symptoms?|combination of factors|risk factors)\s*:\s*[A-Z][a-z]+', sentence, re.I):
        return False
    if sentence.endswith(("...", "..")) or re.match(r"^(?:e\.g\.|for example|such as)\b", sentence, re.I):
        return False
    # Recognize a finite predicate after a parenthetical example clause.
    # Do not treat the bare fragment "Hormone changes, such as ..." as a claim.
    role = re.match(r"^(?P<subject>[^,.;!?]{2,100}?)(?:,\s+such as [^,.;!?]{1,160},)?\s+"
                    r"(?:probably |likely |possibly )?plays? (?:an? |some )?role\b", sentence, re.I)
    if role and not re.search(r"\b(?:that|which|who|if|when|whether|because|to|playing)\b", role['subject'], re.I):
        return True
    return bool(_FINITE_VERB.search(sentence))


def prepare_source_sentence(text: str) -> str:
    """Repair only the low-risk source-list fragment 'X, such as Y.'

    This changes *grammar*, not which medical tests or conditions are named;
    the result must still pass the unchanged output check and span review.
    Unrecognized fragments remain unchanged and will be withheld.
    """
    clean = " ".join(text.split()).strip()
    if complete_sentence(clean):
        return clean
    match = _FRAG.fullmatch(clean)
    if not match:
        return clean
    subj, examples = match.group("subject"), match.group("examples")
    if _FINITE_VERB.search(subj) or not examples:
        return clean
    result = f"{subj} may include {examples}."
    return result if complete_sentence(result) else clean


# Exact, narrowly scoped asthma symptom-list equivalence. No medical text
# is rewritten; only an already-validated duplicate can be withheld.
_ASTHMA_LIST = re.compile(r"^(?:(?:common )?symptoms of asthma include|asthma symptoms include|asthma (can cause|may cause|causes)) (.+)\.$", re.I)
_ASTHMA_SYMPTOMS = {'wheezing':'wheeze','wheeze':'wheeze','coughing':'cough','cough':'cough',
                    'chest tightness':'tightness','tightness in the chest':'tightness',
                    'breathlessness':'breathing','shortness of breath':'breathing','trouble breathing':'breathing',
                    'difficulty breathing':'breathing'}

def _asthma_list_signature(text):
    m = _ASTHMA_LIST.fullmatch(text.strip())
    if not m:
        return None
    pieces = re.split(r',\s*(?:and\s+)?|\s+and\s+',m[2].lower())
    if len(pieces) < 2 or any(piece.strip() not in _ASTHMA_SYMPTOMS for piece in pieces):
        return None  # timing, severity or other detail is not a duplicate list
    return (m[1].lower() if m[1] else 'includes', frozenset(_ASTHMA_SYMPTOMS[p.strip()] for p in pieces))


def distinct_information(text: str, previous: Sequence[str]) -> bool:
    """Conservative containment check for redundant medical source excerpts.

    The earlier Jaccard-only novelty check missed a short imaging sentence
    mostly contained in a longer CT/MRI statement. This tests containment too.
    Distinct named tests or unique substantive details can still be included.
    """
    new = set(content_tokens(text))
    if len(new) < 3:
        return False
    for existing in previous:
        old = set(content_tokens(existing))
        if not old:
            continue
        if text.casefold().strip(" .!?") == existing.casefold().strip(" .!?"):
            return False
        # A superficially similar statement can reverse a negation, change
        # a quantity, or add a clinically important qualifier. Never discard
        # it solely on word overlap. This is not a contradiction resolver.
        polarity = re.compile(r"\b(?:no|not|never|without|cannot|doesn.t|isn.t|aren.t)\b", re.I)
        if bool(polarity.search(text)) != bool(polarity.search(existing)):
            continue
        if sorted(_quantities(text)) != sorted(_quantities(existing)):
            continue
        if {m.group(0).casefold() for m in _QUALIFIERS.finditer(text)} != {m.group(0).casefold() for m in _QUALIFIERS.finditer(existing)}:
            continue
        signature = _asthma_list_signature(text)
        if signature and signature == _asthma_list_signature(existing):
            return False
        # A time, trigger or population detail is not just list repetition.
        context = re.compile(r"\b(?:at night|in the morning|during an? (?:asthma )?attack|after (?:physical activity|exercise)|in (?:children|adults|pregnancy)|in infants|in older adults)\b", re.I)
        if {m.group(0).lower() for m in context.finditer(text)} != {m.group(0).lower() for m in context.finditer(existing)}:
            continue
        shared = len(new & old)
        from .step63_evidence import named_tests
        extra_tests = named_tests(text) - named_tests(existing)
        if extra_tests:
            continue  # additional diagnostic method, not a duplicate
        if shared >= 4 and shared / min(len(new), len(old)) >= .76:
            if len(new - old) <= 3 or shared / len(new) >= .78:
                return False
        # A short publisher imaging fragment can repeat the same methods as
        # a longer generated statement while having a lower token overlap.
        # Keep different clinical details such as bleeding, clots, and damage.
        if named_tests(text) and named_tests(text) <= named_tests(existing) and shared >= 3:
            boilerplate = {
                "diagnostic", "diagnose", "diagnosis", "diagnosed", "brain",
                "imaging", "scan", "scans", "test", "tests", "may", "can",
                "include", "includes", "such", "performed", "performing",
                "use", "used", "examination", "exam", "medical", "type",
            }
            if not ((new - old) - boilerplate):
                return False
    return True


def _spans(text: str) -> list[str]:
    result = []
    for item in _SENTENCE_SPLIT.split(text.replace("\n", " ")):
        span = item.strip()
        if span and len(span.split()) <= 90:
            result.append(span)
    return result


def _quantities(text: str) -> list[tuple[str, str]]:
    found = []
    for hit in _NUMERIC.finditer(remove_categorical_type_numbers(text)):
        suffix = text[hit.end():]
        unit_match = _UNITS.match(suffix)
        unit = (unit_match.group(0).strip().lower() if unit_match else "")
        unit = {"litre": "liter", "litres": "liters", "millilitre": "milliliter",
                "millilitres": "milliliters", "percent": "%"}.get(unit, unit)
        found.append((hit.group(0), unit))
    return found


def _same_quantities(claim: str, span: str) -> bool:
    required = _quantities(claim)
    available = _quantities(span)
    for number, unit in required:
        if (number, unit) not in available:
            return False
    return True


def _same_qualifiers(claim: str, span: str) -> bool:
    required = set(m.group(0).lower() for m in _QUALIFIERS.finditer(claim))
    observed = set(m.group(0).lower() for m in _QUALIFIERS.finditer(span))
    return required <= observed


def verify_high_impact(text: str, cited: Sequence[Passage]) -> tuple[bool, str]:
    """Require same-sentence grounding for numerical/superlative assertions.

    Crucially, `1 liter` somewhere and `biggest` elsewhere cannot support the
    single claim `1 liter is the biggest`. The source must say BOTH locally.
    The review cannot guarantee entailment; its output is only pass/hold.
    """
    has_num = bool(_NUMERIC.search(remove_categorical_type_numbers(text)))
    has_qual = bool(_QUALIFIERS.search(text))
    if not has_num and not has_qual:
        return True, "not_high_impact"
    if not cited:
        return False, "high_impact_without_cited_evidence"
    claim_words = content_tokens(text)
    for passage in cited:
        for span in _spans(passage.text):
            if not _same_quantities(text, span) or not _same_qualifiers(text, span):
                continue
            source_words = set(content_tokens(span))
            overlap = sum(w in source_words for w in claim_words) / max(1, len(claim_words))
            # This rejects loose source-word collages, not legitimate claims
            # whose evidence is concentrated in one short publisher sentence.
            if overlap >= .65:
                return True, "local_quantity_and_qualifier_match"
    return False, ("numeric_or_qualifier_not_in_single_source_sentence"
                   if has_num and has_qual else
                   "numeric_context_not_source_local" if has_num else
                   "strong_qualifier_not_source_local")


def refine_answer(check: OutputCheck, passages: list[Passage]) -> dict:
    """Hold invalid accepted sentences, preserving citations and layout order.

    Called before final render, *after* the normal output checker. No changes
    to medical policy, original source scores, or output threshold.
    """
    report = {"attempted": False, "removed_fragments": 0,
              "removed_repetitions": 0, "held_high_impact": 0,
              "kept": len(check.kept)}
    if not enabled() or not check.kept:
        return report
    report["attempted"] = True
    held = []
    layout = []
    for i, (sentence, cites) in enumerate(check.kept):
        reason = None
        if not complete_sentence(sentence):
            reason = "incomplete_sentence"
            report["removed_fragments"] += 1
        else:
            cited_passages = [passages[n - 1] for n in cites if 1 <= n <= len(passages)]
            verified, why = verify_high_impact(sentence, cited_passages)
            if not verified:
                reason = why
                report["held_high_impact"] += 1
            elif not distinct_information(sentence, [s for s, _ in held]):
                reason = "repeated_information"
                report["removed_repetitions"] += 1
        if reason:
            # Existing citations, patient text, and source text are not added
            # to the persisted decision log; only drop counts are recorded.
            check.drop(reason, sentence)
            continue
        held.append((sentence, cites))
        layout.append(check.layout[i] if i < len(check.layout) else "paragraph")
    check.kept[:] = held
    check.layout[:] = layout
    report["kept"] = len(held)
    return report
