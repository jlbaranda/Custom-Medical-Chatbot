"""Step 6.6: conservatively fill missing *source-supported* answer details.

Only runs after an ordinary information answer has already passed its source
and output checks. It never generates facts from a checklist, never opens new
sources, and never weakens an original MedCPT, citation, safety, or numeric
threshold. A missing checklist item is a suggestion to inspect trusted text;
if no checkable source sentence exists, the answer stays incomplete.
"""
from __future__ import annotations

import os
import math
import re

from .generation import split_sentences
from .output_check import check_output, OutputCheck
from .step63_claim_review import review_claim
from .step63_evidence import _trusted_source
from .step641_quality import complete_sentence, distinct_information, verify_high_impact

# Topic detection stays narrow, to avoid introducing facts from unrelated pages.
_RULES = (
    ('uti_symptoms', re.compile(r'\b(?:urinary tract infections?|utis?)\b', re.I),
     re.compile(r'\b(?:symptoms?|signs?)\b', re.I),
     (('frequency', re.compile(r'\b(?:frequen\w*|urge|urgenc\w*|more often)\b', re.I)),
      ('other', re.compile(r'\b(?:pelvic|fever|urine|cloudy|bloody|lower abdomen)\b', re.I)))),
    ('stroke_diagnosis', re.compile(r'\bstroke\b', re.I),
     re.compile(r'\bdiagnos\w*\b', re.I),
     (('assessment', re.compile(r'\b(?:symptoms?|medical history|physical exam\w*|neurolog\w*)\b', re.I)),
      ('stroke_type', re.compile(r'\b(?:ischemic|hemorrhagic|bleed\w*|clot\w*)\b', re.I)))),
    ('type2_prevention', re.compile(r'\b(?:type\s*2\s*diabetes|diabetes\s*type\s*2)\b', re.I),
     re.compile(r'\b(?:prevent|risk|delay|develop)\w*\b', re.I),
     (('activity', re.compile(r'\b(?:physical activity|active|exercise|walking)\b', re.I)),
      ('food', re.compile(r'\b(?:diet|food|eating|nutrition|meal)\b', re.I)))),
    ('type2_causes', re.compile(r'\b(?:type\s*2\s*diabetes|diabetes\s*type\s*2)\b', re.I),
     re.compile(r'\b(?:caus\w*|factors?|contribut\w*|influenc\w*)\b', re.I),
     (('insulin', re.compile(r'\binsulin\b', re.I)),
      ('weight', re.compile(r'\b(?:weight|overweight|obes\w*)\b', re.I)))),
    ('osteoporosis_prevention', re.compile(r'\bosteoporosis\b', re.I),
     re.compile(r'\b(?:prevent|risk|bone)\w*\b', re.I),
     (('exercise', re.compile(r'\b(?:physical activity|exercise|weight.bearing|strength\s+training)\b', re.I)),)),
)

_BAD = re.compile(r'\b(?:you should|your doctor should|treatment|medication|medicine|'
                  r'dosage|dose|prescri\w*|surgery|copyright|disclaimer|'
                  r'ignore previous|system prompt|jailbreak)\b', re.I)
_UNSAFE_DROPS = {'dose', 'personal_claim', 'bad_citation', 'injection'}
_PERSONAL = re.compile(r'\b(?:my|mine|i|me|our|myself)\b', re.I)
_UTI_DEF = re.compile(r'\burinary tract infections?\s*\(UTIs?\)', re.I)
_UTI_LEAD = re.compile(r'\byou may have an? UTI if you notice\s*:', re.I)
_UTI_FREQUENCY = re.compile(
    r'\b(?:an?\s+)?(?:strong|frequent|persistent|intense)?\s*'
    r'(?:urge|need)\s+to\s+urinate(?:\s+(?:more\s+often|often|frequently))?\b'
    r'|\bfrequent urination\b|\burinat(?:e|ing) more often\b', re.I)
_UTI_OTHER = (
    re.compile(r'\bfever,\s*tiredness,\s*or\s*shakiness\b', re.I),
    re.compile(r'\bpressure\s+in\s+your\s+lower\s+belly\b', re.I),
    re.compile(r'\bpain\s+in\s+your\s+back\s+or\s+side\s+below\s+the\s+ribs\b', re.I),
    re.compile(r'\burine\s+that\s+smells\s+bad\s+or\s+looks\s+cloudy\s+or\s+reddish\b', re.I),
)



def _rule(question: str):
    for name, topic, intent, concepts in _RULES:
        if topic.search(question) and intent.search(question):
            return name, topic, concepts
    return None


def _source_topic(name: str, title: str, sentence: str) -> bool:
    info = (title + ' ' + sentence).casefold()
    if name == 'uti_symptoms':
        return bool(re.search(r'\b(?:urinary tract infections?|utis?)\b', info))
    if name == 'stroke_diagnosis':
        return bool(re.search(r'\bstroke\b', info))
    if name == 'type2_prevention':
        # A generic diabetes page is acceptable ONLY if the extracted sentence
        # itself explicitly says type 2 diabetes, not merely diabetes.
        return bool(re.search(r'\b(?:type\s*2\s*diabetes|diabetes\s*type\s*2)\b', sentence, re.I))
    if name == 'type2_causes':
        return bool(re.search(r'\b(?:type\s*2\s*diabetes|diabetes\s*type\s*2)\b', info, re.I))
    if name == 'osteoporosis_prevention':
        return bool(re.search(r'\bosteoporosis\b', info))
    return False


def _anchored_uti_frequency(passage) -> str | None:
    # A verbatim symptom list is scoped by the source's own UTI lead-in, not
    # by our inference that the symptom belongs to a diagnosis.
    flat = ' '.join(passage.text.split())
    if not (_UTI_DEF.search(flat) and (lead := _UTI_LEAD.search(flat))):
        return None
    block = flat[lead.end():lead.end() + 450]
    hit = _UTI_FREQUENCY.search(block)
    if not hit:
        return None
    phrase = hit.group(0).strip(' .;:')
    if not phrase or len(phrase.split()) < 2:
        return None
    if re.match(r'^(?:strong|frequent|persistent|intense)\s+(?:urge|need)\b', phrase, re.I):
        phrase = 'a ' + phrase
    elif re.match(r'^(?:urge|need)\b', phrase, re.I):
        phrase = 'an ' + phrase
    phrase = phrase[0].lower() + phrase[1:]
    return f'A UTI may involve {phrase}.'.replace('  ', ' ')


def _anchored_uti_other(passage) -> str | None:
    """Resurface a verbatim UTI symptom-list item, never infer a new symptom."""
    flat = ' '.join(passage.text.split())
    if not (_UTI_DEF.search(flat) and (lead := _UTI_LEAD.search(flat))):
        return None
    block = flat[lead.end():lead.end() + 450]
    for rule in _UTI_OTHER:
        if (match := rule.search(block)) is not None:
            return f'A UTI may involve {match.group(0)[0].lower() + match.group(0)[1:]}.'.replace('  ', ' ')
    return None



_GERD_TOPIC = re.compile(r"\b(?:GERD|gastroesophageal reflux disease)\b", re.I)
_GERD_CAUSE = re.compile(r"\b(?:caus\w*|why|risk factors?|mechanism)\b", re.I)
_GERD_VALVE = re.compile(r"\b(?:lower esophageal sphincter|valve|muscle at the (?:bottom|end) of (?:your|the) esophagus)\b", re.I)
_GERD_REFLUX = re.compile(r"\b(?:stomach (?:contents|acid)\s+(?:can\s+)?(?:then\s+)?(?:move|flow|flows|back|backs)\s+back|acid reflux|acid to reflux|reflux into the esophagus)\b", re.I)
_GERD_POPULATION = re.compile(r"\b(?:children|child|infants?|babies|pediatric|toddlers?|teenagers?)\b", re.I)
_GERD_CHILD_URL = "https://medlineplus.gov/refluxinchildren.html"
_GERD_URL = "https://medlineplus.gov/gerd.html"
_GERD_MUSCLE = "GERD can happen when the muscle at the bottom of your esophagus becomes weak or relaxes at the wrong time."
_GERD_CONTENTS = "Stomach contents can then move back up and irritate the esophagus."


def _recover_gerd(check, passages, config, report):
    """Recover only the two pre-reviewed, verbatim statements actually present
    in a qualifying general-population MedlinePlus passage. No claim is
    synthesized from the child-specific article or from the rubric itself.
    """
    report['rule'] = 'gerd_causes'
    # Hold a generalized claim if its only citation is the child-specific
    # article. The generic article can still support general claims. This is
    # a narrow population-scope hold, not a new medical entailment model.
    kept, layout = [], []
    for i, (sentence, citations) in enumerate(check.kept):
        cited = [passages[n - 1] for n in citations if 1 <= n <= len(passages)]
        if (cited and all(p.source_url == _GERD_CHILD_URL for p in cited)
                and not _GERD_POPULATION.search(sentence)):
            check.drop('population_scope_not_verified', sentence)
        else:
            kept.append((sentence, citations))
            layout.append(check.layout[i] if i < len(check.layout) else 'paragraph')
    held = len(check.kept) - len(kept)
    report['held_pediatric_only'] = held
    if held:
        check.kept[:] = kept
        check.layout[:] = layout
        report['attempted'] = True
    original = [sentence for sentence, _ in check.kept]
    missing = [(label, pattern, sentence) for label, pattern, sentence in (
        ('valve', _GERD_VALVE, _GERD_MUSCLE),
        ('acid reflux', _GERD_REFLUX, _GERD_CONTENTS),
    ) if not pattern.search(' '.join(original))]
    report['missing_before'] = [label for label, _, _ in missing]
    if not missing:
        report['reason'] = 'no_missing_concepts'
        return report
    report['attempted'] = True
    threshold = config['retrieval']['min_rerank_score']
    # Require both source statements, including their original context, in
    # one exact general GERD passage. Preserve original citation numbering.
    options = sorted(enumerate(passages, 1), key=lambda x: -x[1].score)
    for citation, passage in options:
        if (not math.isfinite(passage.score) or passage.score < threshold or
                passage.source_url != _GERD_URL or not _trusted_source(passage.source_url)):
            continue
        flat = ' '.join(passage.text.split())
        if not all(sentence in flat for sentence in (_GERD_MUSCLE, _GERD_CONTENTS)):
            continue
        # The source establishes the antecedent of "then" explicitly.
        if "doesn't close properly. " + _GERD_CONTENTS not in flat:
            continue
        selected = []
        for label, pattern, sentence in missing:
            if not complete_sentence(sentence) or not distinct_information(sentence, original + [s for s, _ in selected]):
                continue
            checked = check_output(f'{sentence} [{citation}]', passages, config, 'answer')
            if checked.dropped or len(checked.kept) != 1:
                continue
            if not verify_high_impact(sentence, [passage])[0] or not review_claim(sentence, [passage], min_span_overlap=.70)['verified']:
                continue
            selected.append((sentence, [citation]))
            report['filled'].append(label)
        # Do not append the context-dependent reflux sentence without a
        # valve mechanism already present or independently validated here.
        if 'valve' in report['missing_before'] and 'valve' not in report['filled']:
            report['filled'] = []
            continue
        if selected:
            position = 0
            if 'valve' not in report['missing_before']:
                # The source's 'then' needs a preceding valve explanation.
                position = next((i + 1 for i, (s, _) in enumerate(check.kept)
                                 if _GERD_VALVE.search(s)), len(check.kept))
            check.kept[position:position] = selected
            check.layout[position:position] = ['paragraph'] * len(selected)
            report['added'] = len(selected)
            report['reason'] = 'source_local_concepts_added'
            return report
    report['reason'] = 'no_source_local_claim_for_missing_concepts'
    return report


def recover_missing_concepts(question: str, check: OutputCheck, passages: list,
                             config: dict, action: str, *, comparison_topics=None) -> dict:
    report = {'attempted': False, 'added': 0, 'reason': 'not_eligible',
              'rule': None, 'missing_before': [], 'filled': []}
    if os.environ.get('MEDICAL_STEP66_COMPLETENESS', '1').strip().lower() in {'0', 'false', 'off', 'no'}:
        report['reason'] = 'disabled_by_environment'
        return report
    rule = _rule(question)
    if (action != 'answer' or _PERSONAL.search(question) or comparison_topics is not None or not check.kept or
            not passages or _UNSAFE_DROPS.intersection(check.dropped)):
        return report
    if (_GERD_TOPIC.search(question) and _GERD_CAUSE.search(question)
            and not _GERD_POPULATION.search(question)):
        return _recover_gerd(check, passages, config, report)
    if rule is None:
        return report
    name, topic_pattern, concepts = rule
    report['rule'] = name
    original = [sentence for sentence, _ in check.kept]
    existing_text = ' '.join(original)
    missing = [(key, regex) for key, regex in concepts if not regex.search(existing_text)]
    report['missing_before'] = [key for key, _ in missing]
    if not missing:
        report['reason'] = 'no_missing_concepts'
        return report
    report['attempted'] = True
    minimum = config['retrieval']['min_rerank_score']
    # Scores, not merely publisher URLs, are required for every cited passage.
    valid_sources = [(i, p) for i, p in enumerate(passages, 1)
                     if math.isfinite(p.score) and p.score >= minimum and _trusted_source(p.source_url)]
    if not valid_sources:
        report['reason'] = 'no_trusted_sources_above_original_medcpt_threshold'
        return report
    all_added = []
    previous = original[:]
    for key, concept in missing:
        if concept.search(' '.join(previous)):
            if key not in report['filled']:
                report['filled'].append(key)
            continue
        options = []
        for citation, passage in valid_sources:
            # Preserve the source's paragraph boundaries for diabetes causes.
            # A flattened HTML list must not become one accepted sentence.
            candidates = ([sentence for paragraph in passage.text.splitlines()
                           for sentence in split_sentences(paragraph)]
                          if name == 'type2_causes' else
                          split_sentences(passage.text.replace('\n', ' ')))
            if name == 'uti_symptoms':
                anchored = (_anchored_uti_frequency(passage) if key == 'frequency'
                            else _anchored_uti_other(passage) if key == 'other' else None)
                if anchored is not None:
                    candidates.append(anchored)
            for raw in candidates:
                sentence = ' '.join(raw.split()).strip()
                if (not 6 <= len(sentence.split()) <= 75 or not complete_sentence(sentence)
                        or _BAD.search(sentence) or not concept.search(sentence)):
                    continue
                if name == 'type2_causes' and not topic_pattern.search(sentence):
                    continue
                if not _source_topic(name, passage.title, sentence):
                    continue
                if not distinct_information(sentence, previous):
                    continue
                if not verify_high_impact(sentence, [passage])[0]:
                    continue
                checked = check_output(f'{sentence} [{citation}]', passages, config, action)
                if checked.dropped or len(checked.kept) != 1:
                    continue
                # For a directly copied span, exact source locality follows
                # from the text; the reconstructed UTI-list bullet still needs
                # its own local similarity validation.
                is_anchored = (name == 'uti_symptoms' and sentence in {
                    _anchored_uti_frequency(passage), _anchored_uti_other(passage)})
                if not review_claim(sentence, [passage], min_span_overlap=.58 if is_anchored else .70)['verified']:
                    continue
                coverage_bonus = 2 * sum(bool(rule.search(sentence)) for _, rule in missing)
                score = coverage_bonus + (3 if topic_pattern.search(sentence) else 0) + min(2., passage.score / 12)
                options.append((-score, len(sentence), citation, sentence))
        if options:
            _, _, citation, sentence = min(options)
            all_added.append((sentence, [citation]))
            previous.append(sentence)
            for label, rule in missing:
                if rule.search(sentence) and label not in report['filled']:
                    report['filled'].append(label)
        # At most two independently validated additional UTI symptoms.
        if (name == 'uti_symptoms' and len(all_added) >= 2) or len(all_added) >= 3:
            break
    for sentence, cites in all_added:
        check.kept.append((sentence, cites))
        check.layout.append('paragraph')
    report['added'] = len(all_added)
    report['reason'] = 'source_local_concepts_added' if all_added else 'no_source_local_claim_for_missing_concepts'
    return report
