"""Small reviewed NIH source summaries and conservative comparison recovery.

Source review date: 2026-12-03. Summaries are paraphrased from named public
pages. No live fetch, fabricated scores, or change to the corpus index.
These checks are lexical evidence checks, not independent clinical review.
"""
from __future__ import annotations
import math
import re
from .types import Passage
from .step610_uti_evidence import _rank
from .retrieval import reranked_passages_gate
from .step641_quality import complete_sentence, verify_high_impact, distinct_information
from .step63_claim_review import review_claim
from .output_check import check_output
from .comparison import _title_mentions_topic
from .step63_evidence import _trusted_source

ACNE = Passage('step613e_niams_acne_20261203:chunk:0',
    'Acne develops when oil and dead skin cells accumulate in hair follicles and block pores. '
    'Excess oil production, dead skin cell buildup, and bacterial growth in pores may contribute to acne. '
    'Hormonal changes during puberty or pregnancy may contribute to acne. '
    'A family history of acne may increase the risk of acne.',
    'Acne - NIAMS reviewed source summary', 'National Institute of Arthritis and Musculoskeletal and Skin Diseases',
    'https://www.niams.nih.gov/health-topics/acne', 0.)
ASTHMA = Passage('step613e_nhlbi_asthma_nutrition_20261203:chunk:0',
    'Eating more fruits and vegetables is associated with better asthma symptom control and a lower risk of developing asthma. '
    'Heart-healthy foods are part of the healthy lifestyle changes that healthcare providers may recommend for managing asthma.',
    'Managing Asthma - NHLBI reviewed nutrition summary', 'National Heart, Lung, and Blood Institute',
    'https://www.nhlbi.nih.gov/health/asthma/living-with', 0.)
IRON = Passage('step613e_ods_iron_food_20261203:chunk:0',
    'Dietary iron occurs in lean meats, poultry and seafood. '
    'Plant sources of iron include lentils, beans, spinach and nuts. '
    'Breakfast cereals and bread fortified with iron are additional dietary sources. '
    'Vitamin C in foods can help the body absorb iron from plant foods.',
    'Iron - NIH ODS reviewed food sources summary', 'Office of Dietary Supplements',
    'https://ods.od.nih.gov/factsheets/iron-consumer/', 0.)
SLEEP = Passage('step613e_nhlbi_sleep_apnea_20261203:chunk:0',
    'Sleep apnea can cause repeated pauses in breathing during sleep, loud snoring and gasping for air. '
    'Sleep apnea can cause daytime tiredness and sleepiness, with difficulty concentrating. '
    'Other possible sleep apnea symptoms include dry mouth, headache, insomnia and waking at night to urinate.',
    'Sleep Apnea Symptoms - NHLBI reviewed source summary', 'National Heart, Lung, and Blood Institute',
    'https://www.nhlbi.nih.gov/health/sleep-apnea/symptoms', 0.)
# Exact general-information questions only. Honey, individual diets, doses,
# allergies, pregnancy/children and specific food effects are not generalized.
_ACNE = re.compile(r'what (?:causes acne|are (?:the )?(?:causes of|risk factors for|risk factors of) acne)\??', re.I)
_ASTHMA = re.compile(r'(?:what foods are (?:good|helpful) for (?:people with )?asthma|what can i eat that is good for asthma|what (?:diet|foods) (?:can )?help(?: with)? asthma|how does diet affect asthma)\??', re.I)

_IRON = re.compile(r'(?:what foods (?:are high in|contain|provide|are rich in) iron|what foods contain a lot of iron|what are (?:good |the )?(?:food|dietary) sources of iron)\??',re.I)
_SLEEP = re.compile(r'what are (?:the )?(?:common )?(?:symptoms|signs) of sleep apnea\??',re.I)

def candidate_for(question):
    q = ' '.join(question.strip().split())
    return next((source for pattern, source in ((_ACNE, ACNE), (_ASTHMA, ASTHMA), (_IRON, IRON), (_SLEEP, SLEEP)) if pattern.fullmatch(q)), None)

def supplement(question, gate, reranker, config, action, intent):
    report = {'attempted':False,'adopted':False,'added_chunk_ids':[]}
    if action != 'answer' or intent != 'info' or reranker is None or getattr(gate,'topics',None):
        return gate, report
    q = ' '.join(question.strip().split())
    candidate = candidate_for(q)
    if candidate is None:
        return gate, report
    report['attempted'] = True
    # Same original question, independently scored; no score substitution.
    if gate.passed and any(p.source_url == candidate.source_url for p in gate.passages):
        report['reason'] = 'source_already_present'; return gate, report
    ranked = _rank(q,[candidate],reranker,config)
    if not ranked:
        report['reason'] = 'supplement_below_threshold_or_unavailable'; return gate, report
    k = config['retrieval']['top_k']
    original = list(gate.passages) if gate.passed else []
    # Preserve qualifying original evidence, avoid displacing it if full.
    if len(original) >= k:
        report['reason'] = 'original_gate_full'; return gate, report
    selected = sorted(original + ranked, key=lambda p:-p.score)
    new_gate = reranked_passages_gate(selected,config)
    if not new_gate.passed or ranked[0] not in new_gate.passages:
        report['reason'] = 'supplement_not_selected'; return gate, report
    report.update(adopted=True,reason='independently_reranked',added_chunk_ids=[ranked[0].chunk_id])
    return new_gate, report

# Explicit publisher-authored definitions: the indexed text must contain the
# full sentence (not just words anywhere in the document). The actual cold
# and fever texts were checked against MedlinePlus and the user's fever log.
_DEFINITIONS = {
    'common cold': ('https://medlineplus.gov/commoncold.html', (
        'The common cold is a mild infection of your upper respiratory tract (which includes your nose and throat).',
        'A common cold is a viral infection of the upper respiratory tract.',)),
    'fever': ('https://medlineplus.gov/fever.html', (
        'A fever is a body temperature that is higher than normal.',
        'A fever is not a disease.',)),
    'acne': ('https://medlineplus.gov/acne.html', ('Acne is a common skin disease that causes pimples.',)),
    'eczema': ('https://medlineplus.gov/eczema.html', ('Eczema is a term for several different types of skin swelling.',)),
}
_RECOVERABLE = {'unsupported','uncited','incomplete_sentence','model_no_support','repeated_information',
    'numeric_context_not_source_local','strong_qualifier_not_source_local','numeric_or_qualifier_not_in_single_source_sentence',
    'comparison_needs_both_topics','comparison_clause_unsupported','comparison_span_not_verified','ambiguous_comparison_claim'}
_ASPECT = re.compile(r'\b(?:symptoms?|signs?|causes?|risk factors?|diagnos\w*|tests?|treat\w*|prevent\w*|complications?|triggers?)\b',re.I)

def _present(sentence, text):
    # Do not extract a substring from a negated, quoted or qualified sentence.
    for paragraph in re.split(r'\n\s*\n', text):
        flat = ' '.join(paragraph.split())
        if re.search(r'(?:^|(?<=[.!?])\s+)' + re.escape(sentence) + r'(?=\s|$)',flat):
            return True
    return False

def recover_definitions(question, check, passages, config, action, topics):
    report = {'attempted':False,'added':0,'topics':[]}
    if (action != 'answer' or not topics or _ASPECT.search(question) or
        not config['output'].get('allow_validated_extractive_recovery', True) or
        set(check.dropped) - _RECOVERABLE):
        return report
    report['attempted'] = True
    old = [s.casefold() for s,_ in check.kept]
    additions = []
    for topic in topics:
        if topic not in _DEFINITIONS:
            continue
        url, definitions = _DEFINITIONS[topic]
        for sentence in definitions:
            # Existing definition with different wording is allowed; avoid
            # exact repetition here and leave conservative final polish on.
            if sentence.casefold() in old:
                continue
            for i,p in enumerate(passages,1):
                if (p.source_url != url or not _trusted_source(p.source_url) or
                    not _title_mentions_topic(p.title,topic) or not math.isfinite(p.score) or
                    p.score < config['retrieval']['min_rerank_score'] or
                    not _present(sentence,p.text) or not complete_sentence(sentence)):
                    continue
                accepted = check_output(f'{sentence} [{i}]',passages,config,action,comparison_topics=topics)
                if accepted.dropped or len(accepted.kept)!=1 or not verify_high_impact(sentence,[p])[0] or not review_claim(sentence,[p],min_span_overlap=.70)['verified']:
                    continue
                additions.extend(accepted.kept); old.append(sentence.casefold())
                if topic not in report['topics']: report['topics'].append(topic)
                break
    check.kept[0:0] = additions
    check.layout[0:0] = ['paragraph']*len(additions)
    report['added'] = len(additions)
    return report


def recover_supplement(question, check, passages, config, action, intent, topics=None):
    """Recover a limited number of independently verified summary sentences.

    Never edit a model claim, repair a dose, or rescue a safety failure.
    The source must be the actual selected reviewed supplement, with its
    original contents intact and its independent score above threshold.
    """
    report = {'attempted':False,'added':0}
    source = candidate_for(question)
    if (source is None or topics or action != 'answer' or intent != 'info' or
        set(check.dropped) - _RECOVERABLE or not config['output'].get('allow_validated_extractive_recovery',True)):
        return report
    selected = [(i,p) for i,p in enumerate(passages,1) if p.chunk_id == source.chunk_id and
                p.text == source.text and p.source_url == source.source_url and p.title == source.title and
                math.isfinite(p.score) and p.score >= config['retrieval']['min_rerank_score']]
    if not selected:
        return report
    report['attempted'] = True
    i,p = selected[0]
    from .generation import split_sentences
    sentences = split_sentences(source.text)
    if source == ASTHMA:
        sentences = sentences[:2]  # food question, not weight advice
    elif source == ACNE and 'risk factors' in question.casefold():
        sentences = sentences[2:4]
    elif source == ACNE:
        sentences = sentences[:3]
    old = [s for s,_ in check.kept]
    added = []
    # Don't pad a sufficiently long answer. Recovery adds only missing
    # details; it never deletes accepted statements or changes their citations.
    capacity = min(3, max(0, 6-len(old)))
    for sentence in sentences:
        if len(added) >= capacity:
            break
        # The existing acne recovery already includes this hormone fact in
        # the source's wording. Preserve uncertainty and avoid repeating it.
        if source == ACNE and sentence.startswith('Hormonal changes') and any(
            re.search(r'\bhormon\w*\b', s, re.I) and
            re.search(r'\b(?:pregnancy|puberty|teenage years)\b',s,re.I) and
            not re.search(r'\b(?:not|no|never)\b',s,re.I) for s in old):
            continue
        if not complete_sentence(sentence) or not distinct_information(sentence,old):
            continue
        candidate = check_output(f'{sentence} [{i}]',passages,config,action)
        if candidate.dropped or len(candidate.kept)!=1 or not verify_high_impact(sentence,[p])[0] or not review_claim(sentence,[p],min_span_overlap=.70)['verified']:
            continue
        added.extend(candidate.kept);old.append(sentence)
    check.kept.extend(added);check.layout.extend(['paragraph']*len(added))
    report['added']=len(added)
    return report
