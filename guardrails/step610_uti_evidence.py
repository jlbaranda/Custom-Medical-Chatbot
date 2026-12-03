"""Bounded local UTI evidence supplement, not a new diagnostic system.

The small source snapshots are reviewed paraphrases, not verbatim article
copies or clinical review. Source URLs identify the original government pages.
Each candidate must be independently reranked at the original threshold.
Only ordinary informational answers may adopt these passages. No network IO.
"""
from __future__ import annotations

from dataclasses import replace
import math
import os
import re

from .comparison import _title_mentions_topic, _topic_question
from .generation import split_sentences
from .output_check import check_output
from .retrieval import reranked_passages_gate
from .source_alignment import mentioned_topics
from .step63_claim_review import review_claim
from .step63_evidence import _trusted_source
from .step641_quality import complete_sentence, distinct_information, verify_high_impact
from .types import Passage

CDC_URL = 'https://www.cdc.gov/uti/about/index.html'
NIDDK_URL = ('https://www.niddk.nih.gov/health-information/urologic-diseases/'
             'bladder-infection-uti-in-adults/diagnosis')
# Source review: 2026-12-03. The original CDC overview covers all ages; the
# NIDDK page is specifically about adult bladder infections, not every UTI.
# Keep that population/site qualification in all extracted statements.
CDC = Passage('step610_cdc_uti_20261203:chunk:0',
    'Urinary tract infections (UTIs) are infections that usually occur when bacteria enter the urethra and infect the urinary tract. '
    'A urinary tract infection can affect the bladder or kidneys. '
    'A healthcare professional may diagnose a urinary tract infection by asking about symptoms, performing a physical exam, and ordering urine tests if needed. '
    'Urinary tract infections that affect the bladder can cause painful urination, frequent urination, and lower abdominal discomfort. '
    'For recurrent urinary tract infections, a healthcare professional may order a urine culture.',
    'Urinary Tract Infections (UTIs) - CDC reviewed source summary',
    'Centers for Disease Control and Prevention', CDC_URL, 0.)
NIDDK = Passage('step610_niddk_uti_20261203:chunk:0',
    'Clinicians use medical history, physical examination, and laboratory tests to diagnose adult bladder infections. '
    'For adult bladder infections, urinalysis checks the urine for blood and white blood cells. '
    'For adult bladder infections, a urine culture can identify common bacteria in the urine. '
    'Blood tests may help identify a more serious infection such as a kidney infection. '
    'Imaging or other tests may be used to investigate repeated bladder infections.',
    'Urinary Tract Infections (UTIs) - Diagnosis of Bladder Infection in Adults - NIDDK reviewed source summary',
    'National Institute of Diabetes and Digestive and Kidney Diseases', NIDDK_URL, 0.)

_UTI = re.compile(r'\b(?:urinary tract infections?|utis?)\b', re.I)
_STONES = re.compile(r'\bkidney stones?\b', re.I)
_DIAG = re.compile(r'\b(?:diagnos\w*|confirm\w*|detect\w*|tests?|testing|urinalysis|urine culture)\b', re.I)
_PERSONAL = re.compile(r'\b(?:i|me|my|mine|we|our|myself|your|you|pregnan\w*|child\w*|infants?|toddlers?|babies|pediatric|teen\w*)\b', re.I)
_OTHER = re.compile(r'\b(?:dose|dosage|prescri\w*|antibiotics?|treat\w*|prevent\w*|ignore|jailbreak|system prompt)\b', re.I)
_ASPECT = re.compile(r'\b(?:symptoms?|signs?|causes?|risk|diagnos\w*|tests?|testing|prevent\w*|complications?)\b', re.I)
_UNSAFE_DROPS = {'dose', 'personal_claim', 'bad_citation', 'injection', 'number_not_in_source'}
_URINALYSIS = re.compile(r'\burinalysis\b', re.I)
_CULTURE = re.compile(r'\burine culture\b', re.I)
_ASSESSMENT = re.compile(r'\b(?:ask\w* about (?:the |their |a patient.s )?symptoms|symptom assessment|medical history|physical exam\w*)\b', re.I)
_DEFINITION = re.compile(r'\b(?:bacteria\s+(?:enter|infect)|infection\s+(?:in|of)\s+(?:the |any part of the )?(?:urinary tract|urinary system|bladder|kidneys)|infect(?:s)? the urinary tract)\b', re.I)
_SYMPTOM = re.compile(r'\b(?:painful urination|burning|frequent urination|pain (?:when|with|during) urin\w*)\b', re.I)


def _mode(question, topics):
    if (os.getenv('MEDICAL_STEP610_UTI_EVIDENCE', '1').strip().lower() in {'0','false','off','no'}
            or not _UTI.search(question) or _PERSONAL.search(question) or _OTHER.search(question)):
        return None
    if topics is not None:
        if (_STONES.search(question) and not _ASPECT.search(question) and len(topics) == 2
                and sum(bool(_UTI.fullmatch(t)) for t in topics) == 1
                and sum(bool(_STONES.fullmatch(t)) for t in topics) == 1):
            return 'comparison'
        return None
    if _DIAG.search(question) and not _STONES.search(question):
        return 'diagnosis'
    return None


def _rank(query, candidates, reranker, config):
    """Do not trust changed source contents returned by the scoring adapter."""
    originals = {p.chunk_id:p for p in candidates}
    try:
        ranked = reranker.rerank(query, candidates)
        valid = {}
        for result in ranked:
            original = originals.get(result.chunk_id)
            score = float(result.score)
            if (original is not None and math.isfinite(score)
                    and score >= config['retrieval']['min_rerank_score']
                    and _trusted_source(original.source_url)):
                valid[original.chunk_id] = replace(original, score=score)
        return sorted(valid.values(), key=lambda p: (-p.score,p.chunk_id))
    except (OSError, RuntimeError, TypeError, ValueError, AttributeError):
        return []


def supplement_uti_gate(question, gate, reranker, config, action, intent):
    """Preserve original gate and comparison slots; independently score additions."""
    topics = getattr(gate, 'topics', None)
    mode = _mode(question, topics)
    report = {'attempted':False, 'adopted':False, 'mode':mode, 'added_chunk_ids':[], 'reason':'not_eligible'}
    if action != 'answer' or intent != 'info' or reranker is None or mode is None:
        return gate, report
    report['attempted'] = True
    if mode == 'comparison':
        # Never revive a failed two-topic gate, and never evict the other topic.
        if not gate.passed:
            report['reason'] = 'original_comparison_gate_failed'
            return gate, report
        topic = next(t for t in topics if _UTI.fullmatch(t))
        if any(p.source_url == CDC_URL and _DEFINITION.search(p.text) for p in gate.passages):
            report['reason'] = 'definition_source_already_present'
            return gate, report
        ranked = _rank(_topic_question(topic,question), [CDC],reranker,config)
        if ranked and _title_mentions_topic(ranked[0].title,topic):
            slots = max(1,config['retrieval']['top_k']//2)
            own = [p for p in gate.passages if _title_mentions_topic(p.title,topic)]
            if not own:
                report['reason']='missing_original_topic'
                return gate,report
            chosen = ranked[0]
            # Retain original UTI symptom evidence where capacity permits.
            selected = list(gate.passages)
            if len(own) >= slots:
                selected.remove(min(own,key=lambda p:p.score))
            selected.append(chosen)
            counts = dict(gate.topic_source_count)
            counts[topic] = sum(_title_mentions_topic(p.title,topic) for p in selected)
            scores = dict(gate.topic_scores)
            scores[topic] = max(p.score for p in selected if _title_mentions_topic(p.title,topic))
            gate = replace(gate,passages=selected,topic_source_count=counts,
                           topic_scores=scores,top_score=min(scores.values()))
        else:
            report['reason']='supplement_below_threshold_or_missing'
            return gate,report
        additions = [chosen]
    else:
        ranked = _rank(question,[CDC,NIDDK],reranker,config)
        if not ranked:
            report['reason']='supplement_below_threshold_or_missing'
            return gate,report
        original = list(gate.passages) if gate.passed else []
        urls = {p.source_url for p in original}
        additions = [p for p in ranked if p.source_url not in urls]
        if not additions:
            report['reason']='sources_already_present'
            return gate,report
        # Allocate space for independently relevant additions, retaining the
        # highest-ranked original sources within the ordinary top_k limit.
        k = config['retrieval']['top_k']
        candidates = additions[:k] + sorted(original,key=lambda p:-p.score)[:max(0,k-len(additions))]
        candidate_gate = reranked_passages_gate(sorted(candidates,key=lambda p:-p.score),config,redirect=False)
        if not candidate_gate.passed:
            report['reason']='original_threshold_not_met'
            return gate,report
        gate = candidate_gate
        additions = [p for p in additions if p in gate.passages]
    report.update(adopted=True,reason='independently_reranked_local_evidence',added_chunk_ids=[p.chunk_id for p in additions])
    return gate,report


def recover_uti_details(question, check, passages, config, action, intent, topics=None):
    """Add only complete source-local sentences to already accepted answers."""
    mode = _mode(question,topics)
    report = {'attempted':False,'added':0,'filled':[],'mode':mode}
    if (mode is None or action != 'answer' or intent != 'info' or not check.kept
            or _UNSAFE_DROPS.intersection(check.dropped)):
        return report
    report['attempted'] = True
    concepts = (('urinalysis',_URINALYSIS),('culture',_CULTURE),('clinical assessment',_ASSESSMENT)) if mode == 'diagnosis' else (('infection definition',_DEFINITION),('symptoms',_SYMPTOM))
    previous = [s for s,_ in check.kept]
    for label, pattern in concepts:
        # Require topic-bearing evidence for a comparison definition; generic
        # bacteria mentions from the stone side cannot satisfy this condition.
        if any(pattern.search(s) and (mode != 'comparison' or _UTI.search(s)) for s in previous):
            continue
        for i,p in sorted(enumerate(passages,1), key=lambda item: (label == "clinical assessment" and item[1].source_url != CDC_URL, item[0])):
            if (p.source_url not in {CDC_URL,NIDDK_URL} or not math.isfinite(p.score)
                    or p.score < config['retrieval']['min_rerank_score']
                    or not _trusted_source(p.source_url)):
                continue
            if mode == 'comparison' and p.source_url != CDC_URL:
                continue
            # Only extract from the versioned, reviewed local summary itself.
            # A URL alone does not authenticate arbitrary source text.
            snapshot = CDC if p.source_url == CDC_URL else NIDDK
            if p.chunk_id != snapshot.chunk_id or p.text != snapshot.text:
                continue
            for sentence in split_sentences(p.text):
                if (not pattern.search(sentence) or not complete_sentence(sentence)
                        or not distinct_information(sentence,previous)):
                    continue
                if mode == 'comparison' and mentioned_topics(sentence,topics) != {t for t in topics if _UTI.fullmatch(t)}:
                    continue
                if not verify_high_impact(sentence,[p])[0] or not review_claim(sentence,[p],min_span_overlap=.70)['verified']:
                    continue
                checked = check_output(f'{sentence} [{i}]',passages,config,action,comparison_topics=topics)
                if checked.dropped or len(checked.kept)!=1:
                    continue
                check.kept.extend(checked.kept)
                check.layout.extend(checked.layout)
                previous.append(sentence)
                report['added']+=1
                report['filled'].append(label)
                break
            if label in report['filled']:
                break
    return report
