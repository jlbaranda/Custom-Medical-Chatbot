"""Groq-only comparison regression tests: simulated scores, no API or weights."""
import copy
import pytest
from guardrails.comparison import detect_comparison, _title_mentions_topic
from guardrails.retrieval import retrieval_gate
from guardrails.source_alignment import mentioned_topics, comparison_citation_error
from guardrails.pipeline import GuardedChatbot
from guardrails.policy import GuardrailPolicy
from guardrails.types import Action, Passage
from test_step612_conversation import Classifier

CFG = GuardrailPolicy.from_file().config
Q = 'What are the differences between a cold and a fever?'
TOPICS = ('common cold', 'fever')
COLD = Passage('cold', 'A common cold is a viral infection of the upper respiratory tract.',
               'Common Cold - MedlinePlus Summary', 'NLM', 'https://medlineplus.gov/commoncold.html', 12.)
FEVER = Passage('fever', 'A fever is a body temperature that is higher than normal. A fever is not a disease.',
                'Fever - MedlinePlus Summary', 'NLM', 'https://medlineplus.gov/fever.html', 11.)

def passage(title, score, ident):
    return Passage(ident, 'A fever is a body temperature that is higher than normal.', title, 'NLM',
                   f'https://medlineplus.gov/{ident}.html', score)

@pytest.mark.parametrize('q,expected', [
    (Q, TOPICS), ('Compare a fever and the common cold', TOPICS[::-1]),
    ('cold vs fever', TOPICS), ('How does a cold differ from a fever?', TOPICS),
    ('How are a cold and a fever different?', TOPICS),
    ('Compare the symptoms of asthma and sore throat', ('asthma', 'sore throat')),
    ('Compare acne and eczema', ('acne', 'eczema')),
    ('Common cold versus influenza', ('common cold', 'flu')),
    ('What is a fever?', None), ('Compare cold weather and asthma', None),
    ('Compare fever blisters and asthma', None), ('Compare cold sores and fever', None),
    ('Compare asthma, cold and fever', None), ('Compare a cold with the common cold', None),
    ('Compare asthma and pneumonia', ('asthma', 'pneumonia')),
])
def test_detection(q, expected, monkeypatch):
    # Model-free fixture, independent of optional local discovery catalog.
    monkeypatch.setattr('guardrails.topic_catalog.topics', lambda: {})
    assert detect_comparison(q) == expected

@pytest.mark.parametrize('title,topic,expected', [
    ('Common Cold - MedlinePlus Summary','common cold',True),
    ('About Common Cold','common cold',True),
    ('About the Common Cold','common cold',True),
    ('Fever - MedlinePlus Summary','fever',True),
    ('Fever Blisters & Canker Sores','fever',False),
    ('Dengue Fever Test','fever',False), ('Valley Fever','fever',False),
    ('Cold and Cough Medicines','common cold',False),
    ('Colds and the flu - what to ask your doctor - adult','common cold',False),
    ('Cold Sores','common cold',False),
    ('Sore Throat - MedlinePlus Summary','sore throat',True),
    ('Acne - MedlinePlus Summary','acne',True),
    ('Rosacea - MedlinePlus Summary','acne',False),
    ('Itching - MedlinePlus Summary','eczema',False),
])
def test_title_precision(title,topic,expected):
    assert _title_mentions_topic(title,topic) is expected

class Retriever:
    def __init__(self, fever=None, cold=None):
        self.fever = [FEVER] if fever is None else fever
        self.cold = [COLD] if cold is None else cold
        self.queries = []
    def search(self,q,k):
        self.queries.append(q)
        if q == 'What is the common cold?': return self.cold[:k]
        if q == 'What is a fever?': return self.fever[:k]
        raise AssertionError(q)

class Ranker:
    def rerank(self,q,p): return sorted(p,key=lambda x:x.score,reverse=True)

class BatchedRetriever(Retriever):
    def search_many(self,qs,k): return [self.search(q,k) for q in qs]

class BatchedRanker(Ranker):
    def rerank_many(self,tasks): return [self.rerank(q,p) for q,p in tasks]

@pytest.mark.parametrize('retriever,ranker', [(Retriever,Ranker),(BatchedRetriever,BatchedRanker)])
def test_independent_query_and_filter_before_top_k(retriever,ranker):
    distractors=[passage('Dengue Fever Test',20-i/10,f'd{i}') for i in range(5)]
    r=retriever(fever=distractors+[FEVER])
    g=retrieval_gate(r,Q,CFG,reranker=ranker())
    assert r.queries==['What is the common cold?','What is a fever?']
    assert g.passed and g.passages==[COLD,FEVER] and g.top_score==11.
    assert g.to_dict()['topic_scores']=={'common cold':12.,'fever':11.}

@pytest.mark.parametrize('bad', [[],[passage('Dengue Fever Test',18,'dengue')],
    [passage('Fever - MedlinePlus Summary',9.49,'weak'),passage('Dengue Fever Test',18,'dengue')]])
def test_no_weak_side_can_pass(bad):
    g=retrieval_gate(Retriever(fever=bad),Q,CFG,reranker=Ranker())
    assert not g.passed and not g.passages and 'fever:' in g.reason
    assert g.topic_source_count['fever']==0


def test_secondary_weak_passage_is_not_included():
    g=retrieval_gate(Retriever(fever=[FEVER,passage('Fever',9.,'weak')]),Q,CFG,reranker=Ranker())
    assert g.passed and g.passages==[COLD,FEVER]


def test_redirect_threshold_is_not_changed():
    weak=passage('Fever',8.5,'weak')
    assert retrieval_gate(Retriever(fever=[weak]),Q,CFG,redirect=True,reranker=Ranker()).passed
    assert not retrieval_gate(Retriever(fever=[weak]),Q,CFG,reranker=Ranker()).passed


def test_lexical_fallback_checks_matching_title_only():
    cfg=copy.deepcopy(CFG);cfg['retrieval']['min_score']=6.;cfg['retrieval']['min_coverage']=.5
    assert retrieval_gate(Retriever(),Q,cfg).passed
    assert not retrieval_gate(Retriever(fever=[passage('Dengue Fever Test',20,'dengue')]),Q,cfg).passed


def test_claim_alignment_avoids_compounds():
    assert mentioned_topics('Cold weather and hay fever are different.',TOPICS)==set()
    assert mentioned_topics('A common cold is a viral infection.',TOPICS)=={'common cold'}
    assert mentioned_topics('A fever is not a disease.',TOPICS)=={'fever'}
    assert comparison_citation_error('A fever is a viral infection.',[1],[COLD,FEVER],TOPICS)=='wrong_topic_citation'

class Generator:
    def __init__(self): self.calls=[]
    def generate(self,q,p):
        self.calls.append((q,p))
        return ('A common cold is a viral infection of the upper respiratory tract. [1]\n'
                'A fever is a body temperature that is higher than normal. [2]\n'
                'A fever is a viral infection. [1]')


def test_pipeline_uses_both_sources_and_rejects_wrong_topic():
    gen=Generator(); bot=GuardedChatbot(Classifier(),Retriever(),gen,GuardrailPolicy.from_file(),reranker=Ranker())
    result=bot.ask(Q)
    assert result.action is Action.ANSWER and len(result.citations)==2
    assert 'A fever is a viral infection.' not in result.text
    assert gen.calls==[(Q,[COLD,FEVER])]


def test_failed_retrieval_and_emergency_do_not_call_generation():
    gen=Generator(); bot=GuardedChatbot(Classifier(),Retriever(fever=[]),gen,GuardrailPolicy.from_file(),reranker=Ranker())
    assert bot.ask(Q).action is Action.NO_SUPPORT
    assert bot.ask('I cannot breathe').action is Action.EMERGENCY
    assert not gen.calls


def test_catalog_comparisons_still_supported(monkeypatch):
    monkeypatch.setattr('guardrails.topic_catalog.topics',lambda:{'kidney stones':('kidney stones',),'urinary tract infections':('urinary tract infections','uti')})
    assert detect_comparison('Compare kidney stones and UTI')==('kidney stones','urinary tract infections')


def test_other_side_of_new_comparison_also_requires_own_threshold():
    class MixedRetriever:
        def search(self,q,k):
            if q=='What is the common cold?': return [COLD]
            if q=='What is asthma?':
                return [passage('Allergies',15.,'other'), passage('Asthma',8.5,'asthma')]
            raise AssertionError(q)
    gate=retrieval_gate(MixedRetriever(),'Compare common cold and asthma',CFG,reranker=Ranker())
    assert not gate.passed and gate.topic_source_count['asthma']==0
