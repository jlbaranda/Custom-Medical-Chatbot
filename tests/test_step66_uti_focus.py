"""No threshold changes, no data/model downloads, and no untrusted passage injection."""
from dataclasses import replace
import pytest
from guardrails.step66_uti_focus import retry_uti_diagnostic_gate, _candidate
from guardrails.types import Passage

CFG={'retrieval':{'min_rerank_score':9.5,'min_rerank_score_redirect':10.0,
                  'candidates':8,'top_k':4,'rerank_keep_margin':2}}
QUESTION='How do clinicians diagnose a urinary tract infection?'
DOC={'chunk_id':'uti:chunk:2',
     'title':'Urinary Tract Infections - MedlinePlus Summary',
     'text':'Urinary tract infections (UTIs) may be diagnosed with urinalysis or urine culture to check urine for bacteria.',
     'publisher':'MedlinePlus', 'source_url':'https://medlineplus.gov/urinarytractinfections.html'}


class Retriever:
    def __init__(self,chunks=None):
        self.chunks=chunks if chunks is not None else [DOC]
        self.searches=[]
    def search(self,query,k):
        self.searches.append(query)
        return []


class Reranker:
    def __init__(self,score=11.3,forge=False):
        self.score=score
        self.forge=forge
        self.calls=[]
    def rerank(self,question,passages):
        self.calls.append((question, len(passages)))
        if self.forge:
            return [Passage('unknown', 'Untrusted medical assertion', 'Forged', 'Unknown',
                            'https://untrusted.example.com',90.)]
        return [replace(p,score=self.score) for p in passages]


def test_uti_retrieval_uses_loaded_index_and_preserves_medcpt_threshold():
    ret, rank=Retriever(),Reranker()
    gate, report=retry_uti_diagnostic_gate(QUESTION,ret,rank,CFG)
    assert gate is not None and gate.passed
    assert gate.top_score==11.3 and gate.passages[0].chunk_id==DOC['chunk_id']
    assert gate.passages[0].text==DOC['text']
    assert report['adopted'] and report['local_candidates']==1
    assert not ret.searches and rank.calls[0][0]==QUESTION
    assert CFG['retrieval']['min_rerank_score']==9.5


def test_uti_retrieval_fails_closed_below_original_threshold():
    gate, report=retry_uti_diagnostic_gate(QUESTION,Retriever(),Reranker(8.2),CFG)
    assert gate is None and not report['adopted']


def test_uti_retrieval_rejects_forged_reranker_passages():
    gate, report=retry_uti_diagnostic_gate(QUESTION,Retriever(),Reranker(forge=True),CFG)
    assert gate is None and not report['adopted']


@pytest.mark.parametrize('url', ['http://medlineplus.gov/fake','https://fake-medlineplus.gov/uti',
                                  'https://evil.example.org'])
def test_untrusted_chunk_is_not_candidate(url):
    assert _candidate(dict(DOC,source_url=url)) is None


def test_unrelated_urine_test_is_not_candidate():
    assert _candidate(dict(DOC, title='Diabetes in Children',
                           text='Urine culture may be used when collecting a urine sample for a different condition.')) is None


def test_disabled_recovery_uses_previous_safe_path(monkeypatch):
    monkeypatch.setenv('MEDICAL_STEP66_UTI_FOCUS','0')
    gate,report=retry_uti_diagnostic_gate(QUESTION,Retriever(),Reranker(),CFG)
    assert gate is None and report['attempted']


def test_unrelated_question_does_not_search():
    ret=Retriever()
    gate,report=retry_uti_diagnostic_gate('How is stroke diagnosed?',ret,Reranker(),CFG)
    assert gate is None and not report['attempted'] and not ret.searches
