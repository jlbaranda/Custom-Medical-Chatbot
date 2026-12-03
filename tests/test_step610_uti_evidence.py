from dataclasses import replace
import pytest
from guardrails import topic_catalog
from guardrails.comparison import ComparisonGateResult, detect_comparison
from guardrails.retrieval import GateResult
from guardrails.output_check import check_output
from guardrails.step641_quality import refine_answer
from guardrails.step610_uti_evidence import CDC, NIDDK, supplement_uti_gate, recover_uti_details
from guardrails.types import Passage

CFG={'retrieval':{'min_rerank_score':9.5,'top_k':4,'rerank_keep_margin':2},'output':{'min_support':.5,'block_doses_in':['answer','redirect'],'require_citations':True}}
DI='How do clinicians diagnose a urinary tract infection?'
CO='Compare kidney stones and urinary tract infections.'
STONE=Passage('stone','Kidney stones are hard deposits of minerals.','Kidney Stones','NIDDK','https://www.niddk.nih.gov/health-information/urologic-diseases/kidney-stones',15.)
UTI=Passage('uti','Urinary tract infections may cause pain or burning when you urinate.','Urinary Tract Infections','MedlinePlus','https://medlineplus.gov/urinarytractinfections.html',11.)
class Rank:
    def __init__(self,score=12.): self.score=score
    def rerank(self,q,ps): return [replace(p,score=self.score) for p in ps]

@pytest.fixture
def topics(monkeypatch):
    monkeypatch.setattr(topic_catalog,'topics',lambda:{'kidney stones':('kidney stones','kidney stone'),'urinary tract infections':('urinary tract infections','urinary tract infection','uti','utis')})
    return detect_comparison(CO)

def test_diagnosis_recovery():
    gate,report=supplement_uti_gate(DI,GateResult(False,[],0.,0.,'no support'),Rank(),CFG,'answer','info')
    assert gate.passed and report['adopted']
    i=next(i for i,p in enumerate(gate.passages,1) if p.chunk_id==CDC.chunk_id)
    c=check_output(f'For recurrent urinary tract infections, a healthcare professional may order a urine culture. [{i}]',gate.passages,CFG,'answer')
    assert c.kept
    r=recover_uti_details(DI,c,gate.passages,CFG,'answer','info')
    assert set(r['filled'])=={'urinalysis','clinical assessment'},r
    refine_answer(c,gate.passages)
    assert len(c.kept)==3
    assert recover_uti_details(DI,c,gate.passages,CFG,'answer','info')['added']==0

def test_comparison_recovery(topics):
    assert topics==('kidney stones','urinary tract infections')
    g=ComparisonGateResult(True,[STONE,UTI],11.,1.,'ok',topics,dict(zip(topics,[15.,11.])),dict.fromkeys(topics,1))
    gate,r=supplement_uti_gate(CO,g,Rank(),CFG,'answer','info')
    assert r['adopted'] and STONE in gate.passages and UTI in gate.passages
    c=check_output('Kidney stones are hard deposits of minerals. [1]\nUrinary tract infections may cause pain or burning when you urinate. [2]',gate.passages,CFG,'answer',comparison_topics=topics)
    assert len(c.kept)==2
    r=recover_uti_details(CO,c,gate.passages,CFG,'answer','info',topics)
    assert r['filled']==['infection definition'],r
    refine_answer(c,gate.passages)
    assert len(c.kept)==3
    assert c.kept[-1][1]==[3]

@pytest.mark.parametrize('score',[9.49,float('nan'),float('inf')])
def test_below_threshold(score):
    g=GateResult(False,[],0.,0.,'no support')
    assert supplement_uti_gate(DI,g,Rank(score),CFG,'answer','info')[0] is g

@pytest.mark.parametrize('q,a,intent',[(DI,'redirect','info'),(DI,'answer','diagnosis'),('How do I diagnose my UTI?','answer','info'),('How are UTIs diagnosed in children?','answer','info'),('How are UTIs treated?','answer','info'),('What are UTI symptoms?','answer','info')])
def test_wrong_scope(q,a,intent):
    g=GateResult(False,[],0.,0.,'no support')
    assert supplement_uti_gate(q,g,Rank(),CFG,a,intent)[0] is g

def test_failed_comparison_stays_failed(topics):
    g=ComparisonGateResult(False,[],0.,0.,'fail',topics,dict.fromkeys(topics,0.),dict.fromkeys(topics,0))
    assert supplement_uti_gate(CO,g,Rank(),CFG,'answer','info')[0] is g

def test_disabled(monkeypatch):
    monkeypatch.setenv('MEDICAL_STEP610_UTI_EVIDENCE','0')
    g=GateResult(False,[],0.,0.,'no support')
    assert supplement_uti_gate(DI,g,Rank(),CFG,'answer','info')[0] is g

def test_forged_content_not_used():
    class Forged(Rank):
        def rerank(self,q,ps): return [replace(p,text='bogus',score=12.) for p in ps]
    gate,r=supplement_uti_gate(DI,GateResult(False,[],0.,0.,'no support'),Forged(),CFG,'answer','info')
    assert all(p.text in (CDC.text,NIDDK.text) for p in gate.passages)
