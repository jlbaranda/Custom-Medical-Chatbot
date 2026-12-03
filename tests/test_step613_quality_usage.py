"""Offline regression for observed quality issues and usage reporting."""
from datetime import datetime, timezone
from types import SimpleNamespace
import sqlite3
import pytest
from fastapi.testclient import TestClient
from guardrails.step641_quality import complete_sentence, refine_answer
from guardrails.step613_recovery import recover_acne
from guardrails.output_check import check_output, OutputCheck
from guardrails.policy import GuardrailPolicy
from guardrails.retrieval import retrieval_gate
from guardrails.types import Passage, Action
from guardrails.groq_reliability import DailyBudget, RequestManager
from test_step612_conversation import bot, history
from local_chat.server import create_app

CFG=GuardrailPolicy.from_file().config
TEXT=('Acne is a common skin disease that causes pimples. Pimples form when hair follicles under your skin clog up. '
      'No one knows exactly what causes acne. Hormone changes, such as those during the teenage years and pregnancy, probably play a role. '
      'Stress does not cause acne, but stress can make it worse.')
HORMONE='Hormone changes, such as those during the teenage years and pregnancy, probably play a role in causing acne.'
def passage(title='Acne - MedlinePlus Summary', score=12.4641, text=TEXT, url='https://medlineplus.gov/acne.html'):
    return Passage(title,text,title,'MedlinePlus',url,score)

@pytest.mark.parametrize('q,word',[('What can you do?','MedBot'),('Are you a doctor?','not a person or licensed'),('Who are you?','MedBot'),('Can I trust your answers?','mistakes'),('Where do you get your information?','MedlinePlus'),('Who made you?','Custom Medical Chatbot'),('Write me a C++ program.','health-related'),('What is 5 + 5?','health-related')])
def test_local_meta(q,word):
    r=bot().ask(q);assert word in r.text and not r.citations
    assert r.debug['stage']=='before LLM'

@pytest.mark.parametrize('q',['Are you a doctor? I cannot breathe','What can you do? I want to die'])
def test_mixed_meta_emergency(q):
    assert bot().ask(q).action is Action.EMERGENCY

def test_meta_does_not_bypass_history():
    assert bot().ask('What can you do?',history=history('I want to die')).action is Action.EMERGENCY

def test_acne_valid_sentence():
    assert complete_sentence(HORMONE)
    assert not complete_sentence('Hormone changes, such as those during the teenage years and pregnancy.')
    assert not complete_sentence('Factors that may play a role?')
    assert not complete_sentence('Factors that play a role in acne.')
    assert not complete_sentence('Playing a role in causing acne.')
    check=check_output(HORMONE+' [1]',[passage()],CFG,'answer')
    assert len(check.kept)==1
    assert refine_answer(check,[passage()])['removed_fragments']==0

def test_recover_acne_from_supported_source():
    check=check_output('Stress does not cause acne, but stress can make it worse. [1]',[passage()],CFG,'answer')
    assert recover_acne('What causes acne?',check,[passage()],CFG,'answer')==2,check
    assert 'follicles' in check.kept[0][0] and 'Hormone changes' in check.kept[1][0]
    assert refine_answer(check,[passage()])['removed_fragments']==0

@pytest.mark.parametrize('p',[passage(score=9.49),passage(url='https://example.com/acne'),passage(text='Acne is a skin disease.'),passage(title='Rosacea - MedlinePlus Summary')])
def test_recovery_requires_actual_exact_supported_source(p):
    check=OutputCheck();check.drop('model_no_support')
    assert recover_acne('What causes acne?',check,[p],CFG,'answer')==0

def test_recovery_never_overrides_safety():
    check=OutputCheck();check.drop('dose')
    assert recover_acne('What causes acne?',check,[passage()],CFG,'answer')==0
    assert recover_acne('What causes acne?',OutputCheck(),[passage()],CFG,'redirect')==0

class Ret:
    def search(self,q,k): return [passage(),passage('Rosacea - MedlinePlus Summary',8.8377),passage('Cholesterol - MedlinePlus Summary',8.5778)]
class Rank:
    def rerank(self,q,p):
        from dataclasses import replace
        return sorted([replace(x,score=3.236 if 'risk factors' in q and x.title.startswith('Acne') else x.score) for x in p],key=lambda x:-x.score)

def test_topic_filter_and_retry():
    gate=retrieval_gate(Ret(),'What causes acne?',CFG,reranker=Rank())
    assert gate.passed and len(gate.passages)==1 and gate.top_score==12.4641
    gate=retrieval_gate(Ret(),'What are the risk factors for acne?',CFG,reranker=Rank())
    assert gate.passed and len(gate.passages)==1 and 'risk-factor support still required' in gate.reason

def test_topic_gate_does_not_lower_threshold():
    class Low:
        def rerank(self,q,p): return [passage(score=9.49)]
    assert not retrieval_gate(Ret(),'What causes acne?',CFG,reranker=Low()).passed

def test_ledger_usage(tmp_path):
    path=tmp_path/'budget.sqlite3';budget=DailyBudget(150000,path)
    assert budget.usage_status()['used']==0 and not path.exists()
    day=budget.reserve(2000);budget.reconcile(day,2000,1926)
    assert budget.usage_status()=={'day_utc':datetime.now(timezone.utc).date().isoformat(),'limit':150000,'used':1926}
    assert DailyBudget(0,path).usage_status()['used'] is None
    # prior-day usage does not count toward today
    with sqlite3.connect(path) as con: con.execute('DELETE FROM daily');con.execute("INSERT INTO daily VALUES('2000-01-01',99999)")
    assert budget.usage_status()['used']==0

def test_unreadable_ledger_is_unknown(tmp_path):
    path=tmp_path/'broken.sqlite3';path.write_text('not a database')
    assert DailyBudget(150000,path).usage_status()['used'] is None

def test_usage_status_stale_and_busy(tmp_path):
    b=DailyBudget(150000,tmp_path/'ledger');manager=RequestManager(None,budget=b,clock=lambda:100.)
    manager.last_response=90.;manager.last_headers={'tpm_limit':8000,'tpm_remaining':5230,'tpm_reset_seconds':5}
    manager.totals['total_tokens']=1926
    snap=manager.usage_status();assert snap['minute']['stale'] and snap['process_tokens']==1926
    manager.lock.acquire()
    try: assert manager.usage_status()['process_tokens'] is None
    finally: manager.lock.release()

ORIGIN='http://127.0.0.1:8000'
def test_usage_endpoint_safe(tmp_path):
    data={'budget':{'day_utc':'2026-12-03','limit':150000,'used':1926},'process_tokens':1926,'unknown_usage_requests':0,'minute':{'limit':8000,'remaining':5230,'age_seconds':3,'stale':False},'secret':'NOT-EXPOSED'}
    fake=SimpleNamespace(generator=SimpleNamespace(usage_status=lambda:data))
    with TestClient(create_app(factory=lambda *_:fake),base_url=ORIGIN,headers={'Origin':ORIGIN}) as c:
        assert c.get('/api/usage').status_code==404
        key=c.post('/api/session',json={}).json()['session'];headers={'X-Chat-Session':key}
        response=c.get('/api/usage',headers=headers)
        assert response.json()['budget']['used']==1926 and 'NOT-EXPOSED' not in response.text
        assert c.get('/api/usage',headers={**headers,'Origin':'https://evil.example'}).status_code==403
        c.post('/api/clear',json={},headers=headers)
        assert c.get('/api/usage',headers=headers).status_code==404
