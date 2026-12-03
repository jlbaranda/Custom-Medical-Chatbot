"""Network-free provider controls, budgets and evaluator integration."""
from __future__ import annotations
import json
from pathlib import Path
from types import SimpleNamespace
import sqlite3
import sys
import pytest
from guardrails.groq_reliability import (RequestManager, DailyBudget, GroqProviderError,
    safe_headers, status_error, estimate_tokens, usage_values, seconds, SDKTransport)
from guardrails.cloud_generation import GroqGenerator
from guardrails.types import Passage
from scripts import evaluate_chatbot as ev
from scripts import ask

BODY={'model':'openai/gpt-oss-20b','messages':[{'role':'user','content':'fixture'}], 'max_completion_tokens':256}
RESULT={'usage':{'prompt_tokens':100,'completion_tokens':20,'total_tokens':120,
                 'prompt_tokens_details':{'cached_tokens':40}},
        'choices':[{'finish_reason':'stop','message':{'content':'{"claims": []}'}}]}

class FakeTransport:
    def __init__(self,*items): self.items=list(items);self.calls=[]
    def send(self,body):
        self.calls.append(body)
        item=self.items.pop(0)
        if isinstance(item,Exception): raise item
        return item

class Clock:
    def __init__(self): self.now=0.;self.sleeps=[]
    def __call__(self): return self.now
    def sleep(self,s): self.sleeps.append(s);self.now+=s

@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for key in ['MEDICAL_GROQ_MAX_RETRIES','MEDICAL_GROQ_MAX_WAIT_SECONDS','MEDICAL_GROQ_MIN_INTERVAL_SECONDS',
                'MEDICAL_GROQ_SHOW_USAGE','MEDICAL_GROQ_DAILY_BUDGET','MEDICAL_CLOUD_MAX_TOKENS']:
        monkeypatch.delenv(key,raising=False)


def make(*items,budget=None):
    t=FakeTransport(*items);c=Clock()
    return RequestManager(t,budget=budget,sleep=c.sleep,clock=c),t,c


def rate(kind='',retry=None,**headers):
    if retry is not None: headers['Retry-After']=str(retry)
    return status_error(429,headers,{'error':{'message':kind+' secret-key private patient'}})


def test_safe_header_parsing():
    assert safe_headers({'X-RateLimit-Limit-Requests':'1000','x-ratelimit-remaining-requests':'959',
        'X-RateLimit-Remaining-Tokens':'7798','x-ratelimit-reset-requests':'59m2.4s',
        'x-ratelimit-reset-tokens':'1.515s','Set-Cookie':'SECRET','Authorization':'SECRET'}) == {
        'rpd_limit':1000,'rpd_remaining':959,'tpm_remaining':7798,'rpd_reset_seconds':3542.4,'tpm_reset_seconds':1.515}
    for x in ['NaN','inf','-1','99secret','999999999d']: assert seconds(x) is None

@pytest.mark.parametrize('kind,expected',[('tokens per day (TPD)','tokens_per_day'),('RPD','requests_per_day'),
    ('tokens per minute (TPM)','tokens_per_minute'),('RPM','requests_per_minute'),('unspecified','unknown')])
def test_classification_is_allowlisted(kind,expected):
    e=rate(kind,12)
    assert e.details['quota']==expected and e.details['retry_after_seconds']==12
    assert 'secret' not in str(e) and 'patient' not in json.dumps(e.details)


def test_429_short_retry_preserves_identical_payload_and_counts():
    m,t,c=make(rate('TPM',2),(RESULT,{}))
    assert m.request(BODY)==RESULT
    assert t.calls==[BODY,BODY] and c.sleeps==[2.25]
    assert m.snapshot()['attempts']==2 and m.snapshot()['retries']==1
    assert m.snapshot()['total_tokens']==120 and m.snapshot()['cached_input_tokens']==40
    assert m.snapshot()['uncached_plus_output_tokens']==80
    assert m.snapshot()['unknown_usage_requests']==1

@pytest.mark.parametrize('error',[rate('TPD',1),rate('RPD',1),rate('',None),rate('',1),rate('TPM',400),rate('TPM Limit 8000 Requested 9000',1),
    status_error(403,{'Set-Cookie':'secret'},'error code: 1010'),status_error(401,{},'secret'),
    GroqProviderError('timeout','Groq API request timed out.')])
def test_long_daily_unknown_and_permanent_errors_stop(error):
    m,t,c=make(error)
    with pytest.raises(GroqProviderError) as caught: m.request(BODY)
    assert caught.value is error and len(t.calls)==1 and not c.sleeps


def test_retry_is_bounded():
    m,t,c=make(rate('TPM',1),rate('TPM',1),rate('TPM',1))
    with pytest.raises(GroqProviderError): m.request(BODY)
    assert len(t.calls)==3 and len(c.sleeps)==2


def test_cumulative_wait_is_bounded(monkeypatch):
    monkeypatch.setenv('MEDICAL_GROQ_MAX_WAIT_SECONDS','3')
    m,t,c=make(rate('TPM',2),rate('TPM',2))
    with pytest.raises(GroqProviderError): m.request(BODY)
    assert len(t.calls)==2 and c.sleeps==[2.25]


def test_server_retry_and_network_no_retry():
    m,t,c=make(status_error(503,{},''),(RESULT,{}))
    m.request(BODY)
    assert c.sleeps==[1.25]
    m,t,c=make(GroqProviderError('groq_network','Cannot reach Groq API.'))
    with pytest.raises(GroqProviderError): m.request(BODY)
    assert len(t.calls)==1


def test_pace_against_last_response_and_expiry():
    m,t,c=make((RESULT,{'tpm_remaining':10,'tpm_limit':8000,'tpm_reset_seconds':4}), (RESULT,{}))
    m.request(BODY);c.now=1.;m.request(BODY)
    assert c.sleeps==[3.25]


def test_pacing_applies_to_multiple_calls_per_question(monkeypatch):
    monkeypatch.setenv('MEDICAL_GROQ_MIN_INTERVAL_SECONDS','2')
    m,t,c=make((RESULT,{}),(RESULT,{}))
    m.request(BODY);m.request(BODY)
    assert c.sleeps==[2.]


def test_missing_usage_and_cache_not_fabricated():
    assert usage_values({}) is None
    assert 'cached_input_tokens' not in usage_values({'usage':{'prompt_tokens':9,'completion_tokens':1}})
    m,t,c=make(({},{}),({'usage':{'prompt_tokens':9,'completion_tokens':1}},{}))
    m.request(BODY);m.request(BODY)
    assert m.snapshot()['unknown_usage_requests']==1 and m.snapshot()['unknown_cache_requests']==1
    assert m.snapshot()['total_tokens']==10


def test_budget_persists_across_instances_and_reconciles(tmp_path):
    estimate=estimate_tokens(BODY);path=tmp_path/'budget.sqlite3'
    b=DailyBudget(estimate+100,path)
    m,t,c=make((RESULT,{}),budget=b);m.request(BODY)
    m,t,c=make((RESULT,{}),budget=DailyBudget(estimate+100,path))
    with pytest.raises(GroqProviderError) as e: m.request(BODY)
    assert e.value.category=='groq_local_budget' and not t.calls
    with sqlite3.connect(path) as con: assert con.execute('select tokens from daily').fetchone()[0]==120


def test_budget_unknown_outcome_reserves_estimate(tmp_path):
    estimate=estimate_tokens(BODY);b=DailyBudget(estimate,tmp_path/'budget.sqlite3')
    m,t,c=make(rate('TPD',1),budget=b)
    with pytest.raises(GroqProviderError):m.request(BODY)
    with pytest.raises(GroqProviderError) as e: b.reserve(1)
    assert e.value.category=='groq_local_budget'


def test_monitor_console_does_not_log_prompts_or_answers(monkeypatch,capsys):
    monkeypatch.setenv('MEDICAL_GROQ_SHOW_USAGE','1')
    m,t,c=make((RESULT,{}));m.request(BODY)
    output=capsys.readouterr().err
    assert 'total_tokens' in output and 'fixture' not in output and 'claims' not in output


def test_generator_preserves_schema_and_fails_closed():
    transport=FakeTransport((RESULT,{}),({'choices':[{'finish_reason':'length','message':{'content':'truncated'}}]},{}))
    g=GroqGenerator(model='openai/gpt-oss-20b',api_key='fixture-key',transport=transport)
    p=Passage('p','A medical evidence fixture.','Fixture','CDC','https://www.cdc.gov/',15.)
    assert g.generate('fixture question',[p])=='NO_SUPPORT'
    assert transport.calls[0]['response_format']['json_schema']['strict'] is True
    with pytest.raises(RuntimeError,match='token limit'): g.generate('fixture question',[p])
    assert g.usage_snapshot()['attempts']==2


def test_evaluator_saves_safe_details_stops_and_resumes(tmp_path,monkeypatch):
    class Bot:
        generator=SimpleNamespace(usage_snapshot=lambda:{'attempts':0})
        def ask(self,*args,**kwargs): raise rate('TPD',3600)
    monkeypatch.setattr(ev,'make_live_bot',lambda *args:Bot())
    directory=tmp_path/'run';args=['--mode','live','--limit','2','--output-dir',str(directory)]
    assert ev.main(args)==1
    row=json.loads((directory/'results.jsonl').read_text())
    assert row['provider_details']['quota']=='tokens_per_day'
    assert row['error_category']=='groq_rate_limit' and 'secret-key' not in json.dumps(row)
    assert 'tokens_per_day' in (directory/'report.md').read_text()
    assert json.loads((directory/'summary.json').read_text())['groq_usage_cases']==1
    class GoodBot:
        def ask(self,*args,**kwargs):
            return SimpleNamespace(action=SimpleNamespace(value='answer'),text='Shingles can cause burning pain and a rash on one side. Influenza can cause fever, cough, and body aches. [1]\nSources:\n[1] Fixture',
                citations=[SimpleNamespace(title='Fixture',source_url='https://www.cdc.gov',chunk_id='x',score=15)],
                trace=SimpleNamespace(to_dict=lambda:{'output_check':{'kept':1,'dropped':{}}}))
    monkeypatch.setattr(ev,'make_live_bot',lambda *args:GoodBot())
    assert ev.main(args+['--resume'])==0
    assert len((directory/'results.jsonl').read_text().splitlines())==2


def test_chat_stays_open_and_does_not_store_failed_turn(monkeypatch,capsys):
    histories=[]
    class Bot:
        def ask(self,q,history):
            histories.append(history)
            if len(histories)==1: raise rate('TPD',3600)
            return SimpleNamespace(action=SimpleNamespace(value='answer'),text='fixture answer')
    monkeypatch.setattr(ask,'build_chatbot',lambda **kwargs:Bot())
    monkeypatch.setattr(sys,'argv',['ask.py','--provider','groq','--chat','first'])
    inputs=iter(['second','']);monkeypatch.setattr('builtins.input',lambda *_:next(inputs))
    ask.main();out=capsys.readouterr()
    assert histories==[[],[]] and 'fixture answer' in out.out and 'tokens_per_day' in out.err


def test_actual_sdk_with_mock_http_no_network():
    pytest.importorskip('groq')
    import httpx
    seen=[]
    def handler(request):
        seen.append(request)
        return httpx.Response(200,json=RESULT,headers={'x-ratelimit-limit-tokens':'8000'})
    with httpx.Client(transport=httpx.MockTransport(handler),follow_redirects=False) as client:
        transport=SDKTransport('fixture-key',10,http_client=client)
        result,headers=transport.send(BODY)
        assert result==RESULT and headers['tpm_limit']==8000
        assert json.loads(seen[0].content)==BODY
        assert str(seen[0].url)=='https://api.groq.com/openai/v1/chat/completions'
        assert transport.client.max_retries==0
        assert seen[0].headers['authorization']=='Bearer fixture-key'


def test_actual_sdk_429_mock_http_no_network():
    pytest.importorskip('groq')
    import httpx
    seen=[]
    def handler(request):
        seen.append(request)
        return httpx.Response(429,json={'error':{'message':'tokens per day (TPD): secret'}},headers={'Retry-After':'3600'})
    with httpx.Client(transport=httpx.MockTransport(handler),follow_redirects=False) as client:
        transport=SDKTransport('fixture-key',10,http_client=client)
        with pytest.raises(GroqProviderError) as e: transport.send(BODY)
        assert e.value.details['quota']=='tokens_per_day' and len(seen)==1 and 'secret' not in str(e.value)


def test_long_cooldown_does_not_spend_more_requests():
    m,t,c=make(rate('TPD',3600),(RESULT,{}))
    with pytest.raises(GroqProviderError): m.request(BODY)
    c.now=60
    with pytest.raises(GroqProviderError) as caught: m.request(BODY)
    assert caught.value.details['quota']=='tokens_per_day'
    assert caught.value.details['retry_after_seconds']>3500
    assert len(t.calls)==1
    c.now=3601
    assert m.request(BODY)==RESULT and len(t.calls)==2
