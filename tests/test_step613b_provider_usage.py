"""Offline tests for provider observations, restart cooldown and safe UI API."""
from types import SimpleNamespace
import pytest
from fastapi.testclient import TestClient
from guardrails.groq_daily_usage import ProviderDailyUsage
from guardrails.groq_reliability import DailyBudget, RequestManager, GroqProviderError, status_error
from local_chat.server import create_app

class Wall:
    now=1760000000.
    def __call__(self): return self.now

class Transport:
    def __init__(self,*results): self.results=list(results);self.calls=0
    def send(self,body):
        self.calls+=1
        x=self.results.pop(0)
        if isinstance(x,Exception): raise x
        return x

BODY={'model':'openai/gpt-oss-20b','messages':[],'max_completion_tokens':256}
RESULT={'usage':{'prompt_tokens':100,'completion_tokens':20,'total_tokens':120}}

def error():
    return status_error(429,{'Retry-After':'226','x-ratelimit-limit-tokens':'8000','x-ratelimit-remaining-tokens':'8000'},
        {'error':{'message':'Rate limit reached (TPD): Limit 200000, Used 197687, Requested 2835. SECRET patient'}})

@pytest.fixture
def tracker(tmp_path):
    return ProviderDailyUsage(tmp_path/'provider.sqlite3','scope-a',clock=Wall())

def test_exact_report_and_restart(tracker):
    assert tracker.status() is None and not tracker.path.exists()
    tracker.record(error().details)
    assert tracker.status()=={'limit':200000,'used':197687,'requested':2835,'observed_at':1760000000,'retry_after_seconds':226,'stale':False}
    restored=ProviderDailyUsage(tracker.path,'scope-a',clock=tracker.clock)
    assert restored.status()==tracker.status()
    tracker.clock.now+=227
    assert restored.status()['stale'] and restored.status()['retry_after_seconds']==0
    assert restored.status()['used']==197687
    assert b'SECRET' not in tracker.path.read_bytes()

def test_scope_separation(tracker):
    tracker.record(error().details)
    assert ProviderDailyUsage(tracker.path,'scope-b',clock=tracker.clock).status() is None
    a=ProviderDailyUsage.for_key(tracker.path,'secret-a','model-a')
    b=ProviderDailyUsage.for_key(tracker.path,'secret-a','model-b')
    c=ProviderDailyUsage.for_key(tracker.path,'secret-b','model-a')
    assert len({a.scope,b.scope,c.scope})==3 and 'secret-a' not in a.scope

@pytest.mark.parametrize('changes',[{'quota':'tokens_per_minute'},{'http_status':200},{'provider_limit':0},{'provider_used':-1},{'provider_used':'197687'}])
def test_invalid_or_other_quota_ignored(tracker,changes):
    tracker.record({**error().details,**changes})
    assert tracker.status() is None

def test_missing_retry_is_historical(tracker):
    details=error().details.copy();details.pop('retry_after_seconds');tracker.record(details)
    assert tracker.status()['stale'] and tracker.status()['retry_after_seconds'] is None

def test_corrupt_storage_is_best_effort(tracker):
    tracker.path.write_text('broken')
    assert tracker.status() is None
    tracker.record(error().details)
    assert tracker.status()['used']==197687

def test_cooldown_prevents_network_and_reservations_after_restart(tracker,tmp_path,monkeypatch):
    monkeypatch.setenv('MEDICAL_GROQ_MIN_INTERVAL_SECONDS','0')
    b=DailyBudget(150000,tmp_path/'budget.sqlite3')
    t=Transport(error());m=RequestManager(t,budget=b,daily_usage=tracker)
    with pytest.raises(GroqProviderError):m.request(BODY)
    before=b.usage_status()['used'];assert t.calls==1
    restored=ProviderDailyUsage(tracker.path,'scope-a',clock=tracker.clock)
    t2=Transport((RESULT,{}));m2=RequestManager(t2,budget=b,daily_usage=restored)
    with pytest.raises(GroqProviderError) as exc:m2.request(BODY)
    assert exc.value.details['quota']=='tokens_per_day' and t2.calls==0
    assert b.usage_status()['used']==before and m2.snapshot()['attempts']==0
    tracker.clock.now+=227
    assert m2.request(BODY)==RESULT and t2.calls==1
    assert m2.usage_status()['provider_daily']['stale']
    assert m2.usage_status()['provider_daily']['used']==197687

def test_provider_snapshot_visible_during_generation(tracker,tmp_path):
    tracker.record(error().details)
    m=RequestManager(None,budget=DailyBudget(0,tmp_path/'budget'),daily_usage=tracker)
    m.lock.acquire()
    try: assert m.usage_status()['provider_daily']['used']==197687
    finally:m.lock.release()

def test_api_only_exposes_numeric_fields(tracker):
    tracker.record(error().details)
    data={'provider_daily':{**tracker.status(),'secret':'DO NOT EXPOSE'},'budget':{}}
    fake=SimpleNamespace(generator=SimpleNamespace(usage_status=lambda:data))
    origin='http://127.0.0.1:8000'
    with TestClient(create_app(factory=lambda *_:fake),base_url=origin,headers={'Origin':origin}) as c:
        assert c.get('/api/usage').status_code==404
        key=c.post('/api/session',json={}).json()['session']
        response=c.get('/api/usage',headers={'X-Chat-Session':key})
        assert response.json()['provider_daily']==tracker.status()
        assert 'DO NOT EXPOSE' not in response.text
