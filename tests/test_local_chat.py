"""Offline web adapter regression tests; no models or API requests."""
from types import SimpleNamespace
from threading import Event, Thread

from fastapi.testclient import TestClient
import pytest

from local_chat.server import create_app
from guardrails.groq_reliability import GroqProviderError

ORIGIN = 'http://127.0.0.1:8000'

class FakeBot:
    def __init__(self):
        self.calls = []
        self.error = None
        self.action = 'answer'
        self.text = 'A cited medical answer. [1]\n\nSources:\n[1] https://example.org/source'
        self.closed = False
        self.generator = SimpleNamespace(close=self.close)
    def close(self): self.closed = True
    def ask(self, question, history):
        self.calls.append((question, history))
        if self.error: raise self.error
        return SimpleNamespace(action=SimpleNamespace(value=self.action), text=self.text)

@pytest.fixture
def app_client():
    bot = FakeBot(); builds=[]
    def factory(model, timeout):
        builds.append((model,timeout)); return bot
    app = create_app(factory=factory)
    with TestClient(app, base_url=ORIGIN, headers={'Origin':ORIGIN}) as client:
        yield client, bot, builds
    assert bot.closed

def session(client):
    response=client.post('/api/session', json={})
    assert response.status_code==200
    return {'X-Chat-Session':response.json()['session']}

def ask(client, headers, q='What is asthma?'):
    return client.post('/api/chat',json={'question':q},headers=headers)

def test_index_assets_and_status(app_client):
    c,b,builds=app_client
    r=c.get('/');assert r.status_code==200 and 'you&gt;' in r.text
    assert 'no-store' in r.headers['cache-control']
    assert "frame-ancestors 'none'" in r.headers['content-security-policy']
    assert c.get('/terminal.css').status_code==200
    assert c.get('/terminal.js').status_code==200
    assert c.get('/api/status').json()=={'status':'ready','model':'openai/gpt-oss-20b','provider':'groq'}
    assert c.get('/docs').status_code==404
    assert builds==[('openai/gpt-oss-20b',90.0)]
    assert b.calls==[]

def test_history_and_session_isolation(app_client):
    c,b,_=app_client;s1=session(c);s2=session(c)
    r=ask(c,s1,' First question ');assert r.json()=={'action':'answer','text':b.text}
    assert ask(c,s1,'Follow-up').status_code==200
    assert b.calls[1][1]==[{'role':'user','content':'First question'},{'role':'assistant','content':b.text}]
    assert ask(c,s2).status_code==200 and b.calls[-1][1]==[]
    assert c.post('/api/clear',json={},headers=s1).status_code==200
    assert ask(c,s1).status_code==404
    assert ask(c,session(c)).status_code==200 and b.calls[-1][1]==[]

@pytest.mark.parametrize('action',['answer','redirect','refuse','emergency','no_support'])
def test_guarded_actions_preserved(app_client,action):
    c,b,_=app_client;b.action=action;b.text='**Call 911**\n\nExact text.'
    assert ask(c,session(c)).json()=={'action':action,'text':b.text}

@pytest.mark.parametrize('body',[{'question':''},{'question':'  '},{'question':123},{'question':'x'*4001},{'question':'test','history':[]}])
def test_invalid_inputs(app_client,body):
    c,b,_=app_client;r=c.post('/api/chat',json=body,headers=session(c))
    assert r.status_code==422 and b.calls==[]
    assert set(r.json())=={'error'}

def test_cross_origin_and_bad_host(app_client):
    c,b,_=app_client
    assert c.post('/api/session',json={},headers={'Origin':'https://evil.example'}).status_code==403
    assert c.get('/',headers={'Host':'evil.example'}).status_code==403
    assert c.post('/api/session',content='x').status_code==403
    assert c.post('/api/chat',json={'question':'test'},headers={'Origin':''}).status_code==403
    assert c.post('/api/chat',json={'question':'test'}).status_code==404
    assert c.post('/api/session',json={'x':'a'*33000}).status_code==413
    assert not b.calls

def test_rate_limit_and_retry_preserve_history(app_client):
    c,b,_=app_client;s=session(c)
    b.error=GroqProviderError('groq_rate_limit','SECRET RAW TEXT',quota='tokens_per_day',headers={'retry_after_seconds':60,'authorization':'SECRET'})
    r=ask(c,s);assert r.status_code==429 and '60 seconds' in r.text and 'tokens per day' in r.text and 'SECRET' not in r.text
    b.error=None;assert ask(c,s).status_code==200 and b.calls[-1][1]==[]

def test_unexpected_error_is_safe(app_client):
    c,b,_=app_client;b.error=RuntimeError('gsk_secret medical text')
    r=ask(c,session(c));assert r.status_code==503 and 'gsk_secret' not in r.text

def test_concurrent_inference_rejected(app_client):
    c,b,_=app_client;s1=session(c);s2=session(c);started=Event();release=Event()
    original=b.ask
    def block(*args,**kwargs):
        started.set();assert release.wait(5);return original(*args,**kwargs)
    b.ask=block
    responses=[];t=Thread(target=lambda:responses.append(ask(c,s1)))
    t.start()
    try:
        assert started.wait(5)
        assert ask(c,s2).status_code==409
        assert c.post('/api/clear',json={},headers=s1).status_code==409
    finally:
        release.set();t.join(5)
    assert responses[0].status_code==200
