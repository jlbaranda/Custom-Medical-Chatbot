"""Offline adapter for pre-SDK test fixtures; no HTTP is actually performed."""
import json
import urllib.request
import urllib.error
from guardrails.groq_reliability import status_error, safe_headers


def install_fake(monkeypatch, fake_open):
    import guardrails.cloud_generation as cloud
    class FakeTransport:
        def __init__(self,key,timeout): self.key,self.timeout=key,timeout
        def send(self,body):
            request=urllib.request.Request('https://api.groq.com/openai/v1/chat/completions',
                data=json.dumps(body).encode(),headers={'Authorization':'Bearer '+self.key,
                'Content-Type':'application/json','User-Agent':'Custom-Medical-Chatbot/1.1'})
            try:
                with fake_open(request,timeout=self.timeout) as response:
                    return json.loads(response.read()),safe_headers(getattr(response,'headers',{}))
            except urllib.error.HTTPError as exc:
                raw=exc.read().decode(errors='replace')
                try: data=json.loads(raw)
                except ValueError: data=raw
                raise status_error(exc.code,exc.headers,data) from None
    monkeypatch.setattr(cloud,'SDKTransport',FakeTransport)
    monkeypatch.setenv('MEDICAL_GROQ_DAILY_BUDGET','0')
    monkeypatch.setenv('MEDICAL_GROQ_MAX_RETRIES','0')
