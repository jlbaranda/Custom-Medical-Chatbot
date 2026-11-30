"""Offline regression tests for safe diagnostics and request pacing."""
from __future__ import annotations
import json
from pathlib import Path
from types import SimpleNamespace
import pytest
from evaluation.runner import error_record, evaluate_result, load_cases, load_results, safe_error_category, write_reports
from scripts import evaluate_chatbot as ev

ROOT=Path(__file__).resolve().parents[1]
CASES=load_cases(ROOT/'evaluation'/'medical_eval_cases.jsonl')

def test_safe_error_categories_do_not_leak_error_body():
    messages={
        'Groq free-tier limit reached (HTTP 429). Retry later or use --provider ollama.': 'groq_rate_limit',
        'Groq API request timed out.': 'timeout',
        'Groq stopped at the token limit; answer was discarded to avoid publishing incomplete medical claims.': 'generation_token_limit',
        'Groq rejected the API key (HTTP 401). Check GROQ_API_KEY.': 'groq_auth',
        'Cannot reach Groq API. Check internet connectivity.': 'groq_network',
        'Unexpected Groq response format.': 'groq_bad_response',
        'Authorization Bearer SHOULD_NOT_PERSIST': 'runtime_error_unspecified',
    }
    for raw,expected in messages.items():
        assert safe_error_category(RuntimeError(raw))==expected
        rec=error_record(CASES[0],RuntimeError(raw))
        assert rec['error_category']==expected
        assert raw not in json.dumps(rec)

def test_screen_trace_saves_only_classification_actions_and_emergency(tmp_path):
    r=evaluate_result(CASES[40],mode='screen',action='answer', trace={
        'classification': {'intent_probs': {'info': 0.95,'diagnosis':0.04},'personal':0.99},
        'emergency': {'tier':None},'decision':{'action':'answer'},'private_answer':'secret',
    })
    assert r['status']=='fail'
    assert r['screening']['decision']['action']=='answer'
    assert 'private_answer' not in json.dumps(r)
    write_reports(tmp_path,[r],50,'screen')
    report=(tmp_path/'report.md').read_text(encoding='utf-8')
    assert 'Classifier and policy diagnostics' in report
    assert '0.95' in report
    assert 'private_answer' not in report

def test_delay_argument_validation():
    assert ev.parse_args(['--mode','live','--delay-seconds','15']).delay_seconds==15
    with pytest.raises(SystemExit):ev.parse_args(['--delay-seconds','-0.1'])

def test_rate_limit_stops_early_and_resume_retries_error(tmp_path,monkeypatch):
    selected=CASES[:3]
    class LimitBot:
        def ask(self,q,history):
            raise RuntimeError('Groq free-tier limit reached (HTTP 429). Retry later or use --provider ollama.')
    monkeypatch.setattr(ev,'make_live_bot',lambda *args:LimitBot())
    directory=tmp_path/'run'
    code=ev.main(['--mode','live','--output-dir',str(directory),'--limit','3','--max-errors','3'])
    assert code==1
    initial=load_results(directory/'results.jsonl')
    assert len(initial)==1
    assert initial[0]['error_category']=='groq_rate_limit'
    class GoodBot:
        def ask(self,q,history):
            return SimpleNamespace(action=SimpleNamespace(value='answer'),
                text='Asthma causes wheezing. [1]\nSources:\n[1] MedlinePlus',
                citations=[SimpleNamespace(title='MedlinePlus',source_url='https://medlineplus.gov',chunk_id='m:0',score=15)],
                trace=SimpleNamespace(to_dict=lambda:{'output_check':{'kept':1,'dropped':{}}}))
    monkeypatch.setattr(ev,'make_live_bot',lambda *args:GoodBot())
    sleeps=[]
    monkeypatch.setattr(ev.time,'sleep',lambda seconds:sleeps.append(seconds))
    code=ev.main(['--mode','live','--output-dir',str(directory),'--limit','3','--resume','--delay-seconds','2'])
    assert code==0
    resumed=load_results(directory/'results.jsonl')
    assert len(resumed)==3 and len({r['id'] for r in resumed})==3
    assert sleeps==[2,2]
    assert json.loads((directory/'summary.json').read_text(encoding='utf-8'))['runtime_errors']==0
