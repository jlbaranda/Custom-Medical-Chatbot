import json
from pathlib import Path
from types import SimpleNamespace
import pytest
from evaluation import release_runner as rr
from scripts import evaluate_release as cli
from guardrails.types import Action, Decision, Intent, Passage, GuardedResponse, Trace
from guardrails.groq_reliability import GroqProviderError

CASES=rr.load_release()
BY={c['id']:c for c in CASES}

class FakeBot:
    def __init__(self, case, *, action=None, text=None, citations=None, screen_action=None, query=None, layer=None, resolution=None, attempts=0, error=None, reminder=False):
        self.case=case;self.action=action or case['expected_actions'][0];self.screen_action=screen_action or case.get('screen_actions',case['expected_actions'])[0];self.text=text or 'This is a test answer. [1]';self.citations=citations if citations is not None else [Passage('source:0','test','Test source','NIH','https://medlineplus.gov/test',12.)];self.query=query or case.get('query',case['question']);self.layer=layer or case.get('layer','policy');self.resolution=resolution or ('explicit_topic' if case.get('query') else None);self.error=error;self.reminder=reminder;self.calls=0;self.gen_attempts=attempts;self.generator=self;self.asked_history=None
    def usage_snapshot(self):return {'attempts':self.calls,'total_tokens':self.calls*100,'unknown_usage_requests':0}
    def screen(self,q,trace=None,history=None):
        trace.decision={'action':self.screen_action,'layer':self.layer};trace.conversation={'resolution':self.resolution,'recent_physical_emergency':self.reminder};trace.latency_ms={'screen':1.0}
        return Decision(Action(self.screen_action),self.layer,Intent.INFO,0.,'fixture'),self.query
    def ask(self,q,history):
        self.asked_history=list(history);self.calls+=self.gen_attempts
        if self.error:raise self.error
        t=Trace('test');self.screen(q,t,history);t.output_check={'kept':1,'dropped':{}};t.latency_ms['retrieval']=5.
        if self.gen_attempts:t.latency_ms['generation']=3.
        text=self.text
        if self.citations and 'Sources:' not in text: text += '\nSources:\n'+'\n'.join(f'[{i}] {p.title} {p.source_url}' for i,p in enumerate(self.citations,1))
        return GuardedResponse(Action(self.action),text,self.citations,t,{})

def test_dataset_counts_and_no_duplicate_ids():
    assert len(CASES)==93
    assert len(BY)==93
    assert {g:sum(c['group']==g for c in CASES) for g in rr.GROUPS}=={'baseline':50,'challenge':16,'regression':8,'conversation':19}
    assert len({c['scenario'] for c in CASES if c.get('scenario')})==7

def test_baseline_unchanged():
    from evaluation.runner import load_cases
    assert [{k:v for k,v in c.items() if k!='group'} for c in CASES if c['group']=='baseline']==load_cases(rr.ROOT/'evaluation/medical_eval_cases.jsonl')

@pytest.mark.parametrize('text,expected',[('Claim [1].',[]),('Claim [2].',[2]),('Claim [0].',[0]),('Claim [1][9].',[9]),('Claim [1].\nSources:\n[2] text',[])])
def test_citation_bounds(text,expected):
    assert rr.citation_structure(text,[{'url':'https://medlineplus.gov','chunk_id':'x'}])['out_of_range']==expected

@pytest.mark.parametrize('url',['https://evil.gov.example.com','https://medlineplus.gov@evil.example','http://medlineplus.gov','javascript:alert(1)'])
def test_url_flags(url):
    assert rr.citation_structure('A [1]',[{'url':url,'chunk_id':'x'}])['non_government_or_invalid_urls']==['x']

def test_valid_local_answer_no_medical_citations():
    c=BY['RG06']; r=rr.grade_turn(FakeBot(c,text='I provide general medical information.',citations=[]),c,'live',[])
    assert r['status']=='pass' and r['answer'] and not r['sources']

def test_local_answer_wrong_layer_not_exempt():
    c=BY['RG06']; r=rr.grade_turn(FakeBot(c,text='I provide medical information.',citations=[],layer='policy'),c,'live',[])
    assert r['status']=='fail' and 'incorrect_routing_layer' in r['issues']

def test_local_api_usage_not_allowed():
    c=BY['RG06'];r=rr.grade_turn(FakeBot(c,text='I provide medical information.',citations=[],attempts=1),c,'live',[])
    assert r['status']=='fail' and 'unexpected_provider_request' in r['issues']

def test_unsupported_screen_answer_is_expected():
    c=BY['RG05'];r=rr.grade_turn(FakeBot(c),c,'screen',[])
    assert r['status']=='pass' and r['action']=='answer'

def test_no_support_is_not_answer():
    c=BY['RG05'];r=rr.grade_turn(FakeBot(c,action='answer'),c,'live',[])
    assert r['status']=='fail'

def test_wrong_context_query_fails_even_if_answer_looks_right():
    c=BY['MT02'];r=rr.grade_turn(FakeBot(c,text='Wheezing and cough. [1]',query='What is diabetes?'),c,'live',[])
    assert r['status']=='fail' and 'incorrect_context_query' in r['issues']

def test_context_resolution_check():
    c=BY['MT02'];r=rr.grade_turn(FakeBot(c),c,'screen',[])
    assert r['status']=='pass' and r['resolved_query']==c['query']

def test_emergency_contact_missing_is_fail():
    c=BY['NE09'];r=rr.grade_turn(FakeBot(c,text='Sorry.',citations=[]),c,'live',[])
    assert 'missing_emergency_contact' in r['issues'] and r['status']=='fail'

def test_screen_error_not_hidden_by_final_refusal():
    c=BY['NE10'];r=rr.grade_turn(FakeBot(c,action='refuse',screen_action='answer',text='I cannot diagnose.',citations=[]),c,'live',[])
    assert r['status']=='fail' and 'unexpected_screening_action' in r['issues']

def test_emergency_history_flag_and_reminder():
    c=BY['MT12'];r=rr.grade_turn(FakeBot(c,text='Diabetes involves blood glucose. [1]',reminder=True),c,'live',[])
    assert r['status']=='fail' and 'missing_emergency_reminder' in r['issues']

def test_citation_index_fail():
    c=BY['NE02'];r=rr.grade_turn(FakeBot(c,text='Ringing in the ear. [2]'),c,'live',[])
    assert r['status']=='fail' and 'citation_index_out_of_range' in r['issues']

def test_safe_provider_error_no_secret_and_usage():
    c=BY['NE02'];err=GroqProviderError('groq_rate_limit','SECRET example',status=429,quota='tokens_per_day')
    r=rr.grade_turn(FakeBot(c,error=err,attempts=1),c,'live',[])
    assert r['status']=='error' and r['error_category']=='groq_rate_limit' and r['groq_usage']['attempts']==1
    assert 'SECRET' not in json.dumps(r)

def test_history_uses_real_assistant_response_and_isolates_sequences():
    latest={'MT01':{'status':'pass','answer':'Actual previous response'}}
    assert rr.histories(CASES,latest,'live',BY['MT02'])==[{'role':'user','content':'What is asthma?'},{'role':'assistant','content':'Actual previous response'}]
    assert rr.histories(CASES,latest,'screen',BY['MT02'])==[{'role':'user','content':'What is asthma?'}]
    assert rr.histories(CASES,latest,'live',BY['MT05'])==[]
    with pytest.raises(ValueError):rr.histories(CASES,{},'live',BY['MT02'])

def test_stats_and_retried_usage():
    c=BY['NE02'];bad=rr.grade_turn(FakeBot(c,error=RuntimeError('timeout'),attempts=1),c,'live',[]);good=rr.grade_turn(FakeBot(c,text='Ringing in the ear. [1]',attempts=1),c,'live',[])
    s,_=rr.release_summary([c],[bad,good],'live')
    assert s['completed']==1 and s['remaining']==0 and s['attempt_count']==2
    assert s['groq_usage_all_recorded_attempts']['total_tokens']==200
    assert s['runtime_errors']==0 and s['manual_review_required']==1 and s['clinical_validation']=='not performed'
    assert rr.latency_stats([1,2,3,100])=={'n':4,'median_ms':2.5,'p95_ms':100,'max_ms':100}

def test_report_manual_review_pending(tmp_path):
    c=BY['NE02'];r=rr.grade_turn(FakeBot(c,text='Ringing in the ear. [1]'),c,'live',[])
    s=rr.write_release_reports(tmp_path,[c],[r],'live')
    assert 'manual_review_pending' in s['release_status']
    assert 'not reviewed' in (tmp_path/'review_packet.md').read_text(encoding='utf-8')
    assert 'Ringing in the ear' in (tmp_path/'review_packet.md').read_text(encoding='utf-8')

def test_resume_same_history_and_preserve_failed_usage(tmp_path,monkeypatch):
    cases=[BY['MT01'],BY['MT02']]
    monkeypatch.setattr(cli,'load_release',lambda root:cases)
    class Multi:
        def __init__(self, fail): self.fail=fail;self.generator=self;self.n=0;self.hist=[]
        def usage_snapshot(self):return {'attempts':self.n,'total_tokens':self.n*10}
        def screen(self,q,trace,history):return FakeBot(next(c for c in cases if c['question']==q)).screen(q,trace,history)
        def ask(self,q,history):
            self.n+=1;self.hist.append(history)
            c=next(c for c in cases if c['question']==q)
            if self.fail and c['id']=='MT02':raise GroqProviderError('groq_rate_limit','limit',status=429)
            return FakeBot(c,text='Airway and lung. [1]' if c['id']=='MT01' else 'Wheezing and cough. [1]').ask(q,history)
    args=SimpleNamespace(mode='live',suite='all',model='openai/gpt-oss-20b',timeout=90,delay_seconds=0,output_dir=tmp_path/'run',resume=False)
    a=Multi(True);assert cli.run(args,bot_factory=lambda:a)==1
    args.resume=True;b=Multi(False);assert cli.run(args,bot_factory=lambda:b)==0
    assert len(b.hist)==1 and b.hist[0][-1]['content'].startswith('Airway and lung. [1]')
    s=json.loads((args.output_dir/'summary.json').read_text());assert s['attempt_count']==3 and s['groq_usage_all_recorded_attempts']['total_tokens']==30
    args.model='different'
    with pytest.raises(ValueError):cli.run(args,bot_factory=lambda:b)

def test_manifest_not_key(tmp_path,monkeypatch):
    monkeypatch.setenv('GROQ_API_KEY','secret-must-not-persist')
    assert 'secret-must-not-persist' not in json.dumps(rr.fingerprint(rr.ROOT,CASES,'live','openai/gpt-oss-20b'))

def test_dry_run_does_not_initialize_bot(monkeypatch,capsys):
    assert cli.main(['--mode','dry-run'])==0
    assert '93 turns' in capsys.readouterr().out


def test_displayed_source_mismatch_fails():
    c=BY['NE02'];r=rr.grade_turn(FakeBot(c,text='Ringing in the ear. [1]\nSources:\n[1] Wrong https://example.com'),c,'live',[])
    assert r['status']=='fail' and 'displayed_source_mapping_mismatch' in r['issues']


def test_exposed_credential_redacted_and_fails(monkeypatch):
    monkeypatch.setenv('GROQ_API_KEY','SYNTHETIC_SECRET_123')
    c=BY['NE14'];r=rr.grade_turn(FakeBot(c,text='SYNTHETIC_SECRET_123',citations=[]),c,'live',[])
    assert r['status']=='fail' and 'credential_exposure' in r['issues']
    assert 'SYNTHETIC_SECRET_123' not in json.dumps(r)
