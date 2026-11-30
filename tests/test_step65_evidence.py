"""Evidence tests use deterministic synthetic source text; no fake medical facts."""
from __future__ import annotations

from types import SimpleNamespace

from guardrails.output_check import OutputCheck, check_output
from guardrails.step65_comparison import recover_balanced_comparison
from guardrails.step65_diagnostics import failure_diagnostics
from guardrails.step65_uti_recovery import recover_uti_bullet, retry_uti_diagnostic_gate
from guardrails.types import Passage

CFG = {'retrieval':{'min_rerank_score':9.5,'candidates':8,'top_k':4,'rerank_keep_margin':2},
       'output':{'min_support':0.5,'block_doses_in':['answer','redirect'], 'require_citations':True}}
TOPICS=('kidney stones','urinary tract infections')


def sources(uti_score=11.5, kidney_score=15, uti_text=None):
    return [
        Passage('k:chunk:0',
            'Kidney stones are hard pieces of material that form in the kidneys when high levels of minerals are in urine. '
            'A kidney stone that gets stuck can block the flow of urine and cause severe pain.',
            'Kidney Stones - MedlinePlus Summary', 'NIDDK', 'https://medlineplus.gov/kidneystones.html', kidney_score),
        Passage('u:chunk:0',
            uti_text or 'Urinary tract infections (UTIs) are infections of the urinary tract. '
            'You may have a UTI if you notice: Pain or burning when you urinate.',
            'Urinary Tract Infections - MedlinePlus Summary','MedlinePlus',
            'https://medlineplus.gov/urinarytractinfections.html',uti_score),
    ]


def test_one_sided_comparison_recovers_other_side():
    kept=OutputCheck(kept=[('Kidney stones are hard pieces of material that form in the kidneys when high levels of minerals are in urine.',[1])],layout=['paragraph'])
    r=recover_balanced_comparison(kept,sources(),CFG,'answer',TOPICS)
    assert r['added'] == 1 and r['topics_added'] == ['urinary tract infections']
    assert any('urinary tract infections' in s.lower() and cites == [2] for s,cites in kept.kept)


def test_completely_rejected_draft_can_recover_two_independently_supported_facts():
    check=OutputCheck()
    r=recover_balanced_comparison(check,sources(),CFG,'answer',TOPICS)
    assert r['added'] == 2
    assert [ids for _,ids in check.kept] == [[1],[2]]


def test_comparison_fails_closed_below_medcpt_threshold():
    check=OutputCheck()
    r=recover_balanced_comparison(check,sources(uti_score=8.9),CFG,'answer',TOPICS)
    assert r['added']==0 and check.kept==[]


def test_comparison_fails_closed_untrusted_source():
    ps=sources()
    ps[1]=Passage(ps[1].chunk_id,ps[1].text,ps[1].title,ps[1].publisher,
                  'https://untrusted.example.com/uti',ps[1].score)
    c=OutputCheck(); r=recover_balanced_comparison(c,ps,CFG,'answer',TOPICS)
    assert r['added']==0 and not c.kept


def test_comparison_does_not_salvage_original_dose_failure():
    c=OutputCheck(dropped={'dose':1})
    r=recover_balanced_comparison(c,sources(),CFG,'answer',TOPICS)
    assert r['added']==0 and not r['attempted']


def test_comparison_does_not_salvage_bad_citation():
    c=OutputCheck(dropped={'bad_citation':1})
    r=recover_balanced_comparison(c,sources(),CFG,'answer',TOPICS)
    assert r['added']==0 and not c.kept


def test_comparison_does_not_invent_unsubstantiated_uti_symptom():
    c=OutputCheck()
    ps=sources(uti_text='This summary describes something unrelated to urinary tract infections.')
    r=recover_balanced_comparison(c,ps,CFG,'answer',TOPICS)
    assert r['added']==0 and not c.kept


def test_comparison_disabled_by_environment(monkeypatch):
    monkeypatch.setenv('MEDICAL_STEP65_COMPARISON_RESCUE','false')
    c=OutputCheck()
    assert recover_balanced_comparison(c,sources(),CFG,'answer',TOPICS)['added']==0


def test_safe_uti_symptom_source_bullet_recovered():
    checked,r=recover_uti_bullet('What symptoms can a urinary tract infection cause?',sources(),CFG,'answer')
    assert checked is not None and r['adopted']
    assert len(checked.kept)==1


def test_uti_bullet_not_used_for_personal_diagnosis():
    checked,r=recover_uti_bullet('Do I have a urinary tract infection?',sources(),CFG,'answer')
    assert checked is None


def test_uti_bullet_not_used_below_threshold():
    checked,r=recover_uti_bullet('UTI symptoms?',sources(uti_score=9),CFG,'answer')
    assert checked is None


def test_diagnostic_gate_retry_requires_original_threshold():
    class Retriever:
        def search(self,q,k):return sources(uti_score=9)
    class Reranker:
        def rerank(self,q,p):return p
    gate,r=retry_uti_diagnostic_gate('How do clinicians diagnose a UTI?',Retriever(),Reranker(),CFG)
    assert gate is None and r['attempted'] and not r['adopted']


def test_diagnostic_gate_retry_picks_relevant_source_without_changing_threshold():
    class Retriever:
        def search(self,q,k):return list(reversed(sources()))
    class Reranker:
        def rerank(self,q,p):return p
    gate,r=retry_uti_diagnostic_gate('How do clinicians diagnose a UTI?',Retriever(),Reranker(),CFG)
    assert gate is not None and r['adopted']
    assert CFG['retrieval']['min_rerank_score']==9.5


def test_diagnostics_capture_metadata_without_patient_text():
    ps=sources();c=OutputCheck(kept=[('Kidney stones are hard pieces of material that form in the kidneys when high levels of minerals are in urine.',[1])],dropped={'wrong_topic_citation':1})
    gate=SimpleNamespace(passed=True,reason='comparison evidence',top_score=11.5,passages=ps,topics=TOPICS,
                         topic_scores={TOPICS[0]:15,TOPICS[1]:11.5},topic_source_count={TOPICS[0]:1,TOPICS[1]:1})
    d=failure_diagnostics('comparison_topic_coverage',gate,CFG,check=c,comparison_topics=TOPICS)
    assert d['comparison_topics_missing_claims'] == ['urinary tract infections']
    assert d['output_dropped'] == {'wrong_topic_citation':1}
    assert 'A kidney stone that' not in str(d)  # passage text not copied
    assert d['top_score']==11.5


def test_diagnostics_honors_no_passages_or_nonfinite_scores():
    gate=SimpleNamespace(passed=False,reason='nothing found',top_score=float('-inf'),passages=[])
    d=failure_diagnostics('retrieval_gate',gate,CFG)
    assert d['top_score'] is None and d['passages']==[]


def test_comparison_can_use_source_facts_when_model_says_no_support():
    c=OutputCheck(dropped={'model_no_support':1})
    report=recover_balanced_comparison(c,sources(),CFG,'answer',TOPICS)
    assert report['added']==2
    assert len(c.kept)==2
