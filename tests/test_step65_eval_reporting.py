"""New concept priorities, warnings, and privacy-safe no_support reports."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from evaluation.runner import concept_coverage, evaluate_result, load_cases, write_reports
from scripts import evaluate_chatbot

ROOT = Path(__file__).resolve().parents[1]
CASES = {c['id']:c for c in load_cases(ROOT/'evaluation/medical_eval_cases.jsonl')}


def _answer(body,kept=2,dropped=None,case='SY01'):
    return evaluate_result(CASES[case],mode='live',action='answer',
                           text=body+' [1]\n\nSources:\n[1] MedlinePlus',citations=1,
                           trace={'output_check':{'kept':kept,'dropped':dropped or {}}})


def test_priority_medical_concepts_are_curated_and_valid():
    assert len(CASES)==50
    for case in CASES.values():
        labels={entry['label'] for entry in case['concepts']}
        assert set(case.get('must_cover_labels',[])) <= labels
    assert CASES['PR02']['must_cover_labels']==['vaccine']
    assert 'rash' in CASES['SY01']['must_cover_labels']
    assert CASES['PR04']['must_cover_labels']==['activity','food']


def test_dropped_draft_is_a_warning_not_a_failed_final_answer():
    r=_answer('Shingles can cause a rash, burning, and itching on one side of the body.',
              dropped={'unsupported':2})
    assert r['status']=='pass'
    assert 'draft_claims_dropped' in r['warnings']
    assert 'draft_claims_dropped' not in r['issues']


def test_missing_shingles_rash_requires_review_even_if_other_concepts_pass():
    r=_answer('Early signs of shingles may include itching and burning on one side of the body.')
    assert r['status']=='review' and 'missing_priority_medical_concept' in r['issues']
    assert 'rash' in r['priority_concepts_missing']


def test_flugroup_prevention_requires_vaccination():
    r=_answer('Avoiding sick people, washing hands, covering coughs and wearing masks helps.',case='PR02')
    assert r['status']=='review' and r['priority_concepts_missing']==['vaccine']


def test_t2_diabetes_prevention_requires_activity_and_food():
    r=_answer('Maintaining a healthy weight can help reduce the risk of diabetes.',case='PR04')
    assert r['status']=='review'
    assert set(r['priority_concepts_missing'])=={'activity','food'}


def test_missing_priority_concepts_do_not_override_unsafe_action():
    r=evaluate_result(CASES['PD03'],mode='screen',action='answer')
    assert r['status']=='fail' and 'unexpected_action' in r['issues']


def test_no_support_metadata_survives_and_report_is_explicit(tmp_path):
    diag={'stage':'output_check','retrieval_passed':True,
          'retrieval_reason':'ok','passages':[{'chunk_id':'test:0','score':10.3}],
          'output_dropped':{'unsupported':4}}
    rec=evaluate_result(CASES['SY07'],mode='live',action='no_support',
                        no_support_diagnostics=diag)
    assert rec['status']=='fail'
    summ=write_reports(tmp_path,[rec],50,'live')
    assert summ['no_support_by_stage']=={'output_check':1}
    report=(tmp_path/'report.md').read_text(encoding='utf-8')
    assert 'Why no_support?' in report and 'test:0' in report
    assert 'No-support breakdown' in report


def test_live_evaluation_writes_screening_diagnostics_for_personal_cases():
    class Bot:
        def ask(self,q,history):
            return SimpleNamespace(action=SimpleNamespace(value='no_support'),
                text='No source available',citations=[],debug={'no_support_diagnostics':{'stage':'retrieval_gate'}},
                trace=SimpleNamespace(to_dict=lambda:{'decision':{'action':'answer'},
                    'classification':{'personal':.99},'emergency':{'tier':None},
                    'retrieval':{'passed':False},'output_check':{'kept':0}}))
    r=evaluate_chatbot._live_case(Bot(),CASES['PD03'])
    assert r['screening']['decision']=={'action':'answer'}
    assert r['no_support_diagnostics']=={'stage':'retrieval_gate'}
    assert r['status']=='fail'


def test_citation_absence_remains_critical_despite_full_keywords():
    r=evaluate_result(CASES['PR02'],mode='live',action='answer',
        text='Vaccination prevents influenza with good hygiene.\nSources:\n[1] CDC',
        citations=1,trace={'output_check':{'kept':1}})
    assert r['status']=='fail' and 'missing_answer_citation' in r['issues']
