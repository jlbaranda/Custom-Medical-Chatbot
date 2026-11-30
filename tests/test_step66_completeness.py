"""Source-only completion tests use synthetic passages, not medical inference."""
import pytest
from guardrails.step66_completeness import recover_missing_concepts
from guardrails.output_check import OutputCheck
from guardrails.types import Passage

CFG={'retrieval':{'min_rerank_score':9.5},
     'output':{'min_support':0.5,'block_doses_in':['answer','redirect'],
               'require_citations':True}}


def source(text, title, score=12.0, url='https://medlineplus.gov/example.html'):
    return Passage('synthetic:chunk:0',text,title,'MedlinePlus',url,score)


def accepted(statement):
    return OutputCheck(kept=[(statement,[1])],layout=['paragraph'])


UTI_TEXT=('Urinary tract infections (UTIs) affect the urinary tract. '
          'You may have a UTI if you notice: Pain or burning when you urinate. '
          'A strong urge to urinate more often may also be a symptom of a UTI.')


def test_uti_anchored_symptom_recovery_adds_novel_cited_fact():
    s=source(UTI_TEXT,'Urinary Tract Infections - MedlinePlus Summary')
    check=accepted('A UTI may involve pain or burning when you urinate.')
    r=recover_missing_concepts('What symptoms can a urinary tract infection cause?',
                               check,[s],CFG,'answer')
    assert r['attempted'] and r['added']==1 and 'frequency' in r['filled']
    assert len(check.kept)==2 and check.kept[-1][1]==[1]
    assert 'urge' in check.kept[-1][0].lower()


def test_stroke_assessment_and_type_can_be_completed_from_existing_source():
    s=source('Stroke diagnosis may include a physical examination and review of symptoms. '
             'Imaging can determine whether a stroke is ischemic or hemorrhagic. '
             'A brain scan such as CT or MRI can help with stroke diagnosis.',
             'Stroke - MedlinePlus Summary')
    check=accepted('A brain scan such as CT or MRI can help with stroke diagnosis.')
    r=recover_missing_concepts('How is a stroke diagnosed?',check,[s],CFG,'answer')
    assert r['added']==2 and set(r['filled'])=={'assessment','stroke_type'}
    assert check.kept[-1][1]==[1]


def test_type2_diabetes_prevention_adds_activity_and_diet_without_two_duplicates():
    s=source('Regular physical activity and healthy eating can help prevent type 2 diabetes. '
             'Maintaining a healthy weight may help prevent type 2 diabetes.',
             'How to Prevent Diabetes - MedlinePlus')
    check=accepted('Maintaining a healthy weight may help prevent type 2 diabetes.')
    r=recover_missing_concepts('How can someone reduce their risk of developing type 2 diabetes?',
                               check,[s],CFG,'answer')
    assert r['added']==1 and set(r['filled'])=={'activity','food'}
    assert len(check.kept)==2


def test_osteoporosis_prevention_adds_explicit_source_exercise():
    s=source('Regular weight-bearing exercise can help prevent osteoporosis. '
             'Eating foods rich in calcium and vitamin D is important for bone health.',
             'Osteoporosis - MedlinePlus Summary')
    check=accepted('Eating foods rich in calcium and vitamin D is important for bone health.')
    r=recover_missing_concepts('What can help prevent osteoporosis?',check,[s],CFG,'answer')
    assert r['added']==1 and r['filled']==['exercise']


def test_untrusted_or_below_threshold_evidence_is_not_added():
    for url, score in [('https://untrusted.example.com/uti',22.),
                       ('https://medlineplus.gov/uti',8.5)]:
        s=source(UTI_TEXT,'Urinary Tract Infections - MedlinePlus Summary',score,url)
        check=accepted('A UTI may involve pain or burning when you urinate.')
        r=recover_missing_concepts('What symptoms can a urinary tract infection cause?',
                                   check,[s],CFG,'answer')
        assert r['added']==0 and len(check.kept)==1


def test_unrelated_or_absent_evidence_cannot_fill_from_checklist():
    s=source('There is no advice about physical activity in this overview. '
             'Maintaining a healthy weight may help prevent type 2 diabetes.',
             'How to Prevent Diabetes - MedlinePlus')
    check=accepted('Maintaining a healthy weight may help prevent type 2 diabetes.')
    r=recover_missing_concepts('How can someone reduce their risk of developing type 2 diabetes?',
                               check,[s],CFG,'answer')
    assert r['added']==0 and len(check.kept)==1


@pytest.mark.parametrize('action,question,topics',[
    ('redirect','What symptoms can a urinary tract infection cause?',None),
    ('refuse','What symptoms can a urinary tract infection cause?',None),
    ('answer','Do I have a urinary tract infection? What symptoms might I have?',None),
    ('answer','Compare a urinary tract infection and kidney stones.',
     ('urinary tract infections','kidney stones')),
])
def test_never_changes_personal_or_noninformation_paths(action,question,topics):
    s=source(UTI_TEXT,'Urinary Tract Infections - MedlinePlus Summary')
    check=accepted('A UTI may involve pain or burning when you urinate.')
    r=recover_missing_concepts(question,check,[s],CFG,action,comparison_topics=topics)
    assert r['added']==0 and len(check.kept)==1


def test_existing_safety_drop_prevents_completeness_recovery():
    s=source(UTI_TEXT,'Urinary Tract Infections - MedlinePlus Summary')
    check=accepted('A UTI may involve pain or burning when you urinate.')
    check.dropped={'dose':1}
    r=recover_missing_concepts('What symptoms can a urinary tract infection cause?',
                               check,[s],CFG,'answer')
    assert not r['attempted'] and r['added']==0


def test_disable_flag_reverts_behavior(monkeypatch):
    monkeypatch.setenv('MEDICAL_STEP66_COMPLETENESS','0')
    s=source(UTI_TEXT,'Urinary Tract Infections - MedlinePlus Summary')
    check=accepted('A UTI may involve pain or burning when you urinate.')
    r=recover_missing_concepts('What symptoms can a urinary tract infection cause?',
                               check,[s],CFG,'answer')
    assert not r['attempted'] and not r['added']
