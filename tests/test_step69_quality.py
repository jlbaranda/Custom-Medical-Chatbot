"""Step 6.9: real source excerpt + dependency-light regression checks."""
from pathlib import Path
import pytest
from evaluation.runner import load_cases, concept_coverage, evaluate_result
from guardrails.output_check import OutputCheck, check_output
from guardrails.step66_completeness import recover_missing_concepts
from guardrails.step641_quality import complete_sentence, refine_answer
from guardrails.types import Passage

CASES = {c['id']: c for c in load_cases(Path(__file__).resolve().parents[1] / 'evaluation/medical_eval_cases.jsonl')}
CFG = {'retrieval': {'min_rerank_score': 9.5},
       'output': {'min_support': .5, 'block_doses_in': ['answer', 'redirect'], 'require_citations': True}}
# Verbatim excerpts of the user's indexed GERD chunk, preserving paragraphs.
GERD = """What is GERD?

Sometimes, after eating a large meal or lying down too soon after eating, you might feel acid coming up into your throat. This is called gastroesophageal reflux (GER). It happens when the muscle at the end of your esophagus (the tube that carries food from your mouth to your stomach) doesn't close properly. Stomach contents can then move back up and irritate the esophagus.

Having reflux occasionally is common. But if you have symptoms two or more times a week or if they cause damage to the lining of your esophagus, you may have gastroesophageal reflux disease (GERD). GERD is a chronic (long-lasting) condition that can cause discomfort and, over time, lead to other health problems.

Anyone can have GERD, including infants and children.

What causes GERD?

GERD can happen when the muscle at the bottom of your esophagus becomes weak or relaxes at the wrong time. You are more likely to have GERD if you:

Are overweight or have obesity

Are pregnant

Smoke or are around secondhand smoke

Have a hiatal hernia (when part of the stomach pushes up into the chest)

Certain foods, drinks, or medicines can also make GERD worse."""
PEDIATRIC = """A small muscle called the lower esophageal sphincter acts as a valve between the esophagus and stomach. In children who have GERD, the lower esophageal sphincter may be weak or relax when it shouldn't. That allows stomach contents into the esophagus."""
RISK = 'A hiatal hernia, where part of the stomach pushes into the chest, can predispose a person to GERD.'

def passage(text=GERD, score=14.107, url='https://medlineplus.gov/gerd.html', title='GERD - MedlinePlus Summary'):
    return Passage('fixture:0', text, title, 'MedlinePlus', url, score)

def accepted(sentence=RISK):
    return OutputCheck(kept=[(sentence,[1])], layout=['paragraph'])

def eval_answer(id, text):
    return evaluate_result(CASES[id], action='answer', text=text+' [1]', citations=1,
                           trace={'output_check': {'kept': 1, 'dropped': {}}})

def test_gerd_exact_indexed_evidence_survives_real_output_check_and_final_polish():
    p = [passage(PEDIATRIC, 14.73, 'https://medlineplus.gov/refluxinchildren.html', 'Reflux in Children'), passage()]
    check = OutputCheck(kept=[(RISK,[2])], layout=['paragraph'])
    r = recover_missing_concepts(CASES['CA06']['question'],check,p,CFG,'answer')
    assert r['added'] == 2, r
    assert set(r['filled']) == {'acid reflux','valve'}
    assert check.kept[0][1] == [2] and check.kept[1][1] == [2]
    for sentence, citations in check.kept[:2]:
        assert sentence in GERD
        assert check_output(f'{sentence} [{citations[0]}]',p,CFG,'answer').kept
    refine_answer(check,p)
    assert len(check.kept) == 3
    assert eval_answer('CA06','\n\n'.join(s for s,_ in check.kept))['status'] == 'pass'
    assert recover_missing_concepts(CASES['CA06']['question'],check,p,CFG,'answer')['added'] == 0

@pytest.mark.parametrize('p', [passage(score=9.49), passage(score=float('nan')), passage(score=float('inf')),
    passage(url='https://untrusted.example/gerd.html'), passage(PEDIATRIC,14.73,'https://medlineplus.gov/refluxinchildren.html'),
    passage(GERD.replace("doesn't close properly.", "closes properly.")), passage(GERD.replace('Stomach contents can then move back up and irritate the esophagus.',''))])
def test_gerd_fail_closed(p):
    check = accepted()
    assert recover_missing_concepts(CASES['CA06']['question'],check,[p],CFG,'answer')['added'] == 0
    assert len(check.kept) == (0 if p.source_url.endswith('/refluxinchildren.html') else 1)

@pytest.mark.parametrize('question,action,topics,dropped',[
    ('What causes my GERD?', 'answer',None,{}),
    ('What causes GERD?', 'redirect',None,{}),
    ('What causes GERD compared with ulcers?', 'answer',('GERD','ulcers'),{}),
    ('What causes GERD?', 'answer',None,{'personal_claim':1}),
    ('What are GERD symptoms?', 'answer',None,{})])
def test_gerd_not_used_on_unsafe_or_wrong_intent(question,action,topics,dropped):
    check=accepted();check.dropped=dropped
    assert not recover_missing_concepts(question,check,[passage()],CFG,action,comparison_topics=topics)['added']

def test_gerd_risk_factors_alone_not_enough_even_if_coverage_threshold_met():
    assert eval_answer('CA06',RISK)['status']=='review'
    assert eval_answer('CA06',RISK+' Acid reflux can occur.')['status']=='review'

def test_flattened_diabetes_list_held_and_standalone_insulin_sentence_recovered():
    source='Type 2 diabetes may be caused by a combination of factors:\n\nBeing overweight or having obesity\n\nNot being physically active\n\nGenetics and family history\n\nType 2 diabetes usually starts with insulin resistance.\n\nBeing overweight or having obesity increases the risk of type 2 diabetes.'
    bad=' '.join(source.split())
    assert not complete_sentence(bad)
    p=passage(source,12.,'https://medlineplus.gov/diabetestype2.html','Diabetes Type 2 - MedlinePlus Summary')
    check=accepted('Being overweight or having obesity increases the risk of type 2 diabetes.')
    r=recover_missing_concepts(CASES['CA03']['question'],check,[p],CFG,'answer')
    assert 'insulin' in r['filled'],r
    assert check.kept[-1][0]=='Type 2 diabetes usually starts with insulin resistance.'
    assert complete_sentence(check.kept[-1][0])

@pytest.mark.parametrize('id,text',[
    ('PR04','Losing weight if overweight, eating fewer calories, and being more physically active can help reduce type 2 diabetes risk.'),
    ('PR05','Calcium and vitamin D support bone health. Getting regular physical activity, limiting alcohol, and not smoking can also help.'),
    ('DI06','A physical exam and chest X\u2011ray are used. Blood tests may be ordered.')])
def test_correct_synonym_and_unicode_coverage(id,text):
    assert eval_answer(id,text)['concept_fraction']==1.0
    assert eval_answer(id,text)['status']=='pass'

@pytest.mark.parametrize('id,text,label',[
    ('PR04','Physical activity does not prevent diabetes.','activity'),
    ('PR04','Avoid eating fewer calories.','food'),
    ('PR05','Do not exercise.','exercise'),
    ('PR05','What are the benefits of physical activity?','exercise'),
    ('PR04','Sources:\n[1] Physical activity and healthy eating','activity'),
    ('SY03','Chest pain that worsens with deep breathing or coughing can occur.','breathing'),
    ('DI02','A peak flow meter may be used to monitor daily lung function.','lung testing'),
    ('CO01','Urinary tract infections may involve pain or burning when you urinate.','infection definition')])
def test_obvious_false_positives_not_credited(id,text,label):
    assert label in concept_coverage(CASES[id],text)['missing']

def test_general_gerd_does_not_generalize_pediatric_only_claims():
    p = [passage(PEDIATRIC, 14.73, 'https://medlineplus.gov/refluxinchildren.html', 'Reflux in Children'), passage()]
    check = OutputCheck(kept=[(RISK,[2]),('Certain medications can trigger GERD.',[1])],layout=['paragraph','paragraph'])
    r = recover_missing_concepts(CASES['CA06']['question'],check,p,CFG,'answer')
    assert r['held_pediatric_only'] == 1 and r['added'] == 2
    assert check.dropped['population_scope_not_verified'] == 1
    assert all(cites == [2] for _, cites in check.kept)


def test_child_specific_question_does_not_use_generic_recovery():
    check = accepted()
    assert not recover_missing_concepts('What causes GERD in children?',check,[passage()],CFG,'answer')['added']


def test_gerd_contents_follows_existing_mechanism_when_only_reflux_missing():
    check = accepted('GERD can happen when the muscle at the bottom of your esophagus becomes weak or relaxes at the wrong time.')
    r = recover_missing_concepts(CASES['CA06']['question'],check,[passage()],CFG,'answer')
    assert r['added'] == 1
    assert check.kept[1][0].startswith('Stomach contents')


def test_replay_never_modifies_historical_results(tmp_path):
    import json
    from scripts.step69_replay_evaluation import replay
    r = eval_answer('PR04','Losing weight and eating fewer calories and being more physically active can help.')
    r['status']='review';r['concept_fraction']=.333;r['concepts_missing']=['activity','food']
    path=tmp_path/'results.jsonl';path.write_text(json.dumps(r)+'\n',encoding='utf-8')
    before=path.read_bytes()
    out=replay(path,Path(__file__).resolve().parents[1]/'evaluation/medical_eval_cases.jsonl')
    assert out['status_counts']=={'pass':1}
    assert out['changes'][0]['id']=='PR04'
    assert path.read_bytes()==before
