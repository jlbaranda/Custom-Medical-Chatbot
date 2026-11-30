"""Regression tests for source-only UTI/diabetes enrichment + heading filtering."""
from guardrails.step641_quality import complete_sentence
from guardrails.step66_completeness import recover_missing_concepts
from guardrails.output_check import OutputCheck
from guardrails.types import Passage

CFG = {'retrieval': {'min_rerank_score': 9.5},
       'output': {'min_support': .5, 'block_doses_in': ['answer', 'redirect'],
                  'require_citations': True}}


def accepted(sentence):
    return OutputCheck(kept=[(sentence, [1])], layout=['paragraph'])


def source(title, text, score=10.1):
    return Passage('test-step67', text, title, 'MedlinePlus',
                   'https://medlineplus.gov/urinarytractinfections.html', score)


def test_medlineplus_real_uti_list_wording_is_recognized():
    text = ('The urinary system includes kidneys and the bladder. '
            'Urinary tract infections (UTIs) affect the urinary system. '
            'You may have a UTI if you notice: Pain or burning when you urinate '
            'Fever, tiredness, or shakiness An urge to urinate often '
            'Pressure in your lower belly Urine that smells bad or looks cloudy.')
    check = accepted('A UTI may involve pain or burning when you urinate.')
    outcome = recover_missing_concepts('What symptoms can a urinary tract infection cause?',
                                        check, [source('Urinary Tract Infections', text)],
                                        CFG, 'answer')
    assert 'frequency' in outcome['filled']
    assert any('urge to urinate often' in sentence.lower() for sentence, _ in check.kept)


def test_type2_causes_can_use_only_directly_supported_claims():
    text = ('Type 2 diabetes develops when the body does not use insulin well. '
            'Overweight and obesity can increase the risk of type 2 diabetes. '
            'Other possible risk factors include older age and family history.')
    check = accepted('Older age can increase risk of type 2 diabetes.')
    outcome = recover_missing_concepts('What factors contribute to type 2 diabetes?',
                                        check, [source('Diabetes Type 2', text, 12.5)], CFG, 'answer')
    assert outcome['rule'] == 'type2_causes'
    assert 'insulin' in outcome['filled']
    assert 'weight' in outcome['filled']


def test_source_question_fragments_not_treated_as_facts():
    assert not complete_sentence('What are common symptoms of GERD?')
    assert not complete_sentence('What are the symptoms of the common cold?')
    assert not complete_sentence('The pain: Starts between meals or during the night.')
    assert complete_sentence('A stroke is diagnosed with brain imaging.')


def test_no_enrichment_below_original_threshold():
    text = ('Type 2 diabetes develops when the body does not use insulin well. '
            'Overweight can increase the risk of type 2 diabetes.')
    check = accepted('Age is a risk factor for type 2 diabetes.')
    outcome = recover_missing_concepts('What factors contribute to type 2 diabetes?',
                                        check, [source('Diabetes Type 2', text, 8.0)], CFG, 'answer')
    assert outcome['added'] == 0
