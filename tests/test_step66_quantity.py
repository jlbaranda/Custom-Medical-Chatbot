"""Categorical subtype labels are not doses or quantitative evidence."""
from guardrails.step66_quantity import remove_categorical_type_numbers
from guardrails.step641_quality import verify_high_impact
from guardrails.types import Passage


def passage(text):
    return Passage('test:chunk:0',text,'Type 1 Diabetes - MedlinePlus Summary',
                   'MedlinePlus','https://medlineplus.gov/type1diabetes.html',12.5)


def test_subtype_labels_are_not_numbers_to_verify_in_a_source_sentence():
    text='Type 1 diabetes may develop when the body cannot make enough insulin.'
    p=passage('People who have this condition can have trouble producing insulin. '
              'Type 1 diabetes is also called type one diabetes.')
    assert '1' not in remove_categorical_type_numbers(text)
    assert verify_high_impact(text,[p]) == (True,'not_high_impact')


def test_actual_numeric_claims_remain_under_full_locality_check():
    p=passage('Type 1 diabetes can require medical care. '
              'The amount 12 percent appears elsewhere in a different discussion.')
    claim='Type 1 diabetes occurs in 12 percent of patients.'
    assert '12' in remove_categorical_type_numbers(claim)
    verified,reason=verify_high_impact(claim,[p])
    assert not verified and reason=='numeric_context_not_source_local'


def test_superlatives_still_checked_for_subtypes():
    p=passage('Type 2 diabetes can have many causes and risk factors.')
    claim='Type 2 diabetes always has the same cause.'
    verified,reason=verify_high_impact(claim,[p])
    assert not verified and reason=='strong_qualifier_not_source_local'


def test_unrelated_numbers_do_not_get_removed():
    t='The test produced 2.5 mmol and 5 mg in 2019.'
    assert remove_categorical_type_numbers(t)==t
    assert remove_categorical_type_numbers('Type 1 diabetes and type 2 diabetes') == \
           'Type one diabetes and type two diabetes'
