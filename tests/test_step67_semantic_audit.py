"""Audit must not regrade or modify original outcomes."""
from scripts.step67_semantic_audit import audit_record


def test_synonyms_are_visible_without_changing_score():
    record = {'id': 'PR04', 'status': 'review', 'concepts_missing': ['activity', 'food'],
              'answer': 'Someone may benefit from being more physically active and eating fewer calories. [1]\nSources:\n[1] Site'}
    result = audit_record(record)
    assert result['possible_synonym_false_negatives'] == ['activity', 'food']
    assert record['status'] == 'review'


def test_sources_cannot_supply_missing_answer_concept():
    record = {'id': 'PR05', 'status': 'review', 'concepts_missing': ['exercise'],
              'answer': 'Vitamin D helps bone health. [1]\nSources:\n[1] Exercise and Bones'}
    assert audit_record(record)['possible_synonym_false_negatives'] == []
