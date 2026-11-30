"""Step 6.6 topic-precision regression cases (no model/network dependency)."""
import pytest
from guardrails.comparison import (detect_comparison, _title_mentions_topic,
                                  comparison_retrieval_gate)
from guardrails.source_alignment import mentioned_topics, has_supported_claim_for_each_topic
from guardrails.step66_topics import named_pair
from guardrails.types import Passage


@pytest.mark.parametrize('question,topics', [
    ('Compare type 1 diabetes with type 2 diabetes.', ('type 1 diabetes','type 2 diabetes')),
    ('Compare diabetes type 2 versus diabetes type 1.', ('type 2 diabetes','type 1 diabetes')),
    ('How are type 1 and type 2 diabetes different?', ('type 1 diabetes','type 2 diabetes')),
    ('Compare GERD and peptic ulcers.', ('gerd','peptic ulcer')),
    ('What is different about peptic ulcer disease versus gastroesophageal reflux disease?',
     ('peptic ulcer','gerd')),
])
def test_specific_comparisons_are_distinct(question,topics):
    assert detect_comparison(question)==topics


@pytest.mark.parametrize('question', [
    'How is type 2 diabetes diagnosed?', 'What causes acid reflux?',
    'Compare type 1 diabetes with hypertension.',
    'How do I manage GERD?', 'Do I have peptic ulcers?',
])
def test_specific_pair_not_inferred_from_one_condition(question):
    assert named_pair(question) is None


def test_subtype_source_titles_must_match_exact_type():
    assert not _title_mentions_topic('Diabetes - MedlinePlus Summary','type 1 diabetes')
    assert not _title_mentions_topic('Type 2 Diabetes - MedlinePlus Summary','type 1 diabetes')
    assert _title_mentions_topic('Diabetes Type 1 - MedlinePlus Summary','type 1 diabetes')
    assert _title_mentions_topic('Diabetes Type 2 - MedlinePlus Summary','type 2 diabetes')
    assert _title_mentions_topic('GERD - MedlinePlus Summary','gerd')
    assert _title_mentions_topic('Peptic Ulcer - MedlinePlus Summary','peptic ulcer')
    assert not _title_mentions_topic('Diabetes - MedlinePlus Summary','peptic ulcer')


def test_subtype_claims_remain_distinct_in_citation_alignment():
    topics=('type 1 diabetes','type 2 diabetes')
    assert mentioned_topics('Type 1 diabetes affects pancreatic insulin production.',topics)=={topics[0]}
    assert mentioned_topics('Type 2 diabetes affects how insulin is used.',topics)=={topics[1]}
    p1=Passage('one','Type 1 diabetes is a condition.','Type 1 Diabetes - MedlinePlus',
               'NLM','https://medlineplus.gov/type1diabetes.html',12.)
    p2=Passage('two','Type 2 diabetes is a condition.','Type 2 Diabetes - MedlinePlus',
               'NLM','https://medlineplus.gov/diabetestype2.html',12.)
    assert not has_supported_claim_for_each_topic([('Type 2 diabetes affects insulin.',[2])],
                                                  [p1,p2],topics)
    assert has_supported_claim_for_each_topic([('Type 1 diabetes is a condition.',[1]),
                                               ('Type 2 diabetes is a condition.',[2])],
                                              [p1,p2],topics)


def test_independent_comparison_gates_do_not_accept_broad_diabetes_only():
    cfg={'retrieval':{'min_rerank_score':9.5,'min_rerank_score_redirect':10.0,
                      'top_k':4,'candidates':8,'rerank_keep_margin':2}}
    generic=Passage('general','Diabetes is a disorder.','Diabetes - MedlinePlus Summary',
                    'NLM','https://medlineplus.gov/diabetes.html',15.)
    second=Passage('type2','Type 2 diabetes occurs when the body is unable to use insulin well.',
                   'Diabetes Type 2 - MedlinePlus Summary', 'NLM',
                   'https://medlineplus.gov/diabetestype2.html',15.)
    class Retriever:
        def search(self,query,k):
            return [generic] if 'type 1' in query else [second]
    class Reranker:
        def rerank(self,query,passages):return passages
    result=comparison_retrieval_gate(Retriever(),
        'Compare type 1 diabetes with type 2 diabetes.',cfg,
        ('type 1 diabetes','type 2 diabetes'),redirect=False,reranker=Reranker())
    assert not result.passed
    assert result.topic_source_count['type 1 diabetes']==0
    assert result.topic_source_count['type 2 diabetes']==1
