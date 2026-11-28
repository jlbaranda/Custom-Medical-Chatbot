"""Step 4: comparison citation checks, ordinary-safety behavior, and source coverage.

Uses in-memory passages; never calls external models or downloads medical data.
"""
from guardrails.output_check import check_output, render
from guardrails.source_alignment import (
    comparison_citation_error, comparison_clause_support_error, comparison_source_guide,
    has_supported_claim_for_each_topic, mentioned_topics,
)
from guardrails.types import Passage

TOPICS = ("asthma", "pneumonia")
DOCS = [
    Passage("asthma1", "Asthma is a chronic condition. Asthma causes narrowed airways and wheezing. "
            "Asthma symptoms may include coughing and shortness of breath.",
            "Asthma What Is Asthma?", "NIH", "https://example.org/asthma", 15.5),
    Passage("asthma2", "Asthma is a chronic lung disease that affects airways.",
            "About Asthma", "CDC", "https://example.org/asthma2", 15.0),
    Passage("pneumonia1", "Pneumonia is an infection of the lung air sacs. "
            "Pneumonia may cause fever, chills and a cough.",
            "Pneumonia What Is Pneumonia?", "NIH", "https://example.org/pneumonia", 15.8),
    Passage("pneumonia2", "Pneumonia is a lung infection caused by germs.",
            "Pneumonia - MedlinePlus Summary", "NLM", "https://example.org/pneumonia2", 15.2),
]
CFG = {'output': {'require_citations': True, 'min_support': 0.5,
                  'block_doses_in': ['answer', 'redirect']}}


def checked(text, topics=TOPICS):
    return check_output(text, DOCS, CFG, 'answer', comparison_topics=topics)


def test_ordinary_asthma_and_pneumonia_sentences_with_right_citations_survive():
    result = checked('Asthma is a chronic condition. [1]\n\nPneumonia is an infection of the lung air sacs. [3]')
    assert len(result.kept) == 2 and not result.dropped
    assert has_supported_claim_for_each_topic(result.kept, DOCS, TOPICS)
    body, sources = render(result, DOCS)
    assert 'Asthma is a chronic condition.' in body
    assert 'Pneumonia is an infection' in body
    assert len(sources) == 2


def test_pneumonia_statement_citing_only_asthma_is_dropped():
    result = checked('Pneumonia is an infection of the lung air sacs. [1]')
    assert result.dropped == {'wrong_topic_citation': 1}


def test_asthma_statement_citing_only_pneumonia_is_dropped():
    result = checked('Asthma is a chronic condition. [3]')
    assert result.dropped == {'wrong_topic_citation': 1}


def test_same_topic_with_extra_opposite_topic_citation_is_dropped():
    result = checked('Asthma is a chronic condition. [1][3]')
    assert result.dropped == {'wrong_topic_citation': 1}


def test_mixed_claim_requires_a_citation_from_each_condition():
    text = ('Asthma is a chronic condition, while pneumonia is an infection '
            'of the lung air sacs. [1]')
    result = checked(text)
    assert result.dropped == {'comparison_needs_both_topics': 1}


def test_mixed_claim_with_sources_for_both_conditions_is_accepted():
    text = ('Asthma is a chronic condition, while pneumonia is an infection '
            'of the lung air sacs. [1][3]')
    result = checked(text)
    assert not result.dropped
    assert has_supported_claim_for_each_topic(result.kept, DOCS, TOPICS)


def test_ambiguous_contrast_without_named_topics_is_dropped():
    assert comparison_citation_error('In contrast, the disease has other symptoms.', [1], DOCS, TOPICS) == \
        'ambiguous_comparison_claim'


def test_no_one_sided_final_comparison_even_when_one_sentence_valid():
    out = checked('Asthma is a chronic condition. [1]\nPneumonia is an infection of the lung air sacs. [1]')
    assert len(out.kept) == 1
    assert not has_supported_claim_for_each_topic(out.kept, DOCS, TOPICS)


def test_out_of_range_citation_cannot_be_mixed_with_real_one():
    out = checked('Asthma is a chronic condition. [1][99]')
    assert out.dropped == {'bad_citation': 1}


def test_citation_required_and_dose_safety_still_applies():
    no_cite = checked('Asthma is a chronic condition.')
    assert no_cite.dropped == {'uncited': 1}
    medicine = DOCS + [Passage('drug', 'Pneumonia patients receive 500 mg of a drug.',
                              'Pneumonia treatment', 'NIH', 'url-drug', 12.0)]
    out = check_output('Pneumonia patients receive 500 mg of a drug. [5]', medicine,
                       CFG, 'answer', comparison_topics=TOPICS)
    assert out.dropped == {'dose': 1}


def test_comparison_rules_only_when_comparison_topics_present():
    text = 'Asthma is a chronic condition. [3]'
    normal = check_output(text, DOCS, CFG, 'answer')
    # Existing lexical support may reject this too; what matters is that no new
    # topic-alignment rejection is applied for a non-comparison question.
    assert 'wrong_topic_citation' not in normal.dropped


def test_source_guide_has_correct_source_numbers_for_each_topic():
    guide = comparison_source_guide(DOCS, TOPICS)
    assert '[1] = asthma' in guide
    assert '[3] = pneumonia' in guide
    assert '[1][3]' in guide


def test_topic_mentions_are_word_bounded():
    assert mentioned_topics('Asthma and pneumonia both affect breathing.', TOPICS) == set(TOPICS)
    assert mentioned_topics('The asthma-like symptoms...', TOPICS) == {'asthma'}


def test_clause_grounding_rejects_inverted_medical_claim_even_with_both_citations():
    # Global token overlap would be deceptively high because the words occur
    # in the OTHER condition's source. Check each side separately.
    sentence = ('Asthma is an infection of the lung air sacs, while '
                'pneumonia is a chronic condition.')
    assert comparison_citation_error(sentence, [1, 3], DOCS, TOPICS) is None
    assert comparison_clause_support_error(sentence, [1, 3], DOCS, TOPICS, 0.5) == \
        'comparison_clause_unsupported'
    result = checked(sentence + ' [1][3]')
    assert result.dropped == {'comparison_clause_unsupported': 1}


def test_valid_split_comparison_passes_clause_grounding():
    sentence = ('Asthma is a chronic condition, while '
                'pneumonia is an infection of the lung air sacs.')
    assert comparison_clause_support_error(sentence, [1, 3], DOCS, TOPICS, 0.5) is None


def test_in_contrast_pneumonia_sentence_can_use_only_pneumonia_citation():
    result = checked('Asthma is a chronic condition. [1]\n\n'
                     'In contrast, pneumonia is an infection of the lung air sacs. [3]')
    assert result.dropped == {}
    assert has_supported_claim_for_each_topic(result.kept, DOCS, TOPICS)
