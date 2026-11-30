from __future__ import annotations

from guardrails.output_check import check_output
from guardrails.step641_quality import (complete_sentence, distinct_information,
                                        prepare_source_sentence, refine_answer,
                                        verify_high_impact)
from guardrails.types import Passage
from guardrails.answer_quality import retry_incomplete_diagnosis

CONFIG = {"retrieval": {"candidates": 8, "top_k": 4, "min_rerank_score": 9.5},
          "output": {"block_doses_in": ["answer", "redirect"],
                     "require_citations": True, "min_support": .5}}


def passage(text, title="Kidney stones - MedlinePlus", score=12.4):
    return Passage("s1", text, title, "MedlinePlus",
                   "https://medlineplus.gov/kidneystones.html", score)


def test_source_fragment_repaired_without_inventing_test_names():
    raw = "Diagnostic imaging of the brain, such as a CT scan or MRI."
    fixed = prepare_source_sentence(raw)
    assert fixed == "Diagnostic imaging of the brain may include a CT scan or MRI."
    assert complete_sentence(fixed) and not complete_sentence(raw)


def test_unsafe_or_unhandled_source_fragment_is_not_fabricated():
    for raw in ["Blood tests such as complete blood counts.",
                "Possible tests: CT scan, MRI.",
                "A CT scan and MRI."]:
        assert not complete_sentence(raw)
        assert prepare_source_sentence(raw) == raw


def test_a_source_test_list_not_repeated_if_ct_mri_already_explained():
    original = ("A stroke is diagnosed by performing brain imaging tests such as "
                "CT or MRI scans to identify the type and location of the stroke.")
    assert not distinct_information(
        "Diagnostic imaging of the brain may include a CT scan or MRI.", [original])
    assert distinct_information(
        "Heart tests can include an electrocardiogram (EKG) and echocardiography.", [original])
    assert distinct_information(
        "CT imaging can detect bleeding in the brain.", [original])


def test_previously_accepted_high_impact_requires_local_support():
    source = passage(
        "Making less than 1 liter of urine each day is the biggest risk factor for forming kidney stones."
    )
    claim = "Making less than 1 liter of urine each day is the biggest risk factor for forming kidney stones."
    assert verify_high_impact(claim, [source])[0]
    bad = "Making less than 1 liter of urine each day is the only risk factor for forming kidney stones."
    assert not verify_high_impact(bad, [source])[0]
    wrong_unit = "Making less than 1 milliliter of urine each day is the biggest risk factor for kidney stones."
    assert not verify_high_impact(wrong_unit, [source])[0]


def test_disjoint_source_sentences_cannot_jointly_verify_biggest_with_number():
    source = passage(
        "Kidney stones can occur when urine volume is below 1 liter per day. "
        "The biggest risk factor for kidney stones involves other metabolic factors."
    )
    claim = "Urine output under 1 liter per day is the biggest risk factor for kidney stones."
    assert not verify_high_impact(claim, [source])[0]


def test_second_most_common_requires_second_ranking_in_same_span():
    source = passage("Urinary tract infections are the most common cause of symptoms.",
                     title="Urinary Tract Infections - MedlinePlus Summary")
    assert not verify_high_impact(
        "Urinary tract infections are the second most common cause of symptoms.", [source])[0]


def test_final_check_holds_unverified_number_even_when_old_overlap_accepts():
    source = passage(
        "Kidney stones can occur when urine volume is under 1 liter per day. "
        "Kidney stones have multiple risk factors; one is the biggest risk factor."
    )
    text = "Kidney stones under 1 liter of urine per day are the biggest risk factor. [1]"
    check = check_output(text, [source], CONFIG, "answer")
    assert len(check.kept) == 1, check.to_dict()
    report = refine_answer(check, [source])
    assert report["held_high_impact"] == 1 and not check.kept
    assert check.dropped.get("numeric_or_qualifier_not_in_single_source_sentence") == 1


def test_final_check_holds_grammatical_fragment_and_duplicate_but_keeps_new_method():
    source = passage(
        "A stroke is diagnosed by performing brain imaging tests such as CT or MRI scans. "
        "Diagnostic imaging of the brain, such as a CT scan or MRI. "
        "Possible tests include an electrocardiogram (EKG) and echocardiography.",
        title="Stroke - MedlinePlus Summary",
    )
    check = check_output(
        "A stroke is diagnosed by performing brain imaging tests such as CT or MRI scans. [1]\n\n"
        "Diagnostic imaging of the brain, such as a CT scan or MRI. [1]\n\n"
        "Possible tests include an electrocardiogram (EKG) and echocardiography. [1]",
        [source], CONFIG, "answer")
    assert len(check.kept) == 3
    report = refine_answer(check, [source])
    assert report["removed_fragments"] == 1
    assert len(check.kept) == 2
    assert any("EKG" in t for t, _ in check.kept)


def test_final_check_skips_when_env_disabled(monkeypatch):
    source = passage("A person may have kidney stones.")
    check = check_output("Person can have kidney stones. [1]", [source], CONFIG, "answer")
    monkeypatch.setenv("MEDICAL_STEP641_REFINEMENT", "0")
    before = check.to_dict()
    assert not refine_answer(check, [source])["attempted"]
    assert check.to_dict() == before


def test_diagnosis_with_two_specific_claims_skips_second_rerank():
    source = passage(
        "Stroke diagnosis involves imaging scans of the brain such as CT and MRI. "
        "Stroke evaluation may also use a physical examination.",
        title="Stroke - MedlinePlus Summary")
    check = check_output(
        "Stroke diagnosis involves imaging scans of the brain such as CT and MRI. [1]\n\n"
        "Stroke evaluation may also use a physical examination. [1]", [source], CONFIG, "answer")
    assert len(check.kept) == 2
    class FailRetrieval:
        def search(self, *_): raise AssertionError("no second embedding")
    class FailRerank:
        def rerank(self, *_): raise AssertionError("no model rerank")
    report = retry_incomplete_diagnosis(
        question="How is a stroke diagnosed?", passages=[source], original_check=check,
        config=CONFIG, action="answer", retriever=FailRetrieval(),
        reranker=FailRerank(), generator=None)
    assert not report.attempted
    assert report.reason == "specific_diagnostic_methods_already_supported"
