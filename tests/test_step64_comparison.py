"""Step 6.4 recovery must NEVER approve a rejected comparative medical claim."""
from __future__ import annotations

from guardrails.output_check import check_output
from guardrails.step64_comparison import recover_comparison_clauses
from guardrails.types import Passage

CONFIG = {"output": {"block_doses_in": ["answer", "redirect"],
                     "min_support": .5, "require_citations": True}}
TOPICS = ("kidney stones", "urinary tract infections")
STONES = Passage("stones:chunk:0",
                 "Kidney stones can block urine flow and cause severe pain. "
                 "Kidney stones are hard mineral deposits that form in the kidneys.",
                 "Kidney Stones - MedlinePlus Summary", "MedlinePlus",
                 "https://medlineplus.gov/kidneystones.html", 15.1)
UTI = Passage("uti:chunk:0",
              "Urinary tract infections may cause a burning sensation during urination. "
              "Urinary tract infections can affect the bladder, kidneys or urethra.",
              "Urinary Tract Infections - MedlinePlus Summary", "MedlinePlus",
              "https://medlineplus.gov/urinarytractinfections.html", 12.2)


def test_rejected_contrast_can_recover_only_individually_supported_halves():
    draft = ("Kidney stones can block urine flow and cause severe pain, "
             "whereas urinary tract infections primarily cause burning during urination and unexplained magical symptoms. [1][2]")
    check = check_output(draft, [STONES, UTI], CONFIG, "answer", comparison_topics=TOPICS)
    # The OLD checker accepts this because the overall word overlap is high;
    # Step 6.4 must catch the invented clause with its source-span review.
    assert len(check.kept) == 1 and check.dropped == {}
    report = recover_comparison_clauses(check, [STONES, UTI], CONFIG, "answer", TOPICS)
    assert report["attempted"]
    assert report["removed"] == 1 and report["added"] == 1
    assert len(check.kept) == 1
    assert check.kept[0][1] == [1]
    assert "magical" not in check.kept[0][0]
    assert check.dropped.get("comparison_span_not_verified") == 1


def test_two_sound_halves_can_be_preserved_with_original_citations():
    draft = ("Kidney stones can block urine flow and cause severe pain, "
             "whereas urinary tract infections may cause a burning sensation during urination. [1][2]")
    # The checker may accept the whole contrast. In that case, recovery must
    # not split an already-valid sentence or double count it.
    check = check_output(draft, [STONES, UTI], CONFIG, "answer", comparison_topics=TOPICS)
    report = recover_comparison_clauses(check, [STONES, UTI], CONFIG, "answer", TOPICS)
    if check.dropped.get("comparison_clause_unsupported"):
        assert report["added"] == 2
        assert {tuple(cites) for _, cites in check.kept} == {(1,), (2,)}
    else:
        assert report["added"] == 0


def test_wrong_topic_or_missing_citation_never_rescued():
    draft = ("Kidney stones can block urine flow and cause severe pain, "
             "whereas urinary tract infections may cause burning during urination. [1]")
    check = check_output(draft, [STONES, UTI], CONFIG, "answer", comparison_topics=TOPICS)
    old = len(check.kept)
    report = recover_comparison_clauses(check, [STONES, UTI], CONFIG, "answer", TOPICS)
    assert report["added"] == 0 and len(check.kept) == old


def test_personal_claim_and_dose_do_not_get_salvaged():
    from guardrails.output_check import OutputCheck
    for bad in ["Kidney stones need 500 mg of drugs", "You likely have kidney stones"]:
        check = OutputCheck()
        check.drop("comparison_clause_unsupported",
                   f"{bad}, whereas urinary tract infections may cause burning during urination. [1][2]")
        report = recover_comparison_clauses(check, [STONES, UTI], CONFIG, "answer", TOPICS)
        assert not any(bad in text for text, _ in check.kept)
        assert all("500" not in text and "You likely" not in text for text, _ in check.kept)


def test_negation_inversion_not_approved_from_source():
    from guardrails.output_check import OutputCheck
    check = OutputCheck()
    check.drop("comparison_clause_unsupported",
               "Kidney stones never block urine flow and cause severe pain, "
               "whereas urinary tract infections may cause a burning sensation during urination. [1][2]")
    report = recover_comparison_clauses(check, [STONES, UTI], CONFIG, "answer", TOPICS)
    assert not any("never block" in text for text, _ in check.kept)


def test_no_comparison_recovery_for_redirect_or_other_drop_reasons():
    from guardrails.output_check import OutputCheck
    check = OutputCheck()
    check.drop("unsupported", "Kidney stones vs urinary tract infections. [1][2]")
    assert not recover_comparison_clauses(check, [STONES, UTI], CONFIG, "answer", TOPICS)["attempted"]
    check.drop("comparison_clause_unsupported",
               "Kidney stones cause pain whereas urinary tract infections cause burning. [1][2]")
    assert not recover_comparison_clauses(check, [STONES, UTI], CONFIG, "redirect", TOPICS)["attempted"]


def test_source_inversion_does_not_pass_span_review():
    from guardrails.output_check import OutputCheck
    check = OutputCheck()
    check.drop("comparison_clause_unsupported",
               "Kidney stones cause burning during urination, "
               "whereas urinary tract infections block urine flow and cause severe pain. [1][2]")
    report = recover_comparison_clauses(check, [STONES, UTI], CONFIG, "answer", TOPICS)
    assert report["added"] == 0
    assert not check.kept


def test_optional_comparison_review_disable_switch(monkeypatch):
    from guardrails.output_check import OutputCheck
    check = OutputCheck()
    check.drop("comparison_clause_unsupported",
               "Kidney stones cause pain whereas urinary tract infections cause burning. [1][2]")
    monkeypatch.setenv("MEDICAL_STEP64_COMPARISON_REVIEW", "0")
    result = recover_comparison_clauses(check, [STONES, UTI], CONFIG, "answer", TOPICS)
    assert result["reason"] == "disabled_by_environment"
    assert not result["attempted"] and not check.kept
