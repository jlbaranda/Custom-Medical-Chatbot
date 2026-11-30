from __future__ import annotations

from guardrails.output_check import check_output
from guardrails.step641_comparison import complete_comparison_from_sources
from guardrails.types import Passage

CONFIG = {"retrieval": {"min_rerank_score": 9.5},
          "output": {"block_doses_in": ["answer", "redirect"],
                     "require_citations": True, "min_support": .5}}
TOPICS = ("kidney stones", "urinary tract infections")
STONES = Passage("s", "Kidney stones are hard mineral deposits in the kidneys. "
                 "Kidney stones can block urine flow and cause severe pain.",
                 "Kidney Stones - MedlinePlus Summary", "MedlinePlus",
                 "https://medlineplus.gov/kidneystones.html", 15.1)
UTI = Passage("u", "Urinary tract infections are infections of the urinary tract. "
              "Urinary tract infections may cause burning pain during urination.",
              "Urinary Tract Infections - MedlinePlus Summary", "MedlinePlus",
              "https://medlineplus.gov/urinarytractinfections.html", 12.2)


def start(passages=None):
    passages = passages or [STONES, UTI]
    draft = ("Kidney stones are hard mineral deposits in the kidneys. [1]\n\n"
             "Urinary tract infections are infections of the urinary tract. [2]")
    check = check_output(draft, passages, CONFIG, "answer", comparison_topics=TOPICS)
    assert len(check.kept) == 2, check.to_dict()
    return check, passages


def test_both_conditions_receive_separately_verified_symptoms():
    check, passages = start()
    report = complete_comparison_from_sources(check, passages, CONFIG, "answer", TOPICS)
    assert report["added"] == 2, report
    assert len(check.kept) == 4
    assert [ids for _, ids in check.kept[-2:]] == [[1], [2]]
    assert "severe pain" in check.kept[2][0]
    assert "burning pain" in check.kept[3][0]


def test_mismatched_or_misleading_publisher_text_not_promoted():
    swapped = Passage("u2", "Urinary tract infections are infections of the urinary tract. "
                      "Kidney stones may cause severe pain after blockage.",
                      UTI.title, UTI.publisher, UTI.source_url, UTI.score)
    check, passages = start([STONES, swapped])
    report = complete_comparison_from_sources(check, passages, CONFIG, "answer", TOPICS)
    assert report["added"] == 0 and len(check.kept) == 2


def test_does_not_use_untrusted_or_low_scored_medical_text():
    untrusted = Passage("u2", UTI.text, UTI.title, UTI.publisher,
                        "https://medlineplus.gov.evil.example/u", 99)
    low = Passage("u3", UTI.text, UTI.title, UTI.publisher,
                  UTI.source_url, 9.49)
    for replacement in [untrusted, low]:
        check, passages = start([STONES, replacement])
        assert complete_comparison_from_sources(check, passages, CONFIG, "answer", TOPICS)["added"] == 0


def test_no_additions_when_answer_already_comparative():
    check, passages = start()
    check.kept.append(("Kidney stones can block urine flow, whereas urinary tract infections may cause burning pain.", [1, 2]))
    check.layout.append("paragraph")
    report = complete_comparison_from_sources(check, passages, CONFIG, "answer", TOPICS)
    assert report["reason"] == "already_has_validated_contrast" and report["added"] == 0


def test_no_invention_when_no_explicit_condition_specific_source_span():
    stones = Passage("s2", "Kidney stones are hard deposits in the kidneys. "
                     "Pain in the side can occur.", STONES.title, STONES.publisher, STONES.source_url, STONES.score)
    uti = Passage("u2", "Urinary tract infections affect the urinary tract. "
                  "Pain with urination can occur.", UTI.title, UTI.publisher, UTI.source_url, UTI.score)
    check, passages = start([stones, uti])
    report = complete_comparison_from_sources(check, passages, CONFIG, "answer", TOPICS)
    assert report["added"] == 0


def test_never_add_personal_claim_or_dose_or_extra_condition():
    raw = Passage("s3", STONES.text + " You likely have kidney stones. "
                  "Kidney stones require 500 mg of something daily.",
                  STONES.title, STONES.publisher, STONES.source_url, STONES.score)
    check, passages = start([raw, UTI])
    report = complete_comparison_from_sources(check, passages, CONFIG, "answer", TOPICS)
    assert report["added"] == 2
    assert all("500 mg" not in s and "you likely" not in s.lower() for s, _ in check.kept)


def test_optional_completion_disable(monkeypatch):
    check, passages = start()
    monkeypatch.setenv("MEDICAL_STEP641_COMPARISON_COMPLETION", "0")
    assert complete_comparison_from_sources(check, passages, CONFIG, "answer", TOPICS)["added"] == 0
    assert len(check.kept) == 2


def test_real_medlineplus_uti_bullet_and_niddk_singular_stone_symptom():
    stones = Passage(
        "real-stones", "Kidney stones are hard, pebble-like deposits in the kidneys. "
        "A kidney stone that gets stuck can block your flow of urine, causing severe pain or bleeding.",
        STONES.title, STONES.publisher, STONES.source_url, STONES.score,
    )
    uti = Passage(
        "real-uti", "Urinary tract infections (UTIs) are the second most common type of infection "
        "in the body. You may have a UTI if you notice: Pain or burning when you urinate "
        "Fever, tiredness, or shakiness An urge to urinate often.",
        UTI.title, UTI.publisher, UTI.source_url, UTI.score,
    )
    check = check_output(
        "Kidney stones are hard, pebble-like deposits in the kidneys. [1]\\n\\n"
        "Urinary tract infections (UTIs) are the second most common type of infection in the body. [2]",
        [stones, uti], CONFIG, "answer", comparison_topics=TOPICS,
    )
    # In a real multi-line draft these are separate sentences.
    check.kept = [
        ("Kidney stones are hard, pebble-like deposits in the kidneys.", [1]),
        ("Urinary tract infections are infections of the urinary tract.", [2]),
    ]
    check.layout = ["paragraph", "paragraph"]
    report = complete_comparison_from_sources(check, [stones, uti], CONFIG, "answer", TOPICS)
    assert report["added"] == 2, report
    assert any("severe pain" in t for t, _ in check.kept)
    assert any("UTI may involve pain or burning" in t for t, _ in check.kept)
    assert {tuple(ids) for _, ids in check.kept[-2:]} == {(1,), (2,)}


def test_unanchored_bullet_cannot_be_promoted_to_uti_fact():
    uti = Passage("u4", "Urinary tract infections can affect the bladder. "
                  "Pain or burning when you urinate.",
                  UTI.title, UTI.publisher, UTI.source_url, UTI.score)
    stones = Passage("s4", STONES.text, STONES.title,
                     STONES.publisher, STONES.source_url, STONES.score)
    check, sources = start([stones, uti])
    assert complete_comparison_from_sources(check, sources, CONFIG, "answer", TOPICS)["added"] == 0
