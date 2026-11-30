from __future__ import annotations

import json

from guardrails.evidence_recovery import extract_supported_candidates
from guardrails.topic_catalog import find_named_topics, topic_aliases
from guardrails.types import Passage
from guardrails.comparison import TOPIC_ALIASES
from guardrails.output_check import check_output


def passage(title, text):
    return Passage(title, text, title, "MedlinePlus", "https://medlineplus.gov/" + title.lower() + ".html", 16)


def config():
    return {"output": {"require_citations": True, "min_support": 0.5,
                       "block_doses_in": ["answer"]}}


def test_extracted_claims_are_directly_cited_and_pass_normal_validation():
    src = passage("Asthma", "Asthma attacks can be triggered by cold air and physical exercise. "
                  "These triggers can cause inflammation in the airways.")
    result = extract_supported_candidates("What causes asthma attacks?", [src])
    assert "[1]" in result
    checked = check_output(result, [src], config(), "answer")
    assert checked.kept
    assert not checked.dropped


def test_recovery_does_not_make_up_an_answer_for_irrelevant_evidence():
    src = passage("Asthma", "Asthma is a chronic condition involving inflammation of the airways.")
    assert extract_supported_candidates("How is asthma diagnosed?", [src]) == ""


def test_recovery_never_creates_unverified_dose():
    src = passage("Anemia", "Iron supplement for anemia 500 mg is given three times daily.")
    draft = extract_supported_candidates("What causes anemia?", [src])
    # Either no candidate or it is rejected by the untouched Step 4 dose check.
    if draft:
        checked = check_output(draft, [src], config(), "answer")
        assert checked.dropped.get("dose")
        assert not checked.kept


def test_broad_topic_catalog_supports_new_medlineplus_conditions(tmp_path, monkeypatch):
    import guardrails.topic_catalog as cat
    path = tmp_path / "topic_catalog.json"
    path.write_text(json.dumps([
        {"title": "Kidney Stones", "aliases": ["Renal Calculi"]},
        {"title": "Stroke", "aliases": []},
        {"title": "Asthma in Children", "aliases": []},
    ]), encoding="utf-8")
    monkeypatch.setattr(cat, "CATALOG_PATH", path)
    cat._load_catalog.cache_clear()
    assert find_named_topics("Compare renal calculi versus stroke", TOPIC_ALIASES) == ("kidney stones", "stroke")
    assert find_named_topics("Compare asthma in children vs stroke", TOPIC_ALIASES) == ("asthma in children", "stroke")
    assert find_named_topics("What causes renal calculi?", TOPIC_ALIASES) is None
    assert topic_aliases("kidney stones", TOPIC_ALIASES) == ("kidney stones", "renal calculi")
    cat._load_catalog.cache_clear()
