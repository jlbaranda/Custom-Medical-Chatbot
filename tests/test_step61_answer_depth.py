"""Regression checks for richer but still source-limited answers."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from guardrails.structured_claims import structured_prompt, render_model_claims
from ingestion.pipeline.step6 import candidates_for_focus_only, run_step6
from ingestion.sources.web.html_downloader import DownloadResult


def test_depth_guidance_still_requires_evidence_and_no_padding():
    prompt = structured_prompt()
    for phrase in ("4-6", "support", "never pad", "CAUSES", "DIAGNOSIS", "SYMPTOMS",
                   "directly about the named", "Every claim needs its OWN"):
        assert phrase in prompt
    assert "do not diagnose this user" in prompt.lower() or "diagnose this user" in prompt.lower()
    assert '{"claims": []}' in prompt


def test_structured_format_still_does_not_fabricate_citations():
    from guardrails.types import Passage
    p = [Passage("kidney", "Kidney stones can form in the kidneys.", "Kidney Stones", "NLM",
                 "https://medlineplus.gov/kidneystones.html", 12)]
    answer = json.dumps({"claims": [
        {"text": "Kidney stones can form in the kidneys.", "citations": [1]},
        {"text": "Kidney stones are made from unicorn dust.", "citations": []},
    ]})
    assert render_model_claims(answer, p) == "Kidney stones can form in the kidneys. [1]"


def test_focus_only_never_includes_unrelated_conditions():
    candidates = [
        {"url": "https://www.niddk.nih.gov/kidney", "parent_topics": ["Kidney Stones"]},
        {"url": "https://www.cdc.gov/stroke", "parent_topics": ["Stroke"]},
        {"url": "https://www.cdc.gov/gout", "parent_topics": ["Gout"]},
        {"url": "https://www.niddk.nih.gov/both", "parent_topics": ["Gout", "Kidney Stones"]},
    ]
    result = candidates_for_focus_only(candidates, ("kidney stones", "stroke"))
    assert [c["url"] for c in result] == [
        "https://www.niddk.nih.gov/kidney", "https://www.cdc.gov/stroke",
        "https://www.niddk.nih.gov/both",
    ]
    assert candidates_for_focus_only(candidates, ()) == []


SAMPLE_XML = '''<?xml version="1.0" encoding="utf-8"?>
<health-topics total="3">
 <health-topic title="Kidney Stones" language="English" id="1" url="https://medlineplus.gov/kidneystones.html">
  <full-summary><p>Kidney stones are mineral deposits in the kidney. They can form in concentrated urine.</p></full-summary>
  <site title="Kidney stone causes" url="https://www.niddk.nih.gov/kidney-stones/causes" />
 </health-topic>
 <health-topic title="Stroke" language="English" id="2" url="https://medlineplus.gov/stroke.html">
  <full-summary><p>A stroke can interrupt blood flow to the brain. Stroke requires urgent medical attention.</p></full-summary>
  <site title="Stroke diagnosis" url="https://www.cdc.gov/stroke/diagnosis.html" />
 </health-topic>
 <health-topic title="Gout" language="English" id="3" url="https://medlineplus.gov/gout.html">
  <full-summary><p>Gout is an inflammatory joint disease, sometimes associated with urate crystals.</p></full-summary>
  <site title="Gout" url="https://www.niddk.nih.gov/gout" />
 </health-topic>
</health-topics>'''


def paths(tmp_path):
    xml = tmp_path / "medline.xml"
    xml.write_text(SAMPLE_XML, encoding="utf-8")
    return dict(xml_path=xml, discovery_dir=tmp_path / "discovery",
                documents_root=tmp_path / "documents",
                chunks_path=tmp_path / "chunks/chunks.jsonl", logs_dir=tmp_path / "logs")


def test_focus_only_requires_explicit_opt_in(tmp_path):
    with pytest.raises(ValueError, match="requires"):
        run_step6(**paths(tmp_path), focus_only=True)
    with pytest.raises(ValueError, match="requires"):
        run_step6(**paths(tmp_path), focus_only=True, download_linked=True)


def test_unknown_focus_does_not_replace_existing_corpus(tmp_path):
    kwargs = paths(tmp_path)
    kwargs["chunks_path"].parent.mkdir(parents=True)
    kwargs["chunks_path"].write_text("original bytes", encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown"):
        run_step6(**kwargs, download_linked=True, focus_only=True,
                  focus_topics=("Missing Topic",), clean_generated=True)
    assert kwargs["chunks_path"].read_text(encoding="utf-8") == "original bytes"


def test_full_topic_summaries_and_only_focused_linked_pages(tmp_path, monkeypatch):
    import ingestion.pipeline.step6 as step6
    requested = []
    def fake_download(candidates, documents_root):
        requested.extend(candidates)
        return [DownloadResult("skipped", c["url"], "offline test") for c in candidates]
    monkeypatch.setattr(step6, "download_source_candidates", fake_download)
    kwargs = paths(tmp_path)
    result = run_step6(**kwargs, download_linked=True, focus_only=True,
                       focus_topics=("Kidney Stones",), max_linked_pages=10)
    assert len(requested) == 1
    assert "kidney-stones" in requested[0]["url"]
    assert result["selected_english_topics"] == 3
    assert result["topic_summaries_written"] == 3
    assert result["linked_pages_attempted"] == 1
    # Even with targeted downloads, retain ALL other topic summaries in the corpus.
    documents = list((tmp_path / "documents/medlineplus").glob("*.json"))
    assert len(documents) == 3


def test_focus_only_pages_bounded(tmp_path, monkeypatch):
    import ingestion.pipeline.step6 as step6
    requested = []
    def fake_download(candidates, documents_root):
        requested.extend(candidates)
        return []
    monkeypatch.setattr(step6, "download_source_candidates", fake_download)
    kwargs = paths(tmp_path)
    run_step6(**kwargs, download_linked=True, focus_only=True,
              focus_topics=("Kidney Stones", "Stroke"), max_linked_pages=1)
    assert len(requested) == 1
    assert all(c["parent_topics"][0] in {"Kidney Stones", "Stroke"} for c in requested)
