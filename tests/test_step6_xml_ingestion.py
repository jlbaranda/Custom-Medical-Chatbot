from __future__ import annotations

import json
import urllib.request
from pathlib import Path

import pytest

from ingestion.discovery.medlineplus.all_topics import all_english_topics
from ingestion.discovery.medlineplus.feed import find_latest_xml, download_feed, resolve_xml
from ingestion.pipeline.step6 import run_step6


SAMPLE_XML = '''<?xml version="1.0" encoding="utf-8"?>
<health-topics total="4">
 <health-topic title="Kidney Stones" language="English" id="1" url="https://medlineplus.gov/kidneystones.html">
  <also-called>Renal Calculi</also-called>
  <full-summary><p>Kidney stones are hard deposits that may form in the kidneys. Kidney stones can cause severe pain and nausea. Some stones pass through the urinary tract.</p></full-summary>
  <site title="Kidney Stones" url="https://www.niddk.nih.gov/health-information/urologic-diseases/kidney-stones" />
  <site title="Untrusted Source" url="https://example.com/kidney-stones" />
 </health-topic>
 <health-topic title="Piedras en los riñones" language="Spanish" id="2" url="https://medlineplus.gov/spanish/kidneystones.html">
  <full-summary><p>Información en español.</p></full-summary>
 </health-topic>
 <health-topic title="Stroke" language="English" id="3" url="https://medlineplus.gov/stroke.html">
  <full-summary><p>A stroke is a medical emergency that interrupts blood flow to brain tissue. Symptoms of stroke may include weakness, numbness, and trouble speaking.</p></full-summary>
  <site title="Stroke prevention" url="https://www.cdc.gov/stroke/prevention.html" />
 </health-topic>
 <health-topic title="No Summary" language="English" id="4" url="https://medlineplus.gov/nosummary.html">
 </health-topic>
</health-topics>'''


def sample_xml(tmp_path: Path) -> Path:
    path = tmp_path / "sample.xml"
    path.write_text(SAMPLE_XML, encoding="utf-8")
    return path


def test_latest_xml_uses_newest_official_uncompressed_url():
    html = '''<a href="/xml/mplus_topics_2026-11-25.xml">old</a>
    <a href="https://attacker.test/xml/mplus_topics_2099-01-01.xml">fake</a>
    <a href="/xml/mplus_topics_compressed_2026-11-30.zip">zip</a>
    <a href="/xml/mplus_topics_2026-11-27.xml">newest</a>'''
    assert find_latest_xml(html).endswith("mplus_topics_2026-11-27.xml")


def test_latest_xml_fails_closed_when_missing():
    with pytest.raises(ValueError, match="No dated MedlinePlus"):
        find_latest_xml('<a href="https://bad.example/topics.xml">Bad</a>')


def test_reject_untrusted_feed_url_without_network(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **k: pytest.fail("network used"))
    with pytest.raises(ValueError, match="official"):
        download_feed("https://example.com/evil.xml", tmp_path / "file.xml")


def test_local_existing_xml_skips_network(tmp_path: Path, monkeypatch):
    file = sample_xml(tmp_path)
    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **k: pytest.fail("network used"))
    found, label = resolve_xml(xml_url=None, xml_path=file, raw_dir=tmp_path, refresh=False)
    assert found == file and label == "local_existing_xml"


def test_bad_local_xml_rejected(tmp_path: Path):
    file = tmp_path / "broken.xml"
    file.write_text("<bad/>", encoding="utf-8")
    with pytest.raises(ValueError, match="not a MedlinePlus"):
        resolve_xml(xml_url=None, xml_path=file, raw_dir=tmp_path, refresh=False)


def test_all_english_topics_not_limited_to_original_ten(tmp_path: Path):
    topics = all_english_topics(sample_xml(tmp_path))
    assert [t["title"] for t in topics] == ["Kidney Stones", "Stroke"]
    assert topics[0]["also_called"] == ["Renal Calculi"]
    assert len(topics[0]["source_candidates"]) == 1
    assert topics[0]["excluded_candidates"][0]["reason"] == "domain_not_allowlisted"


def test_selected_and_limit_still_work(tmp_path: Path):
    path = sample_xml(tmp_path)
    assert [t["title"] for t in all_english_topics(path, selected=["Stroke"])] == ["Stroke"]
    assert len(all_english_topics(path, limit=1)) == 1
    with pytest.raises(ValueError, match="Selected topics missing"):
        all_english_topics(path, selected=["Unlisted topic"])


def test_full_pipeline_builds_citable_chunks_and_manifest_without_external_requests(tmp_path: Path, monkeypatch):
    xml = sample_xml(tmp_path)
    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **k: pytest.fail("should not fetch"))
    paths = {"discovery_dir": tmp_path / "discovery", "documents_root": tmp_path / "docs",
             "chunks_path": tmp_path / "chunks/chunks.jsonl", "logs_dir": tmp_path / "logs"}
    result = run_step6(xml_path=xml, **paths)
    assert result["selected_english_topics"] == 2
    assert result["topic_summaries_written"] == 2
    assert result["linked_pages_attempted"] == 0
    assert result["trusted_link_candidates"] == 2
    assert result["documents"] == 2 and result["chunks"] >= 2
    catalog = json.loads((paths["discovery_dir"] / "topic_catalog.json").read_text())
    assert any(t["title"] == "Kidney Stones" and "Renal Calculi" in t["aliases"] for t in catalog)
    lines = [json.loads(line) for line in paths["chunks_path"].read_text().splitlines()]
    assert {p["source_url"] for p in lines} == {
        "https://medlineplus.gov/kidneystones.html", "https://medlineplus.gov/stroke.html"}
    assert all(p["publisher"] == "MedlinePlus / National Library of Medicine" for p in lines)
    assert all(p["trust_tier"] == "tier_1" for p in lines)


def test_pipeline_preserves_existing_external_documents_by_default(tmp_path: Path):
    xml = sample_xml(tmp_path)
    docs = tmp_path / "docs"
    (docs / "nih").mkdir(parents=True)
    old = {"document_id": "existing-nih", "text": "Trusted article about medical kidney stones and symptoms.",
           "source_url": "https://www.niddk.nih.gov/existing", "source_group": "nih",
           "publisher": "NIDDK", "title": "Kidney stones (NIH)"}
    (docs / "nih/existing.json").write_text(json.dumps(old), encoding="utf-8")
    result = run_step6(xml_path=xml, documents_root=docs, discovery_dir=tmp_path / "discovery",
                       chunks_path=tmp_path / "chunks.jsonl", logs_dir=tmp_path / "logs")
    assert result["documents"] == 3
    assert (docs / "nih/existing.json").exists()


def test_invalid_xml_cannot_delete_old_generated_documents(tmp_path: Path):
    xml = tmp_path / "bad.xml"
    xml.write_text("<bad>", encoding="utf-8")
    docs = tmp_path / "docs"
    docs.mkdir()
    important = docs / "important.json"
    important.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError):
        run_step6(xml_path=xml, documents_root=docs, discovery_dir=tmp_path / "discovery",
                  chunks_path=tmp_path / "chunks.jsonl", logs_dir=tmp_path / "logs", clean_generated=True)
    assert important.exists()


def test_xml_download_is_atomic_and_rejects_truncated_feed(tmp_path: Path, monkeypatch):
    url = "https://medlineplus.gov/xml/mplus_topics_2026-11-27.xml"
    destination = tmp_path / "download.xml"

    class FakeResponse:
        def __init__(self, payload):
            self.payload = payload
            self.done = False
        def __enter__(self): return self
        def __exit__(self, *args): return False
        def geturl(self): return url
        def read(self, size):
            if self.done: return b""
            self.done = True
            return self.payload

    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **k: FakeResponse(SAMPLE_XML.encode()[:-30]))
    with pytest.raises(ValueError, match="truncated"):
        download_feed(url, destination)
    assert not destination.exists()
    assert not list(tmp_path.glob("*.part"))

    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **k: FakeResponse(SAMPLE_XML.encode()))
    assert download_feed(url, destination) == destination
    assert destination.read_text(encoding="utf-8") == SAMPLE_XML


def test_candidate_choice_spreads_links_across_topics_and_prioritizes_educational_content():
    from ingestion.pipeline.step6 import choose_linked_candidates
    candidates = [
        {"url": "https://cdc.gov/acne/organization", "parent_topics": ["Acne"], "categories": ["Organizations"]},
        {"url": "https://cdc.gov/acne/symptoms", "parent_topics": ["Acne"], "categories": ["Symptoms"]},
        {"url": "https://cdc.gov/asthma/diagnosis", "parent_topics": ["Asthma"], "categories": ["Diagnosis and Tests"]},
        {"url": "https://cdc.gov/kidney-stones/overview", "parent_topics": ["Kidney Stones"], "categories": ["Start Here"]},
    ]
    chosen = choose_linked_candidates(candidates, 3, ("Asthma",))
    assert len(chosen) == 3
    assert chosen[0]["parent_topics"] == ["Asthma"]
    assert {p["parent_topics"][0] for p in chosen} == {"Acne", "Asthma", "Kidney Stones"}
    assert next(p for p in chosen if p["parent_topics"] == ["Acne"])["url"].endswith("/symptoms")
