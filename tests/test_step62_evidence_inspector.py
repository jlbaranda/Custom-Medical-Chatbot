from __future__ import annotations

import importlib.util
import json
from pathlib import Path

from pytest import raises

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/inspect_medical_evidence.py"


def tool():
    spec = importlib.util.spec_from_file_location("inspect_step62", SCRIPT)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_finds_only_titled_topic_chunks_with_test_terms(tmp_path):
    rows = [
        {"chunk_id": "c1", "title": "Stroke diagnosis", "text": "A CT scan can show brain bleeding.",
         "source_url": "https://nih.gov/stroke"},
        {"chunk_id": "c2", "title": "Gout overview", "text": "CT scanning for gout.",
         "source_url": "https://nih.gov/gout"},
        {"chunk_id": "c3", "title": "Stroke overview", "text": "Stroke is a medical emergency."},
    ]
    path = tmp_path / "metadata.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    got = tool().matching_chunks(path, "stroke", ["CT", "MRI"], limit=10)
    assert [r["chunk_id"] for r in got] == ["c1"]
    assert got[0]["matched_terms"] == ["CT"]


def test_requires_index_and_explicit_topic(tmp_path):
    with raises(FileNotFoundError):
        tool().matching_chunks(tmp_path / "missing.jsonl", "stroke", ["CT"])
    with raises(ValueError):
        tool().matching_chunks(tmp_path / "missing.jsonl", "", ["CT"])
    with raises(ValueError):
        tool().matching_chunks(tmp_path / "missing.jsonl", "stroke", ["CT"], 0)
