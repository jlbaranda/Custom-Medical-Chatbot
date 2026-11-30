"""Step 5 installation must be reversible, idempotent, and preserve cloud code."""
from pathlib import Path

import pytest

from scripts.apply_step5 import (ASK_OLD, ASK_NEW, COMPARISON_OLD,
                                 COMPARISON_NEW, PIPELINE_OLD, PIPELINE_NEW,
                                 RETRIEVAL_OLD, RETRIEVAL_NEW, apply, prepare)


def fixture_repo(tmp_path):
    root = tmp_path / "repo"
    for d in ("guardrails", "retrieval", "scripts"):
        (root / d).mkdir(parents=True)
    (root / "guardrails" / "fast_reranker.py").write_text("# placeholder")
    (root / "retrieval" / "fast_pubmedbert.py").write_text("# placeholder")
    (root / "guardrails" / "retrieval.py").write_text(
        "# baseline\n" + RETRIEVAL_OLD + "\ndef retrieval_gate(query):\n    pass\n")
    (root / "guardrails" / "comparison.py").write_text(
        "# baseline\n" + COMPARISON_OLD + "    topic_passages = []\n")
    (root / "guardrails" / "pipeline.py").write_text(
        'from .retrieval import BM25Retriever, CrossEncoderReranker, Retriever, retrieval_gate\n'
        + "# Cloud Step 4.2 preserved\n" + PIPELINE_OLD + "\n")
    (root / "scripts" / "ask.py").write_text(
        "# --provider groq\n" + ASK_OLD + "\n")
    (root / "guardrails" / "cloud_generation.py").write_text("# Step 4.2 structured generation\n")
    return root


def test_preview_does_not_write(tmp_path):
    root = fixture_repo(tmp_path)
    assert len(prepare(root)) == 4
    assert apply(root, write=False) == 4
    assert ASK_OLD in (root / "scripts" / "ask.py").read_text()
    assert not list(root.rglob("*.bak"))


def test_apply_creates_backups_preserves_cloud_and_is_idempotent(tmp_path):
    root = fixture_repo(tmp_path)
    assert apply(root, write=True) == 4
    assert RETRIEVAL_NEW in (root / "guardrails" / "retrieval.py").read_text()
    assert COMPARISON_NEW in (root / "guardrails" / "comparison.py").read_text()
    assert PIPELINE_NEW in (root / "guardrails" / "pipeline.py").read_text()
    assert ASK_NEW in (root / "scripts" / "ask.py").read_text()
    assert "--provider groq" in (root / "scripts" / "ask.py").read_text()
    assert "Step 4.2" in (root / "guardrails" / "cloud_generation.py").read_text()
    for rel in ("guardrails/retrieval.py", "guardrails/comparison.py",
                "guardrails/pipeline.py", "scripts/ask.py"):
        path = root / rel
        backup = path.with_name(path.name + ".before_step5.bak")
        assert backup.exists()
        original = backup.read_text()
        assert "# baseline" in original or "# --provider groq" in original or "Step 4.2" in original
    assert apply(root, write=True) == 0


def test_incompatible_file_prevents_all_writes(tmp_path):
    root = fixture_repo(tmp_path)
    (root / "guardrails" / "comparison.py").write_text("# user custom code not recognized")
    with pytest.raises(RuntimeError, match="comparison.py"):
        apply(root, write=True)
    assert ASK_OLD in (root / "scripts" / "ask.py").read_text()
    assert not list(root.rglob("*.bak"))


def test_missing_new_modules_prevents_writes(tmp_path):
    root = fixture_repo(tmp_path)
    (root / "guardrails" / "fast_reranker.py").unlink()
    with pytest.raises(RuntimeError, match="Missing new Step 5 module"):
        apply(root, write=True)
    assert ASK_OLD in (root / "scripts" / "ask.py").read_text()
