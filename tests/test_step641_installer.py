"""Step 6.4.1 installer: preflight, atomic backups, rollback, idempotence."""
from __future__ import annotations

from pathlib import Path
import shutil

import pytest
from scripts import apply_step641

DIAGNOSIS = '''from .step63_evidence import candidate_chunks
import re

def retry_step64():
    if len(original_check.kept) >= 4 or (len(original_check.kept) >= 3 and baseline):
        report.reason = "already_detailed"
        return report
'''
QUALITY = '''from .step63_claim_review import review_claim, is_novel_claim

def _extractive_draft():
    for passage in []:
        for sentence in []:
            sentence = " ".join(sentence.split()).strip()
            if not 6 <= len(sentence.split()) <= 75:
                continue
            if not is_novel_claim(sentence, old_text):
                continue
    for sentence in []:
        if not is_novel_claim(sentence, old_text):
            continue

def retry_step63():
    """Step 6.4 bounded, evidence-first retry (no second search on local failure)."""
    pass
'''
PIPELINE = '''from .step64_comparison import recover_comparison_clauses
from .answer_quality import retry_incomplete_diagnosis

class Chat:
    def work(self):
        active_passages = gate.passages
        if not check.kept:
            pass
'''
FILES = {"guardrails/step64_diagnosis.py": DIAGNOSIS,
         "guardrails/step63_quality.py": QUALITY,
         "guardrails/pipeline.py": PIPELINE}


def project(tmp_path: Path):
    for rel, text in FILES.items():
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    source_root = Path(__file__).resolve().parents[1]
    for name in ("step641_quality.py", "step641_comparison.py"):
        dest = tmp_path / "guardrails" / name
        shutil.copy2(source_root / "guardrails" / name, dest)
    return tmp_path


def test_preview_does_not_change_or_backup_files(tmp_path):
    root = project(tmp_path)
    assert all("would update" in msg for msg in apply_step641.apply(root))
    for rel, text in FILES.items():
        assert (root / rel).read_text() == text
        assert not Path(str(root / rel) + apply_step641.BACKUP).exists()


def test_apply_backups_preserve_exact_bytes_and_repeat_is_noop(tmp_path):
    root = project(tmp_path)
    result = apply_step641.apply(root, dry_run=False)
    assert all("updated" in msg for msg in result)
    for rel, text in FILES.items():
        path = root / rel
        assert path.read_text() != text
        assert Path(str(path) + apply_step641.BACKUP).read_text() == text
    assert all("already updated" in msg for msg in apply_step641.apply(root, dry_run=False))


def test_incompatible_file_fails_before_touching_anything(tmp_path):
    root = project(tmp_path)
    (root / "guardrails/step63_quality.py").write_text("# incompatible\n")
    with pytest.raises(RuntimeError, match="install Step 6.4 first"):
        apply_step641.apply(root, dry_run=False)
    assert (root / "guardrails/step64_diagnosis.py").read_text() == DIAGNOSIS
    assert not list(root.rglob("*.before_step641.bak"))


def test_existing_backup_prevents_partial_install(tmp_path):
    root = project(tmp_path)
    backup = root / "guardrails/step64_diagnosis.py.before_step641.bak"
    backup.write_text("earlier backup")
    with pytest.raises(RuntimeError, match="Existing backup"):
        apply_step641.apply(root, dry_run=False)
    assert all((root / rel).read_text() == text for rel, text in FILES.items())


def test_rollback_removes_backups_if_write_fails(tmp_path, monkeypatch):
    root = project(tmp_path)
    original = apply_step641.os.replace
    attempts = [0]
    def failing_replace(*args):
        attempts[0] += 1
        if attempts[0] == 2:
            raise OSError("deliberate disk failure")
        return original(*args)
    monkeypatch.setattr(apply_step641.os, "replace", failing_replace)
    with pytest.raises(OSError, match="deliberate"):
        apply_step641.apply(root, dry_run=False)
    assert all((root / rel).read_text() == text for rel, text in FILES.items())
    assert not list(root.rglob("*.before_step641.bak"))


def test_rejects_partial_step641_patch(tmp_path):
    root = project(tmp_path)
    p = root / "guardrails/pipeline.py"
    p.write_text(PIPELINE + "# Step 6.4.1: polish the final medically grounded answer\n")
    # A marker-only partial patch must not be mistaken for a complete install.
    with pytest.raises(RuntimeError, match="partial Step 6.4.1 patch"):
        apply_step641.patch_pipeline(p.read_text())
    with pytest.raises(RuntimeError):
        apply_step641.patch_pipeline(PIPELINE.replace("from .step64_comparison", "from .old_comparison"))
