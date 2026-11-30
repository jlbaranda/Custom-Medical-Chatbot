"""Step 6.4 applies atomically to known Step 6.3 code; no network or Git."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import shutil
import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/apply_step64.py"
spec = importlib.util.spec_from_file_location("step64_test_installer", SCRIPT)
installer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(installer)

PIPELINE = '''from .output_check import check_output, render
from .answer_quality import retry_incomplete_diagnosis, support_audit
from .types import Action
class Demo:
    def f(self, gate, decision, trace, check, output_debug, comparison_topics):
        active_passages = gate.passages
        # Step 6.2: do not mistake a short/partly rejected diagnostic answer
        # for a complete answer when more validated source evidence may exist.
        if False:
            pass
        # Step 6: a failed model draft is not the same as absent trusted evidence.
        return check
    def g(self, gate):
        comparison_topics = getattr(gate, "topics", None)
'''


def stage(tmp_path):
    for folder in ("guardrails", "tests", "scripts"):
        (tmp_path / folder).mkdir()
    # The older Step 6.3 ZIP and test fixtures are present in this fixture suite.
    # Use the original pre-Step-6.4 file restored from the real backup.
    baseline_quality = ROOT / "guardrails/step63_quality.py.before_step64.bak"
    baseline_answer = ROOT / "guardrails/answer_quality.py.before_step64.bak"
    if not baseline_quality.is_file() or not baseline_answer.is_file():
        pytest.skip("Step 6.3 pre-update backups unavailable in isolated fixture")
    shutil.copy2(baseline_quality, tmp_path / "guardrails/step63_quality.py")
    shutil.copy2(baseline_answer, tmp_path / "guardrails/answer_quality.py")
    (tmp_path / "guardrails/pipeline.py").write_text(PIPELINE, encoding="utf-8")
    for name in ("step64_diagnosis.py", "step64_comparison.py"):
        shutil.copy2(ROOT / "guardrails" / name, tmp_path / "guardrails" / name)
    for name in ("test_step62_answer_quality.py", "test_step63_evidence_quality.py"):
        backup = ROOT / "tests" / (name + installer.BACKUP)
        if backup.is_file():
            shutil.copy2(backup, tmp_path / "tests" / name)
        else:
            pytest.skip(f"pre-6.4 test fixture unavailable: {name}")
    return tmp_path


def test_preview_and_backups_and_idempotence(tmp_path):
    root = stage(tmp_path)
    before = {p.relative_to(root): p.read_bytes() for p, _, _ in installer.prepare(root)}
    messages = installer.apply(root, dry_run=True)
    assert len(messages) == 5 and all("would update" in x for x in messages)
    assert all((root / rel).read_bytes() == data for rel, data in before.items())
    installer.apply(root, dry_run=False)
    for rel, bytes_before in before.items():
        path = root / rel
        assert path.read_bytes() != bytes_before
        assert path.with_name(path.name + installer.BACKUP).read_bytes() == bytes_before
    updated = {p.relative_to(root): p.read_bytes() for p, _, _ in installer.prepare(root)}
    assert all("already updated" in x for x in installer.apply(root, dry_run=False))
    assert {p.relative_to(root): p.read_bytes() for p, _, _ in installer.prepare(root)} == updated


def test_modified_source_fails_before_writing_anything(tmp_path):
    root = stage(tmp_path)
    target = root / "guardrails/step63_quality.py"
    target.write_text(target.read_text() + "\n# personal edits\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="differs from the known version"):
        installer.apply(root, dry_run=False)
    assert not list(root.rglob("*.before_step64.bak"))


def test_preexisting_backup_prevents_partial_install(tmp_path):
    root = stage(tmp_path)
    marker = root / "tests/test_step63_evidence_quality.py.before_step64.bak"
    marker.write_text("previous backup", encoding="utf-8")
    with pytest.raises(RuntimeError, match="Backup already exists"):
        installer.apply(root, dry_run=False)
    assert (root / "guardrails/step63_quality.py").read_bytes() == (
        ROOT / "guardrails/step63_quality.py.before_step64.bak").read_bytes()


def test_missing_new_module_blocks_all_writes(tmp_path):
    root = stage(tmp_path)
    (root / "guardrails/step64_comparison.py").unlink()
    with pytest.raises(RuntimeError, match="Missing new Step 6.4 module"):
        installer.apply(root, dry_run=False)
    assert not list(root.rglob("*.before_step64.bak"))


def test_pipeline_missing_previous_quality_integration_rejected(tmp_path):
    root = stage(tmp_path)
    (root / "guardrails/pipeline.py").write_text("# no Step 6.2 here\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="Step 6.2 answer-quality"):
        installer.apply(root, dry_run=False)
    assert not list(root.rglob("*.before_step64.bak"))


def test_comparison_recovery_injected_before_output_render(tmp_path):
    root = stage(tmp_path)
    installer.apply(root, dry_run=False)
    updated = (root / "guardrails/pipeline.py").read_text()
    assert "recover_comparison_clauses(" in updated
    assert updated.index("# Step 6.4: a rejected") < updated.index("# Step 6: a failed")
