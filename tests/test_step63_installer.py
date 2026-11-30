"""Step 6.3 installer is previewable, atomic, backed up and idempotent."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import shutil
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/apply_step63.py"
MODULES = ["step63_quality.py", "step63_evidence.py", "step63_claim_review.py", "step63_general_recovery.py"]

spec = importlib.util.spec_from_file_location("step63_installer_test", SCRIPT)
installer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(installer)

BASE = '''"""Step 6.2: conservative, diagnosis-aware evidence expansion and answer retry."""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any
class Passage: pass
class OutputCheck: pass
@dataclass
class QualityRetry:
    method: str = "none"
    def to_debug(self) -> dict:
        return {
            "method": self.method,
        }
def retry_incomplete_diagnosis(*, question: str, passages: list[Passage],
                                original_check: OutputCheck, config: dict,
                                action: str, retriever: Any, reranker: Any,
                                generator: Any) -> QualityRetry:
    report = QualityRetry()
    return report
'''


def stage(tmp_path):
    (tmp_path / "guardrails").mkdir()
    for name in MODULES:
        shutil.copy2(SCRIPT.parents[1] / "guardrails" / name,
                     tmp_path / "guardrails" / name)
    target = tmp_path / installer.TARGET
    target.write_text(BASE, encoding="utf-8")
    return target


def test_preview_does_not_change_existing_file(tmp_path):
    target = stage(tmp_path)
    assert installer.apply(tmp_path, dry_run=True)
    assert target.read_text(encoding="utf-8") == BASE
    assert not target.with_name(target.name + installer.BACKUP).exists()


def test_backup_modify_and_reinstall_is_idempotent(tmp_path):
    target = stage(tmp_path)
    assert installer.apply(tmp_path, dry_run=False)
    new = target.read_text(encoding="utf-8")
    assert "from .step63_quality import retry_step63" in new
    assert "specific_tests_before" in new
    assert "selection_method" in new
    assert target.with_name(target.name + installer.BACKUP).read_text(encoding="utf-8") == BASE
    assert not installer.apply(tmp_path, dry_run=False)
    assert new == target.read_text(encoding="utf-8")


def test_inconsistent_existing_code_fails_closed(tmp_path):
    target = stage(tmp_path)
    target.write_text(BASE.replace('    method: str = "none"',
                                   '    method: str = "changed"'), encoding="utf-8")
    with pytest.raises(RuntimeError, match="expected exactly one"):
        installer.apply(tmp_path, dry_run=False)
    assert not target.with_name(target.name + installer.BACKUP).exists()


def test_no_install_without_step62(tmp_path):
    target = stage(tmp_path)
    target.write_text("# Step 5 only\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="Step 6.2"):
        installer.apply(tmp_path, dry_run=False)
    assert not target.with_name(target.name + installer.BACKUP).exists()


def test_missing_dependency_fails_before_backup(tmp_path):
    target = stage(tmp_path)
    (tmp_path / "guardrails" / "step63_quality.py").unlink()
    with pytest.raises(RuntimeError, match="Missing Step 6.3 module"):
        installer.apply(tmp_path, dry_run=False)
    assert target.read_text(encoding="utf-8") == BASE


def test_existing_backup_requires_manual_review(tmp_path):
    target = stage(tmp_path)
    backup = target.with_name(target.name + installer.BACKUP)
    backup.write_text("old", encoding="utf-8")
    with pytest.raises(RuntimeError, match="Backup already exists"):
        installer.apply(tmp_path, dry_run=False)
    assert target.read_text(encoding="utf-8") == BASE
