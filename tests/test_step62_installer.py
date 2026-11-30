"""Installer smoke tests on a synthetic Step 6 pipeline fixture."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

INSTALLER = Path(__file__).resolve().parents[1] / "scripts/apply_step62.py"


def install_module():
    spec = importlib.util.spec_from_file_location("step62_installer_test", INSTALLER)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


BASE = '''from .output_check import check_output, render
class Demo:
    def f(self):
        output_debug = {**retrieval_debug, "llm_draft": draft,
                        "dropped_sentences": [{"reason": r, "sentence": s} for r, s in check.dropped_sentences]}
        # Step 6: a failed model draft is not the same as absent trusted evidence.
        if not check.kept:
            pass
        body, sources = render(check, gate.passages)
'''


def fixture_root(tmp_path):
    target = tmp_path / "guardrails/pipeline.py"
    target.parent.mkdir(parents=True)
    target.write_text(BASE, encoding="utf-8")
    module = tmp_path / "guardrails/answer_quality.py"
    module.write_text("# available", encoding="utf-8")
    return target


def test_installer_previews_and_patches_once(tmp_path):
    mod = install_module()
    file = fixture_root(tmp_path)
    assert "would update" in mod.apply(tmp_path, write=False)[0]
    assert file.read_text(encoding="utf-8") == BASE
    assert "updated" in mod.apply(tmp_path, write=True)[0]
    patched = file.read_text(encoding="utf-8")
    assert "retry_incomplete_diagnosis(" in patched
    assert "render(check, active_passages)" in patched
    assert "from .answer_quality import" in patched
    assert file.with_name("pipeline.py.before_step62.bak").read_text(encoding="utf-8") == BASE
    assert "already updated" in mod.apply(tmp_path, write=False)[0]


def test_installer_never_modifies_unrecognized_local_changes(tmp_path):
    mod = install_module()
    file = fixture_root(tmp_path)
    original = file.read_text(encoding="utf-8").replace("**retrieval_debug", "**other_debug")
    file.write_text(original, encoding="utf-8")
    with pytest.raises(RuntimeError, match="patch anchor"):
        mod.apply(tmp_path, write=True)
    assert file.read_text(encoding="utf-8") == original
    assert not file.with_name("pipeline.py.before_step62.bak").exists()


def test_existing_backup_never_overwritten(tmp_path):
    mod = install_module()
    file = fixture_root(tmp_path)
    backup = file.with_name("pipeline.py.before_step62.bak")
    backup.write_text("existing backup", encoding="utf-8")
    with pytest.raises(RuntimeError, match="Backup already exists"):
        mod.apply(tmp_path, write=True)
    assert file.read_text(encoding="utf-8") == BASE
    assert backup.read_text(encoding="utf-8") == "existing backup"
