"""Offline tests: the Step 5 test repair never alters production code."""
from pathlib import Path

import pytest

from scripts.fix_step5_tests import (OLD_CLASS, OLD_IMPORT, NEW_CLASS,
                                     NEW_IMPORT, TARGETS, apply, patched)


def sample_root(tmp_path: Path) -> Path:
    root = tmp_path / "project"
    (root / "tests").mkdir(parents=True)
    for relative, count in TARGETS.items():
        text = "\n".join(
            [f"def test_{i}():\n    {OLD_IMPORT}\n    marker = {OLD_CLASS}\n"
             for i in range(count)]
        )
        (root / relative).write_text(text, encoding="utf-8")
    return root


def test_preview_writes_nothing(tmp_path):
    root = sample_root(tmp_path)
    assert apply(root, write=False) == 2
    assert OLD_IMPORT in (root / "tests/test_ask_cli.py").read_text()
    assert not list(root.rglob("*.bak"))


def test_apply_makes_backups_and_is_idempotent(tmp_path):
    root = sample_root(tmp_path)
    assert apply(root, write=True) == 2
    for relative in TARGETS:
        path = root / relative
        assert OLD_IMPORT not in path.read_text()
        assert OLD_CLASS not in path.read_text()
        assert NEW_IMPORT in path.read_text()
        assert NEW_CLASS in path.read_text()
        assert OLD_IMPORT in path.with_name(path.name + ".before_step5_testfix.bak").read_text()
    assert apply(root, write=True) == 0


def test_unrecognized_file_causes_no_partial_write(tmp_path):
    root = sample_root(tmp_path)
    (root / "tests/test_cloud_cli.py").write_text("user-customized code")
    with pytest.raises(RuntimeError, match="unexpected test contents"):
        apply(root, write=True)
    assert OLD_IMPORT in (root / "tests/test_ask_cli.py").read_text()
    assert not list(root.rglob("*.bak"))


def test_mixed_old_and_new_mock_is_rejected():
    with pytest.raises(RuntimeError, match="unexpected test contents"):
        patched(OLD_IMPORT + "\n" + NEW_CLASS, "test_file.py", 1)
