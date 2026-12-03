"""The Step 4.2 installer must preserve local edits and fail before partial writes."""
from __future__ import annotations

from pathlib import Path

import pytest

from scripts.apply_step42 import apply, patch_cloud, patch_old_cloud_tests, patch_step41_tests


ROOT = Path(__file__).resolve().parents[1]


def historical(root, name):
    fixture = root / 'tests/fixtures/step611_before_sdk' / (name + '.txt')
    return fixture if fixture.is_file() else root / name


def test_cloud_patch_idempotent_on_installed_version():
    text = historical(ROOT, "guardrails/cloud_generation.py").read_text(encoding="utf-8")
    assert patch_cloud(patch_cloud(text)) == patch_cloud(text)


def test_test_migration_idempotent_on_installed_fixtures():
    for path, patch in (("tests/test_cloud_generation.py", patch_old_cloud_tests),
                        ("tests/test_step41_citation_format.py", patch_step41_tests)):
        file = historical(ROOT, path)
        if file.is_file():
            text = file.read_text(encoding="utf-8")
            assert patch(patch(text)) == patch(text)


def test_custom_user_agent_and_credentials_survive_patch():
    path = historical(ROOT, "guardrails/cloud_generation.py")
    source = path.read_text(encoding="utf-8")
    # Support either a fresh install or one that already contains the header.
    assert '"User-Agent"' in patch_cloud(source)
    assert '"Authorization": f"Bearer {self.api_key}"' in patch_cloud(source)
    assert "GROQ_API_KEY" in patch_cloud(source)


def test_unknown_cloud_file_fails_closed():
    with pytest.raises(RuntimeError):
        patch_cloud("print('different project version')\n")


def test_bad_second_file_causes_no_modifications(tmp_path):
    names = ["guardrails/cloud_generation.py", "guardrails/structured_claims.py",
             "tests/test_cloud_generation.py", "tests/test_step41_citation_format.py"]
    for name in names:
        src = historical(ROOT, name)
        if not src.is_file():
            continue
        dst = tmp_path / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(src.read_bytes())
    first = tmp_path / "guardrails/cloud_generation.py"
    before = first.read_bytes()
    bad = tmp_path / "tests/test_cloud_generation.py"
    bad.write_text("broken, incompatible fixtures", encoding="utf-8")
    with pytest.raises(RuntimeError):
        apply(tmp_path, dry_run=False)
    assert first.read_bytes() == before
    assert not list(tmp_path.rglob("*.before_step42.bak"))


def test_prepare_preview_does_not_write_files(tmp_path):
    names = ["guardrails/cloud_generation.py", "guardrails/structured_claims.py",
             "tests/test_cloud_generation.py", "tests/test_step41_citation_format.py"]
    for name in names:
        src = historical(ROOT, name)
        if src.is_file():
            dst = tmp_path / name
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(src.read_bytes())
    original = (tmp_path / "guardrails/cloud_generation.py").read_bytes()
    lines = apply(tmp_path, dry_run=True)
    assert lines and all("ready to update" in s or "already updated" in s for s in lines)
    assert (tmp_path / "guardrails/cloud_generation.py").read_bytes() == original
    assert not list(tmp_path.rglob("*.before_step42.bak"))
