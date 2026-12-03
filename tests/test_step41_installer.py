"""Installer must preserve local changes and refuse incompatible versions."""
from __future__ import annotations

from pathlib import Path

import pytest

from scripts.apply_step41 import apply, patch_cloud, patch_generation, patch_output, prepare


def historical(root, name):
    fixture = root / 'tests/fixtures/step611_before_sdk' / (name + '.txt')
    return fixture if fixture.is_file() else root / name


def test_patch_is_idempotent_on_installed_project_files():
    root = Path(__file__).resolve().parents[1]
    for name, patch in (
        ("guardrails/cloud_generation.py", patch_cloud),
        ("guardrails/generation.py", patch_generation),
        ("guardrails/output_check.py", patch_output),
    ):
        source = historical(root, name).read_text(encoding="utf-8")
        assert patch(patch(source)) == patch(source)


def test_cloud_patch_preserves_local_user_agent_and_custom_prompt():
    root = Path(__file__).resolve().parents[1]
    source = historical(root, "guardrails/cloud_generation.py").read_text(encoding="utf-8")
    source = source.replace('"Content-Type": "application/json",',
                            '"Content-Type": "application/json",\n'
                            '                "User-Agent": "Custom-Medical-Chatbot/1.0",')
    fixed = patch_cloud(source)
    assert '"User-Agent": "Custom-Medical-Chatbot/1.0"' in fixed
    assert "+ citation_format_guide()" in fixed


def test_cloud_missing_anchor_fails_closed():
    with pytest.raises(RuntimeError, match="expected one patch anchor"):
        patch_cloud('SYSTEM_PROMPT + "Sources:"')


def test_bad_file_causes_no_writes(tmp_path):
    root = Path(__file__).resolve().parents[1]
    for path in ["guardrails/citation_format.py", *(
        "guardrails/cloud_generation.py", "guardrails/generation.py", "guardrails/output_check.py")]:
        target = tmp_path / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(historical(root, path).read_bytes())
    cloud = tmp_path / "guardrails/cloud_generation.py"
    cloud.write_text("INVALID SOURCE", encoding="utf-8")
    before = (tmp_path / "guardrails/output_check.py").read_bytes()
    with pytest.raises(RuntimeError):
        apply(tmp_path, dry_run=False)
    assert (tmp_path / "guardrails/output_check.py").read_bytes() == before
    assert not list(tmp_path.rglob("*.before_step41.bak"))
