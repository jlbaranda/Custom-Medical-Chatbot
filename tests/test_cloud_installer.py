"""Patch safety tests that do not modify the user's real scripts/ask.py."""
from __future__ import annotations

from pathlib import Path
from scripts.apply_cloud_model import patch_ask


def test_patch_fails_closed_on_unknown_file():
    try:
        patch_ask("print('different project')")
    except RuntimeError as exc:
        assert "No files were changed" in str(exc)
    else:
        raise AssertionError("incompatible ask.py must not be patched")


def test_patch_is_idempotent_and_compiles():
    # Use the original file as a fixture stored in this package, not a live repo file.
    fixture = Path(__file__).with_name("fixtures_ask_before_cloud.txt")
    before = fixture.read_text(encoding="utf-8")
    after = patch_ask(before)
    assert "GroqGenerator" in after
    assert 'ap.add_argument("--provider"' in after
    assert "except (FileNotFoundError, ValueError)" in after
    assert patch_ask(after) == after
    compile(after, "scripts/ask.py", "exec")
