from __future__ import annotations

from pathlib import Path

import pytest
from scripts.apply_step6 import (
    RECOVERY_OLD, COMPARISON_NO_SUPPORT_OLD, apply, patch_comparison, patch_alignment, patch_pipeline, PATCHES,
)


def test_pipeline_patch_preserves_guardrails_and_existing_checks():
    source = "\n".join([
        "from guardrails.types import Action, Intent",
        "class GuardedChatbot:",
        "    def _respond(self, decision, trace):",
        "        check = None",
        RECOVERY_OLD,
        COMPARISON_NO_SUPPORT_OLD,
    ])
    patched = patch_pipeline(source)
    assert "comparison_topics is None" in patched
    assert "decision.intent is Intent.INFO" in patched
    assert "check_output(recovered_draft" in patched
    assert "comparison_topics is not None" in patched
    assert patch_pipeline(patched) == patched


def test_installer_preflights_before_writing(tmp_path: Path):
    for name in PATCHES:
        file = tmp_path / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text("wrong existing source", encoding="utf-8")
    from scripts.apply_step6 import REQUIRED
    for rel in REQUIRED:
        file = tmp_path / rel
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text("placeholder", encoding="utf-8")
    with pytest.raises(RuntimeError, match="source fragment"):
        apply(tmp_path, write=True)
    assert not list(tmp_path.rglob("*.before_step6.bak"))


def test_backups_and_reinstall_noop(tmp_path: Path):
    from scripts.apply_step6 import REQUIRED
    for rel in REQUIRED:
        file = tmp_path / rel
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text("new module", encoding="utf-8")
    originals = {
        "scripts/run_ingestion.py": "from ingestion.pipeline.ingest import main",
        "guardrails/pipeline.py": RECOVERY_OLD + "\n\n" + COMPARISON_NO_SUPPORT_OLD,
        "guardrails/comparison.py": \
            '    positions: list[tuple[int, str]] = []\n'
            '    for topic, aliases in TOPIC_ALIASES.items():\n'
            '        starts = [m.start() for alias in aliases\n'
            '                  for m in re.finditer(r"\\b" + re.escape(alias) + r"\\b", question, re.I)]\n'
            '        if starts:\n'
            '            positions.append((min(starts), topic))\n'
            '    if len(positions) != 2:\n'
            '        return None\n'
            '    positions.sort()\n'
            '    return positions[0][1], positions[1][1]\n'
            '    return any(re.search(r"\\b" + re.escape(alias) + r"\\b", title, re.I)\n'
            '               for alias in TOPIC_ALIASES[topic])',
        "guardrails/source_alignment.py": 'from .comparison import TOPIC_ALIASES, _title_mentions_topic\nfor alias in TOPIC_ALIASES[topic]):', 
    }
    for rel, content in originals.items():
        file = tmp_path / rel
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(content, encoding="utf-8")
    assert apply(tmp_path, write=False) == 4
    assert apply(tmp_path, write=True) == 4
    assert apply(tmp_path, write=True) == 0
    for rel, content in originals.items():
        backup = tmp_path / (rel + ".before_step6.bak")
        assert backup.read_text(encoding="utf-8") == content
