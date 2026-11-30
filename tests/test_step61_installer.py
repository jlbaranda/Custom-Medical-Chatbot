from pathlib import Path

import pytest

from scripts.apply_step61 import apply, patch_ingestion, patch_structured


def test_installer_no_writes_in_preview(tmp_path):
    import ingestion.pipeline.step6 as step6
    import guardrails.structured_claims as claims
    root = tmp_path
    paths = [root / "ingestion/pipeline/step6.py", root / "guardrails/structured_claims.py"]
    for path, src in zip(paths, [Path(step6.__file__), Path(claims.__file__)]):
        path.parent.mkdir(parents=True)
        path.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
    before = [path.read_bytes() for path in paths]
    report = apply(root, write=False)
    assert all("already updated" in item for item in report)
    assert [p.read_bytes() for p in paths] == before
    assert not list(root.rglob("*.before_step61.bak"))


def test_installer_is_idempotent():
    import guardrails.structured_claims as claims
    import ingestion.pipeline.step6 as step6
    assert patch_structured(Path(claims.__file__).read_text(encoding="utf-8")) == Path(claims.__file__).read_text(encoding="utf-8")
    assert patch_ingestion(Path(step6.__file__).read_text(encoding="utf-8")) == Path(step6.__file__).read_text(encoding="utf-8")


def test_installer_fails_closed_on_conflicts(tmp_path):
    (tmp_path / "guardrails").mkdir()
    (tmp_path / "ingestion/pipeline").mkdir(parents=True)
    (tmp_path / "guardrails/structured_claims.py").write_text("custom code", encoding="utf-8")
    (tmp_path / "ingestion/pipeline/step6.py").write_text("custom code", encoding="utf-8")
    with pytest.raises(RuntimeError, match="patch anchor"):
        apply(tmp_path, write=True)
    assert not list(tmp_path.rglob("*.bak"))
