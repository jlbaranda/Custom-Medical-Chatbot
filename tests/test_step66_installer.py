"""Installer checks: compatible versions, preview, exact-byte backup, rollback guard."""
from __future__ import annotations
import importlib.util
from pathlib import Path
import shutil
import pytest

ROOT = Path(__file__).resolve().parents[1]


def load_installer():
    spec=importlib.util.spec_from_file_location('step66_installer',
         ROOT/'scripts/apply_step66.py')
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def setup(tmp_path):
    base=tmp_path
    (base/'guardrails').mkdir()
    # The retained synthetic pipeline fixture contains the real Step 6.5
    # integration anchors but never imports or executes model weights.
    src=ROOT/'tests/fixtures/step66_step65_pipeline.py.txt'
    (base/'guardrails/pipeline.py').write_bytes(src.read_bytes())
    src=ROOT/'tests/fixtures/step66_step65_comparison.py.txt'
    (base/'guardrails/comparison.py').write_bytes(src.read_bytes())
    src=ROOT/'tests/fixtures/step66_step641_quality.py.txt'
    (base/'guardrails/step641_quality.py').write_bytes(src.read_bytes())
    for name in ('step66_topics','step66_uti_focus','step66_completeness','step66_quantity'):
        shutil.copy2(ROOT/'guardrails'/f'{name}.py',base/'guardrails'/f'{name}.py')
    return base


def test_installer_dry_run_apply_idempotence_and_backups(tmp_path):
    mod=load_installer()
    root=setup(tmp_path)
    paths=[root/'guardrails/comparison.py',root/'guardrails/pipeline.py',root/'guardrails/step641_quality.py']
    old=[p.read_bytes() for p in paths]
    assert all('would update' in x for x in mod.apply(root,dry_run=True))
    assert [p.read_bytes() for p in paths] == old
    assert all('updated' in x for x in mod.apply(root,dry_run=False))
    for p,data in zip(paths,old):
        assert p.with_name(p.name+mod.SUFFIX).read_bytes()==data
        compile(p.read_text(),str(p),'exec')
    assert all('already updated' in x for x in mod.apply(root,dry_run=False))


def test_installer_rejects_unsupported_pipeline_before_writing(tmp_path):
    mod=load_installer()
    root=setup(tmp_path)
    pipeline=root/'guardrails/pipeline.py'
    pipeline.write_text('pass\n')
    comparison=root/'guardrails/comparison.py'
    before=comparison.read_bytes()
    with pytest.raises(RuntimeError,match='Step 6.5'):
        mod.apply(root,dry_run=False)
    assert comparison.read_bytes()==before
    assert not comparison.with_name(comparison.name+mod.SUFFIX).exists()


def test_installer_accepts_windows_crlf_and_preserves_original_backup(tmp_path):
    mod=load_installer()
    root=setup(tmp_path)
    p=root/'guardrails/pipeline.py'
    original=p.read_bytes().replace(b'\n',b'\r\n')
    p.write_bytes(original)
    mod.apply(root,dry_run=False)
    assert p.with_name(p.name+mod.SUFFIX).read_bytes()==original
    assert b'\r\n' not in p.read_bytes()


def test_installer_detects_partial_prior_patch(tmp_path):
    mod=load_installer()
    root=setup(tmp_path)
    cmp=root/'guardrails/comparison.py'
    s=cmp.read_text().replace('_COMPARISON = re.compile(',
                'TOPIC_ALIASES.update(SPECIFIC_ALIASES)\n_COMPARISON = re.compile(')
    cmp.write_text(s)
    with pytest.raises(RuntimeError,match='incomplete Step 6.6'):
        mod.apply(root,dry_run=False)
