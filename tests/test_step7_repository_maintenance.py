from pathlib import Path
from scripts import repository_cleanup as cleanup
from scripts import check_local_setup as setup


def test_ignore_append_preserves_previous_rules_and_is_idempotent(tmp_path):
    p=tmp_path/'.gitignore'
    p.write_bytes(b'# prior\r\ncustom-local/\r\n')
    assert cleanup.update_ignore(tmp_path)
    first=p.read_bytes()
    assert first.startswith(b'# prior\r\ncustom-local/\r\n')
    assert b'/data/index/' in first
    assert not cleanup.update_ignore(tmp_path)
    assert p.read_bytes()==first


def test_archive_only_untracked_root_delivery_files(tmp_path):
    names=['STEP6_13EFG_README.md','medical_chatbot_step6_14_release_evaluation.zip','medical_chatbot_tracked.zip','README.md','pipeline.py.before_step64.bak','requirements.txt']
    for n in names: (tmp_path/n).write_text('x')
    (tmp_path/'_step613efg_payload').mkdir()
    (tmp_path/'step65_payload').mkdir()
    assert {p.name for p in cleanup.archive_candidates(tmp_path,{'medical_chatbot_tracked.zip'})}==set(names[:2])


def test_generated_paths_do_not_include_training_data_or_fixtures():
    assert cleanup.generated('data/index/pubmedbert_native/embeddings.npy')
    assert cleanup.generated('data/api_usage/groq_budget.sqlite3')
    for path in ['guardrails/data/train_info.jsonl','evaluation/release_eval_cases.jsonl','tests/fixtures/step66_step65_pipeline.py.txt','step65_payload/file.py','data/samples/sample.jsonl','data/raw/.gitkeep']:
        assert not cleanup.generated(path)


def test_source_audit_detects_missing_ingestion_and_release_files(tmp_path):
    for name in setup.SOURCES:
        f=tmp_path/name
        f.parent.mkdir(parents=True,exist_ok=True)
        f.touch()
    assert not setup.missing_sources(tmp_path)
    for name in ['ingestion/pipeline/step6.py','scripts/evaluate_release.py']:
        (tmp_path/name).unlink()
    assert set(setup.missing_sources(tmp_path))=={'ingestion/pipeline/step6.py','scripts/evaluate_release.py'}


def test_chunks_reader_preserves_metadata(tmp_path):
    p=tmp_path/'chunks.jsonl'
    p.write_text('\ufeff{"chunk_id":"a","text":"a"}\n\n{"chunk_id":"b","text":"b"}\n',encoding='utf-8')
    assert [x['chunk_id'] for x in setup.rows(p)]==['a','b']


def test_git_ignore_rules_in_real_temporary_repository(tmp_path):
    import subprocess
    import shutil
    import pytest
    if not shutil.which('git'):
        pytest.skip('Git required')
    subprocess.run(['git','init','-q',str(tmp_path)],check=True)
    cleanup.update_ignore(tmp_path)
    def ignored(name):
        return subprocess.run(['git','-C',str(tmp_path),'check-ignore','-q','--',name]).returncode==0
    for name in ['data/index/pubmedbert_native/embeddings.npy','data/evaluation/release/report.md','data/api_usage/groq_budget.sqlite3','models/model.bin','_step613efg_payload/pipeline.py','.env']:
        assert ignored(name)
    for name in ['ingestion/pipeline/step6.py','guardrails/data/train_info.jsonl','evaluation/release_eval_cases.jsonl','tests/fixtures/step66_step65_pipeline.py.txt','step65_payload/guardrails/pipeline.py','data/samples/sample.jsonl','data/chunks/.gitkeep']:
        assert not ignored(name)
