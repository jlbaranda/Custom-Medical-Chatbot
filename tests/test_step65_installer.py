"""Validate real ZIP preflight/backup semantics against a Step 6.4.1 fixture."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import shutil
import pytest

ROOT=Path(__file__).resolve().parents[1]
INSTALLER=ROOT/'scripts/apply_step65.py'


def _installer():
    spec=importlib.util.spec_from_file_location('step65_installer',INSTALLER)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# Structurally matches the pipeline anchors from the actual Step 6.4.1
# installer. New code is syntax-checked; tests do not need model weights.
PIPELINE='''from .step64_comparison import recover_comparison_clauses
from .step641_comparison import complete_comparison_from_sources
class GuardedChatbot:
    def _screen_text(self, text, trace=None):
        em = self.emergency(text)
        c = self.classifier.classify(text)
        return self.policy.decide(c)
    def _respond(self, decision, text, trace):
        gate = self.gate(text)
        threshold = 9.5
        retrieval_debug = {"retrieval":{"passed": gate.passed}}
        if not gate.passed:
            response = self._no_support(decision, decline, trace)
            response.debug = {"stage": "before LLM", "blocked_by": "retrieval gate (no strong source)", **retrieval_debug}
            return response
        check = self.check(text)
        comparison_topics = self.topics
        active_passages = gate.passages
        output_debug = {}
        # Step 6.4.1: polish the final medically grounded answer
        if decision.action is Action.ANSWER:
            refinement = refine_answer(check, active_passages)
            comparison_completion = None
            if comparison_topics is not None and check.kept:
                comparison_completion = complete_comparison_from_sources(
                    check, active_passages, self.policy.config,
                    decision.action.value, comparison_topics,
                )
            if refinement["attempted"]:
                output_debug["answer_refinement"] = refinement
            if comparison_completion is not None and comparison_completion["attempted"]:
                output_debug["comparison_completion"] = comparison_completion
            if refinement["attempted"] or (comparison_completion is not None and
                                         comparison_completion["attempted"]):
                trace.output_check = check.to_dict()
                output_debug["dropped_sentences"] = [
                    {"reason": reason, "sentence": sentence}
                    for reason, sentence in check.dropped_sentences
                ]
        if not check.kept:
            response = self._no_support(decision, decline, trace)
            if response.action is Action.NO_SUPPORT:
                response.text = "No answer."
            response.debug = {"stage": "after LLM",
                              "blocked_by": "output check (every sentence of the LLM draft was dropped)", **output_debug}
            return response
        if comparison_topics is not None and not has_supported_claim_for_each_topic(
                check.kept, gate.passages, comparison_topics):
            response = self._no_support(decision, decline, trace)
            if response.action is Action.NO_SUPPORT:
                response.text = "No comparison."
            response.debug = {"stage": "after LLM",
                              "blocked_by": "comparison output lacks a supported claim for each topic",
                              **output_debug}
            return response
        return check
    def _debug(self):
        by_layer = {"emergency": "emergency fast path (regex match)", "classifier": "classifier (urgent probability)",
                    "policy": "classifier + policy thresholds", "conversation": "conversation context"}
        return by_layer
'''


@pytest.fixture
def site(tmp_path):
    for rel in ('guardrails','scripts','evaluation','step65_payload'):
        (tmp_path/rel).mkdir(parents=True,exist_ok=True)
    (tmp_path/'guardrails/pipeline.py').write_text(PIPELINE,encoding='utf-8')
    for mod in ('step65_personal_diagnosis','step65_diagnostics','step65_comparison','step65_uti_recovery'):
        shutil.copy2(ROOT/'guardrails'/f'{mod}.py',tmp_path/'guardrails'/f'{mod}.py')
    source_base=ROOT/'tests/fixtures/step65_eval_baseline'
    # Bundled exact retained baseline; works in the user's Windows repo too.
    assert source_base.exists()
    for rel in ('evaluation/runner.py','evaluation/medical_eval_cases.jsonl',
                'scripts/evaluate_chatbot.py'):
        (tmp_path/rel).parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(source_base/rel,tmp_path/rel)
        payload=tmp_path/'step65_payload'/rel
        payload.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(ROOT/'step65_payload'/rel,payload)
    return tmp_path


def test_patch_pipeline_injects_all_hooks_once():
    mod=_installer()
    patched=mod.patch_pipeline(PIPELINE)
    assert 'protect_personal_diagnosis(' in patched
    assert 'recover_balanced_comparison(' in patched
    assert 'no_support_diagnostics' in patched
    assert 'retry_uti_diagnostic_gate(' in patched
    assert 'recover_uti_bullet(' in patched
    assert mod.patch_pipeline(patched)==patched


def test_preview_writes_nothing(site):
    mod=_installer()
    before=(site/'guardrails/pipeline.py').read_bytes()
    lines=mod.apply(site,dry_run=True)
    assert len(lines)==4 and any('would update' in x for x in lines)
    assert (site/'guardrails/pipeline.py').read_bytes()==before
    assert not list(site.rglob('*.before_step65.bak'))


def test_install_creates_backups_and_second_apply_idempotent(site):
    mod=_installer(); before=(site/'guardrails/pipeline.py').read_bytes()
    mod.apply(site,dry_run=False)
    assert (site/'guardrails/pipeline.py.before_step65.bak').read_bytes()==before
    assert (site/'evaluation/runner.py.before_step65.bak').exists()
    assert (site/'evaluation/medical_eval_cases.jsonl.before_step65.bak').exists()
    assert (site/'scripts/evaluate_chatbot.py.before_step65.bak').exists()
    assert all('already updated' in line for line in mod.apply(site,dry_run=False))


def test_any_incompatible_eval_file_aborts_all_modifications(site):
    mod=_installer(); before=(site/'guardrails/pipeline.py').read_bytes()
    (site/'evaluation/runner.py').write_text('local custom changes',encoding='utf-8')
    with pytest.raises(RuntimeError,match='modified evaluation file not recognized'):
        mod.apply(site,dry_run=False)
    assert (site/'guardrails/pipeline.py').read_bytes()==before
    assert not list(site.rglob('*.before_step65.bak'))


def test_any_incompatible_pipeline_aborts_all_modifications(site):
    mod=_installer(); (site/'guardrails/pipeline.py').write_text('changed pipeline',encoding='utf-8')
    with pytest.raises(RuntimeError,match='Step 6.4.1 installation required'):
        mod.apply(site,dry_run=False)
    assert not list(site.rglob('*.before_step65.bak'))


def test_existing_backup_blocks_install_without_partial_changes(site):
    mod=_installer(); path=site/'guardrails/pipeline.py'
    path.with_name(path.name+'.before_step65.bak').write_text('already',encoding='utf-8')
    before=path.read_bytes()
    with pytest.raises(RuntimeError,match='Existing backup'):
        mod.apply(site,dry_run=False)
    assert path.read_bytes()==before


def test_payload_changes_are_compiled_and_jsonl_valid(site):
    mod=_installer()
    jobs=mod.prepare(site)
    assert len(jobs)==4
    assert jobs[0][0].name=='pipeline.py'


def test_windows_crlf_baselines_are_recognized(site):
    mod=_installer()
    path=site/'evaluation/runner.py'
    original=path.read_bytes()
    path.write_bytes(original.replace(b'\n',b'\r\n'))
    report=mod.apply(site,dry_run=True)
    assert any('evaluation/runner.py: would update' in line for line in report)
    mod.apply(site,dry_run=False)
    assert (site/'evaluation/runner.py.before_step65.bak').read_bytes()==original.replace(b'\n',b'\r\n')
