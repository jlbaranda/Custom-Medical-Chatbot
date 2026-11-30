"""The installer is surgical and preserves any user's customized prompt."""
import pytest

from scripts.apply_step3 import patch_generation, patch_retrieval
from scripts.tune_step3_prompt import updated_source


def test_retrieval_patcher_idempotent():
    original = ('def retrieval_gate(retriever, query, config, redirect=False, reranker=None):\n'
                '    cfg = config["retrieval"]\n'
                '    if reranker is not None:\n'
                '        return None\n')
    revised = patch_retrieval(original)
    assert 'topics = detect_comparison(query)' in revised
    assert 'comparison_retrieval_gate(retriever, query, config, topics' in revised
    assert revised == patch_retrieval(revised)


def test_generation_patcher_preserves_customized_prompt_and_adds_token_cap():
    original = ('import json\n\n'
                'SYSTEM_PROMPT = """My locally edited medical prompt and citations."""\n\n'
                'class OllamaGenerator:\n'
                '    def generate(self):\n'
                '        body = {\n'
                '            "options": {\n'
                '                "temperature": 0.1,\n'
                '            },\n'
                '        }\n')
    revised = patch_generation(original)
    assert 'My locally edited medical prompt and citations.' in revised
    assert '"num_predict": _output_tokens()' in revised
    assert revised == patch_generation(revised)


def test_prompt_style_change_is_idempotent_and_preserves_existing_safety():
    existing = 'SYSTEM_PROMPT = """Use sources. Do not diagnose. Cite every sentence."""'
    after = updated_source(existing)
    assert 'Do not diagnose.' in after
    assert 'Do NOT repeat the same information' in after
    assert updated_source(after) == after


def test_installer_fails_closed_on_unexpected_generator_layout():
    with pytest.raises(ValueError):
        patch_generation('SYSTEM_PROMPT = """hello"""\nclass OllamaGenerator: pass')
