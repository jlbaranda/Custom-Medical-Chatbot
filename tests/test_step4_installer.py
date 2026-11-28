"""Installer is surgical and preserves the user's customized system prompt."""

from scripts.apply_step4 import patch_generation, patch_output, patch_pipeline


def test_generation_patch_preserves_system_prompt_and_does_not_change_other_model_options():
    src = '''from .normalize import content_tokens, normalize
SYSTEM_PROMPT = "A custom local prompt. Keep this exactly."
class OllamaGenerator:
    def generate(
            self, question: str, passages: list,
    ) -> str:
        body = {
            "options": {"temperature": 0.1, "num_predict": 320},
            "messages": [{"content": (
                            SYSTEM_PROMPT
                            + "\\n\\nSources:\\n"
                            + format_sources(passages)
                    )}],
        }
        return str(body)
'''
    changed = patch_generation(src)
    assert 'SYSTEM_PROMPT = "A custom local prompt. Keep this exactly."' in changed
    assert '"num_predict": 320' in changed
    assert 'comparison_source_guide(passages, comparison_topics)' in changed
    assert patch_generation(changed) == changed


def test_output_patch_preserves_existing_lexical_and_dose_checks():
    src = '''from .generation import split_sentences

def check_output(answer: str, passages: list[Passage], config: dict, action: str) -> OutputCheck:
            if not valid and require_citations:
                result.drop("uncited" if not cites else "bad_citation", sentence)
                continue
    if block_doses and _DOSE.search(bare):
        result.drop("dose", sentence)
'''
    changed = patch_output(src)
    assert 'comparison_clause_support_error(' in changed
    assert '_DOSE.search(bare)' in changed
    assert patch_output(changed) == changed


def test_pipeline_patch_preserves_previous_output_validation():
    src = '''from .output_check import check_output, render
        check = check_output(draft, gate.passages, self.policy.config, decision.action.value)
        body, sources = render(check, gate.passages)
'''
    changed = patch_pipeline(src)
    assert 'comparison_topics=comparison_topics' in changed
    assert 'has_supported_claim_for_each_topic(' in changed
    assert patch_pipeline(changed) == changed
