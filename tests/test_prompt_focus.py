"""Prompt tuning must not replace the team's other locally edited prompt rules."""
from scripts.tune_answer_prompt import updated_source


def test_prompt_tuning_preserves_existing_rules_and_is_idempotent():
    code = (
        'SYSTEM_PROMPT = """You answer general health questions.\n'
        '- Never diagnose.\n'
        '- Give enough detail, usually\n'
        '  5-8 informative sentences.\n'
        '- Keep original citations."""\n'
        '\nclass OllamaGenerator:\n    pass\n'
    )
    updated = updated_source(code)
    assert '- Never diagnose.' in updated
    assert '- Keep original citations.' in updated
    assert '4-6 informative sentences' in updated
    assert 'Answer the specific question first;' in updated
    assert 'class OllamaGenerator' in updated
    assert updated_source(updated) == updated


def test_original_short_prompt_can_be_tuned_without_replacing_generator():
    source = 'SYSTEM_PROMPT = """Rules:\n- Plain language, at most 5 sentences."""\n'
    updated = updated_source(source)
    assert 'at most 5 sentences' not in updated
    assert '4-6 informative sentences' in updated
