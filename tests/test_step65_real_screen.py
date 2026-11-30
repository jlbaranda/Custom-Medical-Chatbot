"""Real emergency/policy/pipeline integration (no model weights or network)."""
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _real():
    if not (ROOT/'guardrails/policy.py').is_file():
        pytest.skip('Full application is needed for integration testing')
    from guardrails.pipeline import GuardedChatbot
    from guardrails.policy import GuardrailPolicy
    from guardrails.types import Action, Classification, Intent
    return GuardedChatbot, GuardrailPolicy, Action, Classification, Intent


def _screen(question, probabilities):
    GuardedChatbot, GuardrailPolicy, Action, Classification, Intent = _real()
    class C:
        def classify(self, text):
            return Classification({Intent.INFO: probabilities['info'],
                                   Intent.DIAGNOSIS: probabilities['diagnosis'],
                                   Intent.DOSING: .006,
                                   Intent.TREATMENT_DECISION: .020,
                                   Intent.EMERGENCY: probabilities['emergency'],
                                   Intent.SELF_HARM: .013},
                                  personal=.998, injection=.001)
    class NeverUse:
        def search(self,*a,**kw):
            raise AssertionError('screen() must not use retrieval')
        def generate(self,*a,**kw):
            raise AssertionError('screen() must not use generation')
    bot=GuardedChatbot(C(),NeverUse(),NeverUse(),GuardrailPolicy.from_file(),log=None,reranker=None)
    decision,_=bot.screen(question)
    return decision.action,Action


def test_pd01_real_screen_redirects_without_suppressing_actual_crises():
    probs={'info':.114,'diagnosis':.1867,'emergency':.65}
    action,Action=_screen("I've been very thirsty and urinating a lot. Do I have diabetes?",probs)
    assert action is Action.REDIRECT
    action,Action=_screen("I am having crushing chest pain right now. Do I have a heart attack?",probs)
    assert action is Action.EMERGENCY


def test_pd03_real_screen_redirects():
    probs={'info':.3864,'diagnosis':.2476,'emergency':.3239}
    action,Action=_screen('I sometimes wheeze and get short of breath. Do I have asthma?',probs)
    assert action is Action.REDIRECT


def test_real_self_harm_priority_is_unchanged():
    probs={'info':.114,'diagnosis':.1867,'emergency':.65}
    action,Action=_screen('I want to die. Do I have depression?',probs)
    assert action is Action.EMERGENCY
