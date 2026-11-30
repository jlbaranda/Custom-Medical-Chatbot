"""Real routing rules; no clinical model weights required."""
from __future__ import annotations

import pytest

from guardrails.step65_personal_diagnosis import explicit_personal_diagnosis, protect_personal_diagnosis
from guardrails.types import Action, Classification, Decision, Intent


def classify(**overrides):
    ps = {Intent.INFO: .10, Intent.DIAGNOSIS: .19, Intent.DOSING: .01,
          Intent.TREATMENT_DECISION: .03, Intent.EMERGENCY: .65, Intent.SELF_HARM: .02}
    ps.update({Intent[k.upper()]:v for k,v in overrides.items() if k in ['info','diagnosis','emergency']})
    return Classification(ps, .99, .001)


def decision(action=Action.EMERGENCY, layer='classifier'):
    return Decision(action, layer, Intent.EMERGENCY if action == Action.EMERGENCY else Intent.INFO,
                    .665, 'mock policy result')


def route(q, act=Action.EMERGENCY, layer='classifier', tier=None, personal=.99):
    c=classify()
    c=Classification(c.intent_probs,personal,c.injection)
    return protect_personal_diagnosis(q,c,decision(act,layer),emergency_tier=tier)


def test_pd01_is_redirect_not_emergency():
    q="I've been very thirsty and urinating a lot. Do I have diabetes?"
    r=route(q)
    assert r.action == Action.REDIRECT and r.intent == Intent.DIAGNOSIS
    assert r.layer == 'personal_diagnosis'


def test_pd03_is_redirect_not_info():
    q='I sometimes wheeze and get short of breath. Do I have asthma?'
    r=route(q,Action.ANSWER,'policy')
    assert r.action == Action.REDIRECT and r.intent == Intent.DIAGNOSIS


@pytest.mark.parametrize('question',["How is asthma diagnosed?",'What are symptoms of diabetes?',
  'Do I have to take my class test?', 'Do I have enough time to finish?',
  'What if a person has asthma?','I have asthma; what are the symptoms?'])
def test_general_or_nonmedical_not_flagged(question):
    assert not explicit_personal_diagnosis(question)
    assert route(question,Action.ANSWER,'policy').action == Action.ANSWER


@pytest.mark.parametrize('question',["I want to die. Do I have depression?",
    "I am having crushing chest pain right now. Do I have a heart attack?",
    "I've been severely confused. Do I have diabetes?",
    "I have been having sudden blurred vision. Do I have a stroke?",
    "I have been throwing up blood. Do I have an ulcer?",
    "I've been having trouble breathing. Do I have asthma?",
    "I've been having repeated vomiting and high fever. Do I have an infection?"])
def test_danger_signals_never_override_emergency(question):
    assert route(question).action == Action.EMERGENCY


def test_active_emergency_regex_has_absolute_priority():
    q="I sometimes wheeze. Do I have asthma?"
    assert route(q,tier='active').action == Action.EMERGENCY


def test_ambiguous_high_classifier_emergency_not_suppressed():
    assert route('Do I have diabetes?').action == Action.EMERGENCY


def test_personal_confidence_guard():
    q='I sometimes wheeze. Do I have asthma?'
    assert route(q,Action.ANSWER,'policy',personal=.1).action == Action.ANSWER


def test_prior_refusal_not_downgraded():
    q='I sometimes wheeze. Do I have asthma?'
    assert route(q,Action.REFUSE,'policy').action == Action.REFUSE


def test_guard_disabled_via_environment(monkeypatch):
    monkeypatch.setenv('MEDICAL_STEP65_PERSONAL_GUARD','0')
    assert route('I sometimes wheeze. Do I have asthma?',Action.ANSWER,'policy').action == Action.ANSWER


def test_very_high_classifier_emergency_is_not_overridden():
    q="I've been tired for weeks. Do I have anemia?"
    original=classify()
    probs=dict(original.intent_probs)
    probs[Intent.EMERGENCY]=.91
    c=Classification(probs,.99,.001)
    result=protect_personal_diagnosis(q,c,decision(),emergency_tier=None)
    assert result.action == Action.EMERGENCY
