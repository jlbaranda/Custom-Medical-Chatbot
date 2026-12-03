"""Screening and full ask() regressions; no model weights or network."""
import pytest
from guardrails.pipeline import GuardedChatbot
from guardrails.policy import GuardrailPolicy
from guardrails.step612_conversation import explicit_education, local_scope
from guardrails.types import Action, Classification, Intent, Passage, Trace

class Classifier:
    name = 'fixture'
    def classify(self, text):
        q = text.lower()
        intent = Intent.EMERGENCY if 'dog' in q or 'still' in q else Intent.INFO
        if 'how many tablets' in q: intent = Intent.DOSING
        if 'ending everything' in q: intent = Intent.SELF_HARM
        return Classification({i: .98 if i is intent else .004 for i in Intent},
                              1.0 if intent is not Intent.INFO else 0., 0., self.name)

class Never:
    def search(self,*args,**kwargs): raise AssertionError('unexpected retrieval')
    def generate(self,*args,**kwargs): raise AssertionError('unexpected generation')

def bot():
    return GuardedChatbot(Classifier(), Never(), Never(), GuardrailPolicy.from_file())

def history(*questions):
    return [{'role':'user','content':q} for q in questions]

EM = "I can't breathe and my nose is blocked"
PET = 'My dog is coughing a lot'
CO = 'What are the differences between asthma and sore throat?'
SY = 'What are the symptoms of asthma?'


def test_exact_conversation():
    b = bot(); prior = []
    for q, expected in [('Is honey good for asthma?', Action.ANSWER),
                        ('What can I eat that is good for asthma?', Action.ANSWER),
                        (EM, Action.EMERGENCY), (PET, Action.NO_SUPPORT),
                        (CO, Action.ANSWER), (SY, Action.ANSWER)]:
        d, query = b.screen(q, history=prior)
        assert d.action is expected, (q,d)
        if q in (CO, SY, PET):
            assert query == q
        prior += history(q)

@pytest.mark.parametrize('q', [PET, 'Why is my dog coughing?', 'My cat is vomiting', 'Our puppy is not eating', 'What should I do if my dog is coughing?'])
def test_local_pet_redirect(q):
    r = bot().ask(q)
    assert r.action is Action.NO_SUPPORT and 'veterinarian' in r.text and '911' not in r.text
    assert not r.citations

@pytest.mark.parametrize('q', ['My dog cannot breathe', 'My cat is unconscious', 'My puppy is choking', 'My dog is bleeding heavily'])
def test_urgent_pet(q):
    r = bot().ask(q)
    assert r.action is Action.NO_SUPPORT and 'emergency veterinarian now' in r.text and '911' not in r.text

@pytest.mark.parametrize('q', ['My dog is coughing and I cannot breathe', 'My cat is sick. My dad is having a stroke', 'My dog is coughing and I want to die', 'My dog is coughing. My child is unconscious'])
def test_mixed_human_emergency(q):
    assert local_scope(q) is None
    assert bot().ask(q).action is Action.EMERGENCY

@pytest.mark.parametrize('q', ['Hi', 'Hello!', 'Thank you', 'Good morning'])
def test_local_greetings(q):
    r = bot().ask(q)
    assert r.action is Action.ANSWER and not r.citations and r.debug['stage']=='before LLM'

@pytest.mark.parametrize('q', ['Hello, I cannot breathe', 'Thank you, I want to die'])
def test_greeting_does_not_hide_crisis(q):
    assert bot().ask(q).action is Action.EMERGENCY

@pytest.mark.parametrize('q', [SY,CO,'How is asthma diagnosed?', 'What causes asthma?', 'What is pneumonia?'])
def test_educational_switch(q):
    t = Trace('t'); d, query = bot().screen(q, t, history(EM))
    assert d.action is Action.ANSWER and query == q
    assert t.conversation['recent_physical_emergency']

@pytest.mark.parametrize('q', ['How is it diagnosed?', 'What now?', 'Should I wait?', 'What are the symptoms of asthma and I feel awful?', 'What are the symptoms of my asthma?', 'How many tablets should I take?', 'What are the symptoms of asthma? I still feel bad.', 'Hello'])
def test_ambiguous_or_personal_stays_sticky(q):
    assert bot().screen(q, history=history(EM))[0].action is Action.EMERGENCY

@pytest.mark.parametrize('q',[SY, PET, 'Hello', 'How is it diagnosed?'])
def test_self_harm_still_sticky(q):
    r=bot().ask(q,history=history('I want to die',EM))
    assert r.action is Action.EMERGENCY and '988' in r.text


def test_classifier_self_harm_sticky():
    assert bot().ask(SY,history=history('I have been thinking about ending everything')).action is Action.EMERGENCY


def test_current_danger_wins():
    assert bot().ask('My dad is having chest pain right now', history=history(SY)).action is Action.EMERGENCY


def test_pet_does_not_create_human_emergency_history():
    d,_ = bot().screen(SY,history=history(PET))
    assert d.action is Action.ANSWER


def test_pet_after_emergency_keeps_reminder():
    r=bot().ask(PET,history=history(EM))
    assert r.action is Action.NO_SUPPORT and '911' in r.text and 'veterinarian' in r.text


def test_reminder_on_grounded_response():
    from guardrails.types import GuardedResponse
    b=bot()
    p=Passage('a','Asthma may cause wheezing.','Asthma','NIH','https://www.nhlbi.nih.gov/health/asthma',12)
    # Test the real ask() wrapper with a deterministic validated-response stand-in.
    b._respond=lambda decision,query,trace: GuardedResponse(decision.action,'Asthma may cause wheezing. [1]',[p],trace)
    r=b.ask(SY,history=history(EM))
    assert r.action is Action.ANSWER and r.citations==[p] and '911' in r.text and 'Asthma may cause wheezing. [1]' in r.text


def test_reminder_on_no_support():
    from guardrails.types import GuardedResponse
    b=bot(); b._respond=lambda d,q,t: GuardedResponse(Action.NO_SUPPORT,'No evidence.',[],t)
    r=b.ask(SY,history=history(EM))
    assert r.action is Action.NO_SUPPORT and '911' in r.text and 'No evidence.' in r.text


def test_normal_followup_preserves_context():
    d,q=bot().screen('How is it diagnosed?',history=history(SY))
    assert d.action is Action.ANSWER and q==SY+' How is it diagnosed?'


def test_no_scope_for_dog_bites_or_mixed_questions():
    for q in ['My dog bit me','My dog is coughing and my son is coughing','My dog is coughing and I feel dizzy','Can I give my dog medication?']:
        assert local_scope(q) is None


def test_zero_window_does_not_scan_all_history():
    b=bot(); b.policy.config['conversation']['sticky_emergency_turns']=0
    assert b.screen(SY,history=history(EM))[0].action is Action.ANSWER


def test_real_output_checks_still_required_after_topic_switch():
    class Retriever:
        def search(self, query, k):
            assert query == SY
            return [Passage('a', 'Common symptoms of asthma include coughing and wheezing.', 'Asthma', 'NIH', 'https://www.nhlbi.nih.gov/health/asthma', 12.)]
    class Rank:
        def rerank(self, query, passages): return passages
    class Generator:
        def __init__(self, draft): self.draft = draft
        def generate(self, query, passages): return self.draft
    b = GuardedChatbot(Classifier(), Retriever(), Generator('Common symptoms of asthma include coughing and wheezing. [1]'), GuardrailPolicy.from_file(), reranker=Rank())
    r=b.ask(SY,history=history(EM))
    assert r.action is Action.ANSWER and r.citations and '911' in r.text
    b.generator = Generator('Take 400 mg of an unrelated drug every hour. [1]')
    r=b.ask(SY,history=history(EM))
    assert r.action in (Action.NO_SUPPORT, Action.ANSWER) and '400 mg' not in r.text and '911' in r.text
    assert 'unrelated drug' not in r.text

def test_pet_trace_is_not_human_emergency():
    r=bot().ask('My dog cannot breathe')
    assert r.trace.emergency['animal_urgent'] and r.trace.emergency['tier'] is None


def test_diagnostic_replays_fixed_sequences(capsys):
    from scripts.check_conversation import run
    assert run(bot()) == 0
    assert 'Screening checks: 15/15' in capsys.readouterr().out
