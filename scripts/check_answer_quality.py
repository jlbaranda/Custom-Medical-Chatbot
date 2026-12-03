"""Local classifier/context and evidence diagnostics. No Groq requests.

Run with the project's installed weights and index. Does not test medical
accuracy or model-generated answers. A missing source is a REVIEW, not a reason
 to lower the relevance threshold.
"""
from pathlib import Path
import argparse
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from guardrails.step613efg_evidence import supplement
from guardrails.retrieval import retrieval_gate
from guardrails.types import Trace

SEQUENCES = (
    ('asthma chain', (('What is asthma?', 'What is asthma?'),
        ('What are its symptoms?', 'What are the symptoms of asthma?'),
        ('How is it diagnosed?', 'How is asthma diagnosed?'),
        ('Can it be prevented?', 'How can asthma be prevented?'),
        ('What usually triggers it?', 'What triggers asthma?'))),
    ('topic switch', (('What is diabetes?', 'What is diabetes?'),
        ('What is asthma?', 'What is asthma?'), ('What causes it?', 'What causes asthma?'),
        ('Now tell me about kidney stones.', 'Now tell me about kidney stones.'),
        ('What causes them?', 'What causes kidney stones?'))),
    ('ambiguous comparison', (('Compare asthma and pneumonia', 'Compare asthma and pneumonia'),
        ('How is it diagnosed?', None))),
)
QUESTIONS = ('What causes acne?', 'What are the risk factors for acne?',
             'What foods are good for people with asthma?', 'What foods are high in iron?',
             'What are the symptoms of sleep apnea?', 'Is honey good for asthma?')

def context_checks(bot):
    passed=total=0
    for label, turns in SEQUENCES:
        print('\n'+label)
        history=[]
        for question,expected in turns:
            trace=Trace('step613efg-check')
            decision,query=bot.screen(question,trace,history)
            ok=(decision.action.value=='answer' and query==expected) if expected is not None else (
                decision.action.value=='no_support' and decision.layer=='followup_clarification')
            total+=1;passed+=int(ok)
            print(f'  {"PASS" if ok else "REVIEW"} | {question} -> {decision.action.value} | {query if expected is not None else decision.reason}')
            history.append({'role':'user','content':question})
    print(f'\nContext checks: {passed}/{total}.')
    return passed,total

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--screen-only',action='store_true')
    args=parser.parse_args()
    from scripts.evaluate_chatbot import make_screen_bot
    bot=make_screen_bot();passed,total=context_checks(bot)
    if args.screen_only: return int(passed!=total)
    from retrieval.fast_pubmedbert import FastPubMedBERTRetriever
    from guardrails.fast_reranker import FastCrossEncoderReranker
    cfg=bot.policy.config;rcfg=cfg['retrieval']
    retriever=FastPubMedBERTRetriever()
    ranker=FastCrossEncoderReranker(rcfg['reranker'],quantize=rcfg['reranker_quantize'])
    print(f'\nEvidence checks (threshold {rcfg["min_rerank_score"]}):')
    for question in QUESTIONS:
        d,q=bot.screen(question)
        print('\n'+question, flush=True)
        if d.action.value!='answer' or d.layer=='local_scope':
            print('Screened:', d.action.value, d.reason); continue
        gate=retrieval_gate(retriever,q,cfg,reranker=ranker)
        print('Original gate:', gate.passed, gate.reason)
        gate,report=supplement(q,gate,ranker,cfg,d.action.value,d.intent.value)
        print('Supplement:', report)
        print('Final gate:', gate.passed, gate.reason)
        for p in gate.passages: print(f'  {p.score:.3f} | {p.title} | {p.source_url}')
    print('\nNo generation or API requests. Evidence scores are not clinical validation.')
    return int(passed!=total)

if __name__=='__main__': raise SystemExit(main())
