"""Read-only live retrieval check. No classifier or generation API calls.

Run from the project venv after Step 6.13C, using the native index.
"""
from __future__ import annotations
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from guardrails.comparison import detect_comparison
from guardrails.policy import GuardrailPolicy
from guardrails.retrieval import retrieval_gate

DEFAULTS = (
    'What are the differences between a cold and a fever?',
    'What is the difference between asthma and sore throat?',
    'Compare acne and eczema',
    'What is the difference between common cold and flu?',
    'Compare asthma and pneumonia',
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('questions', nargs='*', help='Optional explicit comparisons (quote each question).')
    args = parser.parse_args()
    cfg = GuardrailPolicy.from_file().config
    rcfg = cfg['retrieval']
    from retrieval.fast_pubmedbert import FastPubMedBERTRetriever
    from guardrails.fast_reranker import FastCrossEncoderReranker
    retriever = FastPubMedBERTRetriever()
    ranker = FastCrossEncoderReranker(rcfg['reranker'], quantize=rcfg['reranker_quantize'])
    passed = 0
    questions = args.questions or DEFAULTS
    print(f'MedCPT threshold: {rcfg["min_rerank_score"]}. No generation or API requests.')
    for question in questions:
        print('\nQuestion:', question, flush=True)
        topics = detect_comparison(question)
        print('Detected topics:', topics, flush=True)
        if topics is None:
            print('NOT RECOGNIZED: comparison route not activated.')
            continue
        start = time.perf_counter()
        gate = retrieval_gate(retriever, question, cfg, reranker=ranker)
        print(json.dumps(gate.to_dict(), indent=2, ensure_ascii=False))
        for p in gate.passages:
            print(f'  {p.score:.3f} | {p.title} | {p.source_url}')
        print(f'Elapsed: {time.perf_counter()-start:.2f}s | {"PASS" if gate.passed else "NO SUPPORT"}')
        passed += int(gate.passed)
    print(f'\nRetrieval gates passed: {passed}/{len(questions)}. Not a medical accuracy assessment.')
    return 0 if passed == len(questions) else 1

if __name__ == '__main__':
    raise SystemExit(main())
