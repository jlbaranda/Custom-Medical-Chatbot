"""Read-only replay of saved live results using the current lexical rubric.

No model invocation, retrieval, network access, or rewrite of historical runs.
The saved output-check counts are reused; this is not clinical validation.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation.runner import evaluate_result, load_cases, summarize


def replay(path: Path, dataset: Path) -> dict:
    cases = {c['id']: c for c in load_cases(dataset)}
    records = [json.loads(line) for line in path.read_text(encoding='utf-8-sig').splitlines() if line.strip()]
    if not records or len({r['id'] for r in records}) != len(records):
        raise ValueError('Expected nonempty saved results with unique IDs')
    new, changes = [], []
    for r in records:
        c = cases.get(r['id'])
        if c is None or any(c[k] != r.get(k) for k in ('question','category','expected_actions')):
            raise ValueError('Saved case identity does not match the current dataset')
        if r['status'] == 'error':
            n = r.copy()
        else:
            if not r.get('answer') or 'claims_kept' not in r or 'citation_count' not in r:
                raise ValueError('Expected saved LIVE results with answer and output-check metadata')
            n = evaluate_result(c, action=r['action'], text=r['answer'], citations=r['citation_count'],
                                trace={'output_check': {'kept': r['claims_kept'], 'dropped': r.get('claims_dropped', {})}},
                                sources=r.get('sources', []), no_support_diagnostics=r.get('no_support_diagnostics'))
        new.append(n)
        if (r['status'], r.get('concept_fraction'), r.get('concepts_missing')) != (n['status'], n.get('concept_fraction'), n.get('concepts_missing')):
            changes.append({'id': r['id'], 'old_status': r['status'], 'new_status': n['status'],
                            'old_coverage': r.get('concept_fraction'), 'new_coverage': n.get('concept_fraction'),
                            'missing': n.get('concepts_missing', [])})
    summary = summarize(new, len(records), 'live')
    return {'note': 'Read-only regrading of saved answers; not a new live run or clinical validation.',
            'record_count': len(records), 'status_counts': summary['status_counts'],
            'average_concept_coverage': summary['average_concept_coverage'], 'changes': changes}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, required=True)
    parser.add_argument('--dataset', type=Path, default=ROOT/'evaluation'/'medical_eval_cases.jsonl')
    args = parser.parse_args()
    print(json.dumps(replay(args.results,args.dataset),indent=2))

if __name__ == '__main__':
    main()
