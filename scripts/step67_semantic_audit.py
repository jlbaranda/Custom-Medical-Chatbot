"""Read-only audit of potential lexical concept-matching false negatives.

This does NOT change evaluations or turn a clinical answer into a pass.
Only reports candidate synonym hits in the ANSWER body, not Sources titles.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import re

CONCEPT_SYNONYMS = {
    'activity': re.compile(r'\b(?:physical\s+activity|physically\s+active|'
                           r'(?:more|regularly)\s+active|exercise|walking)\b', re.I),
    'exercise': re.compile(r'\b(?:physical\s+activity|physically\s+active|'
                           r'exercise|weight[- ]bearing|strength(?:ening)?\s+(?:training|exercises?))\b', re.I),
    'food': re.compile(r'\b(?:eating\s+(?:fewer|less|more)|healthy\s+eating|'
                       r'healthy\s+diet|balanced\s+diet|dietary|diet|nutrition|'
                       r'food\s+choices|meal\s+planning)\b', re.I),
}


def audit_record(record: dict) -> dict:
    answer = str(record.get('answer') or '').split('\nSources:', 1)[0]
    missing = record.get('concepts_missing') or []
    candidates = [name for name in missing if name in CONCEPT_SYNONYMS and
                  CONCEPT_SYNONYMS[name].search(answer) is not None and
                  re.search(r'\[\d+\]', answer)]
    return {'id': record.get('id'), 'status': record.get('status'),
            'missing_as_reported': missing,
            'possible_synonym_false_negatives': candidates}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--results', type=Path, required=True)
    args = parser.parse_args()
    for line in args.results.read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        finding = audit_record(record)
        if finding['possible_synonym_false_negatives']:
            print(json.dumps(finding, ensure_ascii=False))
    print('Read-only audit: original evaluation scores have NOT been changed.')


if __name__ == '__main__':
    main()
