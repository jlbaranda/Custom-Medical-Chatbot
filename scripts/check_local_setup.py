"""Check required source and local index artifacts without Groq or model downloads."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
SOURCES = (
    'requirements.txt','requirements-localhost.txt','scripts/run_ingestion.py',
    'ingestion/pipeline/step6.py','ingestion/pipeline/ingest.py',
    'ingestion/discovery/medlineplus/feed.py','ingestion/discovery/medlineplus/all_topics.py',
    'ingestion/chunking/chunker.py','ingestion/discovery/medlineplus/selected_topics.txt',
    'scripts/build_rag_index.py','scripts/test_pubmedbert_retrieval.py','scripts/test_reranking.py','retrieval/embedding_model.py','retrieval/pubmedbert.py',
    'retrieval/fast_pubmedbert.py','guardrails/policy.toml','guardrails/models_manifest.json',
    'guardrails/model_store.py','guardrails/pipeline.py','guardrails/cloud_generation.py',
    'guardrails/fast_reranker.py','guardrails/groq_reliability.py','guardrails/groq_daily_usage.py',
    'guardrails/step610_uti_evidence.py','guardrails/step613c_comparison.py',
    'guardrails/step613efg_context.py','guardrails/step613efg_evidence.py',
    'scripts/ask.py','scripts/run_web.py','local_chat/server.py','local_chat/static/index.html',
    'local_chat/static/terminal.css','local_chat/static/terminal.js',
    'scripts/check_conversation.py','scripts/check_comparisons.py','scripts/check_answer_quality.py',
    'scripts/evaluate_chatbot.py','scripts/evaluate_release.py','evaluation/release_runner.py',
    'evaluation/medical_eval_cases.jsonl','evaluation/release_eval_cases.jsonl',
    'evaluation/RELEASE_EVALUATION.md','tests/test_step614_release_evaluation.py',
)
ASSETS = ('data/chunks/chunks.jsonl','data/discovery/medlineplus/topic_catalog.json',
          'data/index/pubmedbert_native/manifest.json','data/index/pubmedbert_native/metadata.jsonl',
          'data/index/pubmedbert_native/embeddings.npy','models/guardrail-biomedbert-v2')


def missing_sources(root):
    return [p for p in SOURCES if not (root/p).is_file()]


def rows(path):
    with path.open(encoding='utf-8-sig') as stream:
        return [json.loads(line) for line in stream if line.strip()]


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--ready',action='store_true',help='also check local generated data and native index using its real loader (no model downloads)')
    ap.add_argument('--require-tracked',action='store_true',help='require listed source files to be in the Git index (not necessarily committed or pushed)')
    args=ap.parse_args()
    root=ROOT
    failed=missing_sources(root)
    for path in failed: print('MISSING SOURCE: '+path)
    print(f'Source files present: {len(SOURCES)-len(failed)}/{len(SOURCES)}')
    if args.require_tracked:
        tracked=set(subprocess.check_output(['git','-C',str(root),'ls-files','-z']).decode('utf-8').split('\0'))
        untracked=[p for p in SOURCES if p not in tracked]
        for p in untracked: print('NOT TRACKED: '+p)
        failed+=untracked
    for p in ('guardrails/local_generation.py','guardrails/provider_router.py','requirements-local-generation.txt'):
        if (root/p).exists():
            print('DISCONTINUED LOCAL GENERATION FILE: '+p); failed.append(p)
    if args.ready:
        missing=[p for p in ASSETS if not (root/p).exists()]
        for p in missing: print('MISSING ASSET: '+p)
        failed+=missing
        if not missing and not failed:
            try:
                sys.path.insert(0,str(root))
                from retrieval.fast_pubmedbert import FastPubMedBERTRetriever
                r=FastPubMedBERTRetriever()  # validates manifest, hashes, dimensions; encoder is lazy
                chunks=rows(root/ASSETS[0])
                if chunks != r.chunks:
                    raise ValueError('Corpus chunks and embedded metadata differ; rebuild the native index from the intended corpus.')
                sources={p.get('source_url') for p in chunks if p.get('source_url')}
                print(f'Native index: {r.embeddings.shape[0]} chunks x {r.embeddings.shape[1]} dimensions; {len(sources)} distinct source URLs')
                print('Corpus and embedded metadata match; manifest/index checks passed.')
            except (OSError, ValueError, RuntimeError, ImportError, KeyError, TypeError) as exc:
                print(f'INDEX CHECK FAILED: {exc}'); failed.append('index')
        print('Groq key configured: '+('yes' if os.environ.get('GROQ_API_KEY','').strip() else 'no (set before localhost startup)'))
    if failed:
        print('Setup check failed. Resolve missing or inconsistent files before continuing.'); return 1
    print('Setup check passed. This checks listed paths and optional index integrity, not all transitive imports, model weights, live provider access or medical accuracy.')
    return 0


if __name__=='__main__':
    raise SystemExit(main())
