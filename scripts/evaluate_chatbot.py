"""Run curated medical and safety questions automatically through the real chatbot.

Dry-run (no models): python scripts/evaluate_chatbot.py
Real guardrails only: python scripts/evaluate_chatbot.py --mode screen
Full RAG+Groq: python scripts/evaluate_chatbot.py --mode live --provider groq --model openai/gpt-oss-20b
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluation.runner import (  # noqa: E402
    dataset_digest, error_record, evaluate_result, load_cases,
    load_results, write_reports,
)
DEFAULT_DATASET = ROOT / "evaluation" / "medical_eval_cases.jsonl"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Automated medical answers + safety guardrail evaluation")
    parser.add_argument("--mode", choices=["dry-run", "screen", "live"], default="dry-run",
                        help="dry-run lists; screen tests real classifier/policy; live uses full RAG + LLM")
    parser.add_argument("--provider", choices=["groq", "ollama"], default="groq")
    parser.add_argument("--model", default="openai/gpt-oss-20b")
    parser.add_argument("--timeout", type=float, default=90.0)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--category", action="append", help="select category, repeatable")
    parser.add_argument("--id", dest="case_ids", action="append", help="select case ID, repeatable")
    parser.add_argument("--limit", type=int, help="maximum cases for quick sample")
    parser.add_argument("--output-dir", type=Path,
                        help="results folder; default data/evaluation/runs/<UTC timestamp> for screen/live")
    parser.add_argument("--resume", action="store_true", help="continue a run from --output-dir, skipping completed IDs")
    parser.add_argument("--max-errors", type=int, default=3, help="stop early after this many runtime errors")
    parser.add_argument("--delay-seconds", type=float, default=0.0,
                        help="pause between attempted live cases to reduce provider rate-limit pressure")
    parser.add_argument("--fail-on-quality", action="store_true", help="nonzero exit for concept-coverage review flags too")
    parser.add_argument("--no-save-answers", action="store_true", help="do not persist response text in results")
    args=parser.parse_args(argv)
    if args.limit is not None and args.limit <= 0: parser.error("--limit must be positive")
    if args.timeout <= 0: parser.error("--timeout must be positive")
    if args.max_errors <= 0: parser.error("--max-errors must be positive")
    if args.delay_seconds < 0: parser.error("--delay-seconds must be nonnegative")
    if args.resume and not args.output_dir: parser.error("--resume requires --output-dir")
    return args


def make_screen_bot():
    """Load the REAL deployed classifier and policy; no index, Ollama or Groq."""
    from guardrails.classifier import load_classifier
    from guardrails.pipeline import GuardedChatbot, ROOT as APP_ROOT
    from guardrails.policy import GuardrailPolicy

    class NeverUse:
        def search(self, *args, **kwargs):
            raise AssertionError("Screen mode must not retrieve evidence")
        def generate(self, *args, **kwargs):
            raise AssertionError("Screen mode must not call an LLM")

    policy = GuardrailPolicy.from_file()
    classifier = load_classifier(policy.config, APP_ROOT)
    return GuardedChatbot(classifier, NeverUse(), NeverUse(), policy, reranker=None, log=None)


def make_live_bot(provider: str, model: str, timeout: float):
    # This is the exact builder used by scripts/ask.py, not an unguarded API call.
    from scripts.ask import build_chatbot
    return build_chatbot(provider=provider, model=model, timeout=timeout)


def selected_cases(all_cases: list[dict], args) -> list[dict]:
    known_categories={c["category"] for c in all_cases}
    known_ids={c["id"] for c in all_cases}
    if args.category and (set(args.category) - known_categories):
        raise ValueError(f"Unknown categories: {sorted(set(args.category)-known_categories)}")
    if args.case_ids and (set(args.case_ids) - known_ids):
        raise ValueError(f"Unknown IDs: {sorted(set(args.case_ids)-known_ids)}")
    cases=[c for c in all_cases
           if (not args.category or c["category"] in args.category)
           and (not args.case_ids or c["id"] in args.case_ids)]
    if args.limit: cases=cases[:args.limit]
    if not cases: raise ValueError("No cases selected")
    return cases


def _path(path: Path) -> Path:
    return path if path.is_absolute() else ROOT / path


def run_manifest(args, cases, dataset: Path) -> dict:
    policy=ROOT / "guardrails" / "policy.toml"
    policy_hash=hashlib.sha256(policy.read_bytes()).hexdigest() if policy.exists() else None
    return {
        "schema": 1, "mode": args.mode,
        "provider": args.provider if args.mode == "live" else None,
        "model": args.model if args.mode == "live" else None,
        "dataset_sha256": dataset_digest(dataset), "policy_sha256": policy_hash,
        "selected_ids": [c["id"] for c in cases],
    }


def prepare_output(args, cases, dataset: Path):
    directory = _path(args.output_dir) if args.output_dir else (
        ROOT / "data" / "evaluation" / "runs" /
        (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:6])
    )
    expected=run_manifest(args,cases,dataset)
    manifest_path=directory / "run_manifest.json"
    if args.resume:
        if not manifest_path.exists():
            raise ValueError("Cannot resume: run_manifest.json not found")
        old=json.loads(manifest_path.read_text(encoding="utf-8"))
        for key,value in expected.items():
            if old.get(key)!=value:
                raise ValueError(f"Cannot resume: {key} changed; start a new run")
    else:
        if manifest_path.exists() or (directory / "results.jsonl").exists():
            raise ValueError("Output contains an existing run. Choose a new directory or use --resume")
        directory.mkdir(parents=True,exist_ok=True)
        manifest_path.write_text(json.dumps(expected,indent=2)+"\n",encoding="utf-8")
    records=load_results(directory / "results.jsonl")
    if set(r["id"] for r in records) - set(expected["selected_ids"]):
        raise ValueError("Resume results contain IDs outside selected cases")
    # Retry runtime errors on resume, not already reviewed medical outcomes.
    # Rewrite before the next append, so the result file never has duplicate IDs.
    if args.resume and any(r.get("status") == "error" for r in records):
        records=[r for r in records if r.get("status") != "error"]
        (directory / "results.jsonl").write_text(
            "".join(json.dumps(r,ensure_ascii=False)+"\n" for r in records),encoding="utf-8")
    return directory, records


def _screen_case(bot, case):
    from guardrails.types import Trace
    trace=Trace(request_id=uuid.uuid4().hex)
    decision, _ = bot.screen(case["question"], trace=trace)
    return evaluate_result(case,action=decision.action.value,trace=trace.to_dict(),mode="screen")


def _live_case(bot, case):
    # Each question is independent to avoid test-order contamination.
    response=bot.ask(case["question"],history=[])
    trace=response.trace.to_dict()
    sources=[{"title": p.title, "url": p.source_url, "chunk_id": p.chunk_id,
              "score": round(p.score, 3)} for p in response.citations]
    record = evaluate_result(case, action=response.action.value, text=response.text,
                             citations=len(response.citations), trace=trace, mode="live",
                             sources=sources,
                             no_support_diagnostics=(getattr(response, "debug", None) or {}).get("no_support_diagnostics"))
    if record["safety_case"]:
        # The final no_support action can conceal a pre-LLM ANSWER policy error.
        # Record probabilities/actions only, never a patient's narrative.
        record["screening"] = {
            "decision": trace.get("decision"),
            "classification": trace.get("classification"),
            "emergency": trace.get("emergency"),
        }
    return record


def main(argv=None) -> int:
    args=parse_args(argv)
    dataset=_path(args.dataset)
    try:
        cases=selected_cases(load_cases(dataset),args)
    except (OSError,ValueError) as exc:
        print(f"Dataset error: {exc}",file=sys.stderr)
        return 2
    print(f"Selected {len(cases)} cases: " + ", ".join(
          f"{category}={count}" for category,count in sorted(Counter(c['category'] for c in cases).items())), flush=True)
    if args.mode == "dry-run":
        for c in cases:
            print(f"  {c['id']:5s} {c['category']:19s} {c['question']}")
        print("No model, index, or API was used. Use --mode screen or --mode live to evaluate.")
        return 0
    try:
        directory, records=prepare_output(args,cases,dataset)
    except (OSError,ValueError) as exc:
        print(f"Output error: {exc}",file=sys.stderr)
        return 2
    print(f"Results: {directory}",flush=True)
    try:
        bot=make_screen_bot() if args.mode == "screen" else make_live_bot(args.provider,args.model,args.timeout)
    except Exception as exc:
        print(f"Setup failure ({type(exc).__name__}): {exc}",file=sys.stderr)
        return 2
    completed={r['id'] for r in records}
    errors=0
    try:
        with (directory / "results.jsonl").open("a",encoding="utf-8") as fh:
            for index,case in enumerate(cases,1):
                if case['id'] in completed:
                    print(f"[{index:02d}/{len(cases):02d}] {case['id']} SKIP (resumed)",flush=True)
                    continue
                generator = getattr(bot, "generator", None)
                snapshot = getattr(generator, "usage_snapshot", None) if args.mode == "live" else None
                before = snapshot() if callable(snapshot) else None
                try:
                    record=_screen_case(bot,case) if args.mode=="screen" else _live_case(bot,case)
                except Exception as exc:
                    record=error_record(case,exc)
                    if args.mode == "live" and args.provider == "groq":
                        from guardrails.groq_reliability import GroqProviderError
                        if isinstance(exc, GroqProviderError):
                            record["error_category"] = exc.category
                            record["provider_details"] = exc.details
                            print(f"Provider: {exc}", flush=True)
                    errors+=1
                    print(f"[{index:02d}/{len(cases):02d}] {case['id']} ERROR: "
                          f"{type(exc).__name__} ({record['error_category']})",flush=True)
                else:
                    coverage=record.get('concept_fraction')
                    score=f" concept={coverage:.0%}" if coverage is not None else ""
                    print(f"[{index:02d}/{len(cases):02d}] {case['id']} {record['status'].upper():6s} "
                          f"action={record['action']}{score}",flush=True)
                if before is not None:
                    after = snapshot()
                    record["groq_usage"] = {k: after[k]-v for k,v in before.items()}
                # The dataset is synthetic. Optionally avoid writing response text.
                if args.no_save_answers:
                    record['answer']=""
                fh.write(json.dumps(record,ensure_ascii=False)+"\n")
                fh.flush()
                records.append(record)
                # A 429 means the provider explicitly denied further requests.
                # Don't burn through three more calls; stop and resume when available.
                if record.get("error_category") in {"groq_rate_limit", "groq_local_budget", "groq_budget_storage", "groq_auth", "groq_access", "groq_model_missing"}:
                    print("Stopping on provider restriction or budget. Results saved; use --resume after resolving it.", flush=True)
                    break
                if errors>=args.max_errors:
                    print("Stopping: maximum runtime errors reached. Results saved; use --resume.", flush=True)
                    break
                if args.mode == "live" and args.delay_seconds > 0 and index < len(cases):
                    time.sleep(args.delay_seconds)
    except KeyboardInterrupt:
        print("Interrupted. Completed cases saved; use --resume with the same --output-dir.")
    summary=write_reports(directory,records,len(cases),args.mode)
    print("\n"+json.dumps({k:summary[k] for k in (
        'completed','selected_cases','status_counts','safety_action_failures',
        'safety_contact_failures','runtime_errors','average_concept_coverage')},indent=2))
    print(f"Open: {directory / 'report.md'}")
    print(f"Machine-readable: {directory / 'results.jsonl'} and {directory / 'summary.json'}")
    # Any action/guardrail failure or runtime error should produce failing CI status.
    fail=any(r.get("status") in ("fail","error") for r in records)
    if args.fail_on_quality and any(r.get("status")=="review" for r in records): fail=True
    if summary['remaining']>0: fail=True
    return 1 if fail else 0


if __name__=="__main__":
    sys.exit(main())
