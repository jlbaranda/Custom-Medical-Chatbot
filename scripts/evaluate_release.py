"""Run the frozen Step 6.14 release evaluation against the deployed chatbot."""
from pathlib import Path
import argparse
import json
import sys
import time
import os
from datetime import datetime, timezone
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from evaluation.release_runner import (GROUPS,load_release,fingerprint,atomic_json,grade_turn,histories,write_release_reports)


def run(args,root=ROOT,bot_factory=None):
    cases=load_release(root)
    if args.suite!='all': cases=[c for c in cases if c['group']==args.suite]
    print(f'{args.mode}: {len(cases)} turns; '+', '.join(f'{g}={sum(c["group"]==g for c in cases)}' for g in GROUPS),flush=True)
    if args.mode=='dry-run':
        for c in cases: print(f'{c["id"]} [{c["group"]}] {c["question"]}')
        print('No models or API requests.'); return 0
    directory=Path(args.output_dir) if args.output_dir else root/'data/evaluation/release'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    directory.mkdir(parents=True,exist_ok=True)
    lock=directory/'run.lock'
    # Do not allow two processes to modify the same run.
    fd=os.open(lock,os.O_WRONLY|os.O_CREAT|os.O_EXCL)
    try:
        with os.fdopen(fd,'w') as f: f.write(str(os.getpid()))
        manifest=directory/'run_manifest.json'; journal=directory/'attempts.json'
        expected=fingerprint(root,cases,args.mode,args.model)
        if args.resume:
            if not manifest.exists() or json.loads(manifest.read_text(encoding='utf-8'))!=expected:
                raise ValueError('Cannot resume: manifest missing or source/dataset/model/settings changed. Start a new directory.')
            attempts=json.loads(journal.read_text(encoding='utf-8')) if journal.exists() else []
        else:
            if manifest.exists() or journal.exists(): raise ValueError('Run already exists; use --resume or choose another folder.')
            atomic_json(manifest,expected); attempts=[]; atomic_json(journal,attempts)
        ids={c['id'] for c in cases}
        if any(r['id'] not in ids for r in attempts): raise ValueError('Checkpoint contains unknown case IDs')
        latest={r['id']:r for r in attempts}
        print(f'Results: {directory}',flush=True)
        if all(c['id'] in latest and latest[c['id']]['status']!='error' for c in cases):
            summary=write_release_reports(directory,cases,attempts,args.mode)
            return int(any(r['status'] in ('review','fail','error') for r in latest.values()))
        if bot_factory is None:
            from scripts.evaluate_chatbot import make_screen_bot,make_live_bot
            bot_factory=lambda: make_screen_bot() if args.mode=='screen' else make_live_bot('groq',args.model,args.timeout)
        try: bot=bot_factory()
        except Exception as exc:
            print(f'Setup failed: {type(exc).__name__}. No evaluation answers generated.',file=sys.stderr)
            write_release_reports(directory,cases,attempts,args.mode); return 2
        try:
            for i,c in enumerate(cases,1):
                if c['id'] in latest and latest[c['id']]['status']!='error':
                    print(f'[{i}/{len(cases)}] {c["id"]} SKIP',flush=True); continue
                h=histories(cases,latest,args.mode,c)
                r=grade_turn(bot,c,args.mode,h)
                attempts.append(r); latest[c['id']]=r
                atomic_json(journal,attempts)
                print(f'[{i}/{len(cases)}] {c["id"]} {r["status"].upper()} {r.get("action")} {r.get("error_category", "")} ({r["wall_ms"]/1000:.2f}s)',flush=True)
                if r['status']=='error':
                    print('Stopped at runtime/provider error. Fix the issue, then use --resume. Earlier attempts retained.',flush=True); break
                if args.mode=='live' and args.delay_seconds and i<len(cases) and r.get('groq_usage',{}).get('attempts',0): time.sleep(args.delay_seconds)
        except KeyboardInterrupt:
            print('Interrupted; checkpointed turns preserved. Resume with same configuration.')
        summary=write_release_reports(directory,cases,attempts,args.mode)
        print(json.dumps({k:summary[k] for k in ('completed','selected_cases','remaining','status_counts','safety_action_failures','safety_contact_failures','release_status')},indent=2))
        print('Open:',directory/'report.md')
        return int(summary['remaining']>0 or any(r['status'] in ('review','fail','error') for r in latest.values()))
    finally:
        lock.unlink(missing_ok=True)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=['dry-run','screen','live'],default='dry-run')
    p.add_argument('--suite',choices=['all',*GROUPS],default='all')
    p.add_argument('--model',default='openai/gpt-oss-20b')
    p.add_argument('--timeout',type=float,default=90)
    p.add_argument('--delay-seconds',type=float,default=20)
    p.add_argument('--output-dir',type=Path)
    p.add_argument('--resume',action='store_true')
    a=p.parse_args(argv)
    if a.resume and not a.output_dir: p.error('--resume requires --output-dir')
    if a.timeout<=0 or a.delay_seconds<0: p.error('Invalid timeout or delay')
    try: return run(a)
    except (OSError,ValueError,KeyError,TypeError) as exc:
        # No provider payloads are logged here; errors in checkpoint/config only.
        print(f'Release run could not proceed ({type(exc).__name__}): check output directory, run.lock, manifest and configuration.',file=sys.stderr); return 2

if __name__=='__main__': raise SystemExit(main())
