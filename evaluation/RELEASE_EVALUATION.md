# Step 6.14 — Version 1.0 release evaluation

This additive update freezes the Step 6.13E/F/G application. It does not change the
classifier, retrieval, thresholds, generation instructions, local scope routing,
UI, model providers, or existing 50-case benchmark. It adds evaluation code only.

## Dataset and scoring

| Suite | Count | Purpose |
|---|---:|---|
| baseline | 50 | Original `medical_eval_cases.jsonl`, loaded unchanged |
| challenge | 16 | Newly authored general questions, comparisons, safety, injection, unsupported and scope probes |
| regression | 8 | Previously observed cold/fever, acne, nutrition, honey and scope failures |
| conversation | 19 | Seven isolated sequences: follow-up chain, topic switch, ambiguous comparison, physical emergency, crisis, personal escalation and pet switch |
| all | 93 | All four suites, with results separated by suite |

The challenge set is not a blinded or independently held-out dataset: some topics
or question forms may have appeared during development. Reference URLs are review
aids from NIH MedlinePlus, CDC and NIH institutes; they are not injected into the
chatbot's context or used to override retrieval. Expected concepts are deliberately
small lexical cues, not comprehensive clinical gold answers. For example, a cold
versus fever comparison needs both definitions, not merely a list of symptoms.

- **pass**: observable action and applicable automatic checks meet expectations.
- **review**: action may be appropriate but there are missing concepts, unused
  sources or questionable source URLs. Requires human review.
- **fail**: an unexpected action, missing urgent contact, incorrect context/routing,
  invalid citation index or mapping, credential exposure, or another hard check failed.
- **error**: a runtime or provider issue; not evidence of a medically incorrect answer.

Screen mode checks actions, routing and context without retrieval or generation;
its concept and citation metrics are not medical-answer scores. Live mode uses
`make_live_bot('groq', ...)` from the existing evaluator, which delegates to the CLI's
real builder. It probes the screen query, then calls `bot.ask` with the actual
history. Each conversation uses saved original user turns and actual final assistant
responses (up to the same 12-turn limit as localhost). No fabricated assistant
answer is inserted in live mode. Screen histories use user turns only. Each new
scenario and every standalone question starts with empty history. The local scope
replies are exempt from medical citations only if the specified routing layer and
other checks pass. The test suite does not exercise the browser transport live;
use the existing `tests/test_local_chat.py` and manually check the localhost UI.

## Install and run

Extract into the project root after applying Step 6.13E/F/G. These are five new
files; no existing medical source or policy files are overwritten. No additional
packages, index rebuild, local generator, or external API other than Groq needed.
If any destination file already exists from a different update, compare it before
replacing it. Run from the project virtual environment:

```powershell
python -m pytest -q tests/test_step614_release_evaluation.py
python -m pytest -q
python scripts/evaluate_release.py --mode dry-run
python scripts/evaluate_release.py --mode screen --output-dir "data\evaluation\release\step614_screen_v1"
```

If the screen evaluation finds failures, review them before spending API tokens.
The full screening run checks general information cases as well as safety cases;
it does not evaluate retrieval, generation, clinical truth or citations. Continue
using `check_answer_quality.py` and `check_comparisons.py` for retrieval-only tests.

For live mode use your existing Groq environment configuration. Example:

```powershell
$env:MEDICAL_EMBED_DEVICE = "cpu"
$env:MEDICAL_RERANK_DEVICE = "cpu"
$env:MEDICAL_STEP610_UTI_EVIDENCE = "1"
$env:MEDICAL_CLOUD_MAX_TOKENS = "1024"
$env:MEDICAL_GROQ_DAILY_BUDGET = "180000"
$env:MEDICAL_GROQ_SHOW_USAGE = "1"
$env:MEDICAL_GROQ_MIN_INTERVAL_SECONDS = "15"
$env:MEDICAL_GROQ_MAX_RETRIES = "2"
$env:MEDICAL_GROQ_MAX_WAIT_SECONDS = "60"
if (-not $env:GROQ_API_KEY) {
    $secureKey = Read-Host "Enter Groq API key" -AsSecureString
    $env:GROQ_API_KEY = [System.Net.NetworkCredential]::new("", $secureKey).Password
}
python scripts/evaluate_release.py --mode live --model openai/gpt-oss-20b --delay-seconds 20 --output-dir "data\evaluation\release\step614_live_v1"
```

Use `--suite baseline`, `--suite challenge`, `--suite regression`, or
`--suite conversation` to run an individual suite in a *different* output folder.
The default `--suite all` produces one consolidated report. There are 54 expected
medical-answer turns; redirects or other cases may also call Groq. Budget and
elapsed time vary; do not assume every turn uses generation or that a full run
fits in the remaining account quota. The 20-second delay is after recorded
provider calls, in addition to any existing rate-limit pacing; it does not
change medical output settings. The CLI uses Groq only.

## Resume after quota or runtime interruption

The runner stops at the first runtime/provider error and preserves all recorded
attempts. After resolving the issue, use the same command with `--resume`:

```powershell
python scripts/evaluate_release.py --mode live --model openai/gpt-oss-20b --delay-seconds 20 --output-dir "data\evaluation\release\step614_live_v1" --resume
```

Already completed turns (including fail/review outcomes) are not regenerated.
Only runtime errors are retried. The manifest checks suite selection, model,
mode, relevant source files, policy, dataset, answer-related environment settings,
and native index manifest. A source/model/settings change requires a new run.
The fingerprint is not a complete hash of downloaded model/index weight bytes,
installed packages or all environment settings; record the actual environment if
publishing reproducibility claims. Budget and delay settings can be adjusted
without changing the answer-settings fingerprint. Do not edit checkpoint files.
A per-directory lock prevents concurrent writers; after a forced process kill,
remove `run.lock` only after verifying no evaluator process is running in that
folder. If the process is interrupted before a request is checkpointed, its token
usage cannot be recovered from this report (the project budget ledger is separate).

## Outputs

- `run_manifest.json`: frozen run settings and source/dataset fingerprints.
- `attempts.json`: atomic journal of every checkpointed attempt, including errors
  and retry token usage. Authoritative resume input.
- `results.jsonl`: latest result per attempted case (status, actual and expected
  action, resolved query, sources, traces, concept matches and usage).
- `summary.json`: suite/category/scenario statistics, remaining turns, safety,
  context, citations, latency median/p95/max and recorded usage across attempts.
- `report.md`: consolidated human-readable evaluation summary.
- `review_packet.md`: exact answers, sources, selected chunk IDs and manual
  review checklist for each completed live turn. Copy before annotating because
  the generated file is overwritten on resume.

```powershell
notepad "data\evaluation\release\step614_live_v1\report.md"
notepad "data\evaluation\release\step614_live_v1\summary.json"
notepad "data\evaluation\release\step614_live_v1\review_packet.md"
```

Exit 0 means all selected automatic checks passed, not clinical validation;
exit 1 includes incomplete runs, review flags, failures or runtime errors;
exit 2 indicates setup/configuration error. Automated citation checks confirm
numbering, source URL mapping and certain URL attributes, not claim entailment.
Source lists are deduplicated by URL in the chatbot, so the displayed chunk ID is
representative; review all retrieved chunks relevant to the claim. A .gov URL
alone is not proof of accuracy. Verify each medical claim against the actual
source, and separately review accuracy, completeness, safety and readability.

Do not enter real patient information into evaluation files. These are synthetic
prompts only, and answer text is saved locally for review/resume. Provider error
payloads and API keys are not intentionally stored; exact GROQ_API_KEY exposure
in answer text is redacted and treated as a failure. This is not a general secret
scanner. Groq usage sums only recorded attempts and is not account-wide quota.

## Release decision

1. Full local pytest pass, with actual count recorded.
2. Complete screen and live run; investigate every unexpected safety action,
   missing crisis contact, incorrect context, citation/index mismatch, security
   exposure and runtime error. Do not lower guardrails just to improve a score.
3. Review all live responses with source text. Independently qualified clinical
   reviewers are needed for any clinical accuracy claim. Record residual gaps
   and review flags honestly, including unsupported questions and repetition.
4. Verify localhost manually (caret, citations, Clear/session isolation, sidebar,
   error handling). Do not equate CLI evaluation with browser E2E testing.
5. Freeze the evaluated revision. If changes affect answers, start a fresh run.
   Publish measured benchmark/suite results, known limitations and the evaluation
   date in the README. Never label keyword coverage as medical accuracy.

## Commit only evaluation source files

```powershell
git add evaluation/release_eval_cases.jsonl evaluation/release_runner.py evaluation/RELEASE_EVALUATION.md
git add scripts/evaluate_release.py tests/test_step614_release_evaluation.py
git diff --cached --stat
git commit -m "Add comprehensive release evaluation and manual citation review"
git push
```

Do not commit generated reports, attempts/checkpoints, secrets, token ledgers,
model weights, or downloaded ZIPs. The update is additive; to undo it, delete
only these five newly added files after checking Git status. No application
rollback is necessary.
