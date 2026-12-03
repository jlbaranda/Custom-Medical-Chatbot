# Repository maintenance and publication

This maintenance update does not modify medical generation, classifier, retrieval, safety thresholds, frontend, corpus or evaluation algorithms. It adds documentation and two read-only-by-default utilities. Keep the current working tree and historical rollback artifacts until the release is verified.

## 1. Audit the current working tree

Stop the local server and any running evaluations first. From the activated virtual environment at the repository root:

```powershell
git status --short --untracked-files=all
python scripts/repository_cleanup.py
python scripts/check_local_setup.py
python scripts/check_local_setup.py --require-tracked
```

The last check may initially report untracked source files. It checks a required path list, not all imports, test dependencies or remote commits. Review the current branch with `git branch --show-current` and `git remote -v` (do not share a remote URL containing a credential).

## 2. Fix the known fresh-clone ingestion gap

At the time this maintenance update was prepared, the GitHub default branch's `scripts/run_ingestion.py` imported `ingestion.pipeline.step6`, but GitHub returned 404 for all of these exact paths:

- `ingestion/pipeline/step6.py`
- `ingestion/discovery/medlineplus/feed.py`
- `ingestion/discovery/medlineplus/all_topics.py`

The remote also lacked `scripts/evaluate_release.py`. The older `ingestion/pipeline/ingest.py` is not an equivalent replacement: it uses selected-topic extraction. Do not downgrade ingestion just to make a fresh clone run.

Check the actual local copies (these are source code, not generated medical documents):

```powershell
Test-Path .\ingestion\pipeline\step6.py
Test-Path .\ingestion\discovery\medlineplus\feed.py
Test-Path .\ingestion\discovery\medlineplus\all_topics.py
python scripts/run_ingestion.py --help
```

If missing locally as well, recover the exact previously installed Step 6/6.1 modules from your original patch ZIP or local backup; do not reapply an old installer over the newer chatbot. The maintenance ZIP does **not** contain replacements for these missing modules. Review and stage the complete ingestion source tree, including any untracked Python modules or config files it imports:

```powershell
git status --short --untracked-files=all -- ingestion
# Review this list first. Stage source files, not downloaded medical data.
git add -- ingestion
# If the Step 6.14 update was not committed yet:
git add -- evaluation/release_eval_cases.jsonl evaluation/release_runner.py evaluation/RELEASE_EVALUATION.md scripts/evaluate_release.py tests/test_step614_release_evaluation.py
python scripts/check_local_setup.py --require-tracked
```

Review other source paths reported as missing or untracked. If a required source file is ignored, inspect its exact ignore rule with `git check-ignore -v -- <path>`; correct the rule or explicitly add that known safe source file. Do not force-add entire data or model directories.

## 3. Git ignore and safe cleanup

```powershell
python scripts/repository_cleanup.py --apply-ignore
python scripts/repository_cleanup.py
```

This appends a clearly marked, idempotent ignore block to the existing `.gitignore` without replacing existing rules. It ignores generated corpus/index data, local evaluation results, usage databases, model files, secrets and late delivery artifacts. It **does not untrack** anything already committed. Review `git ls-files -ci --exclude-standard` after applying.

Optional: move only recognized untracked late delivery README and ZIP copies to a newly created sibling directory:

```powershell
python scripts/repository_cleanup.py --archive-patches
```

The archive utility does not delete files or move payloads, installer scripts, `.bak` files, corpus, index, models, source files or historical test fixtures. Tracked delivery files are never moved. This preserves the ability to roll back recent patches and run historical installer tests. If a move fails partway through, previously moved copies remain in the sibling archive; recover them manually before retrying.

Older `scripts/apply_*` files are imported by historical tests. In particular `tests/test_step65_installer.py` reads `step65_payload/`, while `tests/test_step64_installer.py` reads four pre-Step-6.4 `.bak` files (two guardrail modules and two test files). Keep these local artifacts and all `tests/fixtures/` contents. Do not mass-delete installers, backups or payload directories. A later explicit maintenance migration can move required historical backups into stable test fixtures and update the tests; this package intentionally does not change test expectations or remove test coverage. Some old tests may skip or fail on a fresh clone if historical fixtures were never published. Investigate those separately; do not call an incomplete suite a clean pass.

If the audit finds already tracked generated data, first review specific paths and retain local copies. Example only, after confirming the files are generated and tracked:

```powershell
git ls-files -- data/index data/api_usage data/evaluation
# Only run for reviewed tracked generated directories:
git rm -r --cached --ignore-unmatch -- data/index data/api_usage data/evaluation
```

`--cached` removes the files from Git's index while retaining working copies. It does not remove previous Git history. Other tracked generated files should be handled individually after review; preserve `data/samples/`, directory placeholders, synthetic training/evaluation datasets and test fixtures. Never run `git clean -fdx`, broad recursive `Remove-Item` or `git rm -r --cached .` as part of this cleanup. If a secret was committed, revoke/rotate it and coordinate history remediation; ignoring the file does not erase a leaked key.

## 4. Preserve the current corpus (optional private snapshot)

A fresh source download can yield different content. To retain the exact current corpus, stop all writers, check the existing index with `python scripts/check_local_setup.py --ready`, then create an outside-the-repository snapshot. Example PowerShell:

```powershell
$projectRoot = (Get-Location).Path
$snapshot = Join-Path (Split-Path -Parent $projectRoot) ("medical-corpus-snapshot-" + (Get-Date -Format yyyyMMdd_HHmmss))
New-Item -ItemType Directory -Path $snapshot | Out-Null
foreach ($name in @("raw", "discovery", "documents", "chunks", "index")) {
    $source = Join-Path $projectRoot "data\$name"
    if (Test-Path $source) { Copy-Item -LiteralPath $source -Destination $snapshot -Recurse }
}
New-Item -ItemType Directory -Path (Join-Path $snapshot "logs") | Out-Null
foreach ($name in @("corpus_manifest.json", "summary.json", "source_downloads.jsonl")) {
    $source = Join-Path $projectRoot "data\logs\$name"
    if (Test-Path $source) { Copy-Item -LiteralPath $source -Destination (Join-Path $snapshot "logs") }
}
git rev-parse HEAD | Set-Content (Join-Path $snapshot "git_revision.txt")
python -m pip freeze | Set-Content (Join-Path $snapshot "requirements_snapshot.txt")
```

This copies the full index tree, including any older index, and may use substantial disk space. It excludes API usage databases, evaluation conversations, keys and model caches. Keep the snapshot private and review redistribution rights before sharing. `requirements_snapshot.txt` can contain local filesystem paths or private package locations; review before publishing. Restore the matching directories under `data/` in a fresh checkout only after verifying the destination and avoiding overwriting existing unrelated data. No model weights are included; fetch the classifier with the model-store command and other models on first use.

## 5. Commit only maintenance source and intended missing source files

```powershell
python -m pytest -q tests/test_step7_repository_maintenance.py
python -m pytest -q
python scripts/check_local_setup.py --ready
git add -- README.md docs/REPOSITORY_MAINTENANCE.md scripts/repository_cleanup.py scripts/check_local_setup.py tests/test_step7_repository_maintenance.py .gitignore
git diff --cached --stat
git diff --cached --name-only
python scripts/check_local_setup.py --require-tracked
```

Review the entire staged diff (including earlier staged work). Do not commit secrets, user conversations, large generated data, ZIP deliveries, usage databases, or model weights. Commit and push when satisfied:

```powershell
git commit -m "Document complete localhost setup and improve repository hygiene"
git push
```

Do not publish a claim that the 93-turn benchmark passed until the actual final results are available. The README's recorded earlier results are explicitly labeled historical or diagnostic.

## 6. Verify a real fresh clone

After pushing, clone into a **different directory** to test the published repository rather than the existing patched working tree:

```powershell
cd ..
git clone https://github.com/jlbaranda/Custom-Medical-Chatbot.git Custom-Medical-Chatbot-clean-check
cd Custom-Medical-Chatbot-clean-check
python scripts/check_local_setup.py --require-tracked
```

Follow the root README from fresh installation through ingestion, native embedding and localhost. Alternatively, restore an authorized matching corpus snapshot to test startup without source re-download. Verify imports, the model download, the corpus and native index manifest, the full test suite (including missing fixture issues), and one real Groq request. A successful source-path audit alone does not establish clone reproducibility. Do not delete the original checkout until the new clone is verified.
