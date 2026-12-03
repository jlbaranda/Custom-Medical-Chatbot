# Custom Medical Chatbot

A research and portfolio prototype for **source-grounded general medical information**. The application combines a fine-tuned biomedical safety classifier, semantic retrieval over a locally built medical corpus, cross-encoder reranking, structured cloud generation, and claim-level citation checks. A terminal-style web interface runs locally with FastAPI.

The supported deployment uses **Groq (`openai/gpt-oss-20b`) for generation** and local CPU inference for the biomedical models. No Ollama server, local Qwen generator, or separate vector database is needed for this setup.

> **Intended use:** Educational medical information only. Not a diagnostic tool, medical device, treatment recommendation system, or emergency service. It can produce incomplete or incorrect answers. Automated checks do not establish clinical accuracy. Do not enter real patient data or rely on this prototype for medical decisions.

## Architecture

```mermaid
flowchart TD
    A[MedlinePlus English health-topic XML] --> B[Discover allowlisted medical resources]
    B --> C[Download summaries and selected HTML/PDF sources]
    C --> D[Clean documents and split into overlapping chunks]
    D --> E[Native PubMedBERT embeddings and metadata]
    U[Localhost or CLI user question] --> S[Privacy redaction, emergency and policy checks]
    S -->|Eligible general information| Q[Resolve educational context and retrieve]
    E --> Q
    Q --> R[MedCPT relevance gate and topic-specific evidence]
    R -->|Qualifying evidence| G[Groq structured medical claims]
    G --> V[Grounding, numerical, citation and output safety checks]
    V --> W[Final cited response]
    S -->|Emergency, refusal or local scope response| W
    R -->|Insufficient evidence| N[Safe no-support response]
    V -->|No verified answer| N
```

| Component | Implementation |
|---|---|
| Medical safety classifier | Fine-tuned `guardrail-biomedbert-v2`, distributed through a GitHub release |
| Semantic embeddings | [`NeuML/pubmedbert-base-embeddings`](https://huggingface.co/NeuML/pubmedbert-base-embeddings), pinned revision `b79526d6ef3645e0df4530322e266f24c829f5ef` |
| Vector index | NumPy float32, L2-normalized, 768 dimensions, cosine similarity, checksummed metadata |
| Reranker | [`ncbi/MedCPT-Cross-Encoder`](https://huggingface.co/ncbi/MedCPT-Cross-Encoder), CPU, relevance threshold 9.5 for general answers |
| Generation | Groq `openai/gpt-oss-20b`, structured claims and source IDs |
| Application | Python, FastAPI, Uvicorn, HTML/CSS/JavaScript |
| Evaluation | pytest, original 50-case benchmark, 93-turn release evaluator and manual citation review |

Comparison questions retrieve evidence for each named medical topic independently. The chatbot supports common educational follow-ups, conservative source-supported answer recovery, veterinary scope handling, and local identity responses. Groq reliability includes bounded retries, local budget tracking and observed provider quota readings. Safety logic and verification are heuristic; they do not guarantee safe or factual output.

## Quick navigation

- [Fresh installation](#fresh-installation-windows-powershell)
- [Build the corpus and embeddings](#3-build-the-medical-corpus-and-vector-index)
- [Start localhost](#5-configure-groq-and-start-localhost)
- [Daily startup](#daily-startup-existing-installation)
- [Evaluation](#evaluation-and-verification)
- [Data and reproducibility](#medical-data-and-reproducibility)
- [Repository maintenance](docs/REPOSITORY_MAINTENANCE.md)

## Fresh installation (Windows PowerShell)

### 1. Clone and check source completeness

Install Git and 64-bit Python 3.12. A machine with approximately 16 GB RAM is a reasonable CPU development environment; actual RAM and disk needs depend on the corpus and packages. Internet access is required to download the medical sources, model assets and dependencies, and to use Groq.

```powershell
git clone https://github.com/jlbaranda/Custom-Medical-Chatbot.git
cd Custom-Medical-Chatbot
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python --version
python scripts/check_local_setup.py --require-tracked
```

**Stop if the setup check reports missing sources.** In particular, the current ingestion entry point imports `ingestion/pipeline/step6.py`, which requires the expanded MedlinePlus ingestion implementation. The full source tree must be published before a fresh clone can reproduce the corpus. See [maintainer instructions](docs/REPOSITORY_MAINTENANCE.md). A preflight pass checks listed paths, not every transitive import.

If activation is blocked, use `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` in this PowerShell session, then activate again. Alternatively invoke `.\.venv\Scripts\python.exe` directly instead of `python` in commands below.

### 2. Install dependencies and the trained classifier

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -r requirements-localhost.txt
python -m pip check
python -m guardrails.model_store guardrail-biomedbert-v2
Test-Path .\models\guardrail-biomedbert-v2
```

The classifier downloader uses `guardrails/models_manifest.json` and checks the archive's SHA-256 before installation. The default BioMedBERT archive is about 408 MB. Check that the command reports `ok` and `Test-Path` returns `True`. No model training is required. PubMedBERT and MedCPT download automatically when first needed; model inference is local. A Hugging Face token is not required for these public models, but unauthenticated downloads may be rate limited.

### 3. Build the medical corpus and vector index

First set CPU inference parameters:

```powershell
$env:MEDICAL_EMBED_DEVICE = "cpu"
$env:MEDICAL_EMBED_BATCH_SIZE = "8"
$env:MEDICAL_RERANK_DEVICE = "cpu"
$env:MEDICAL_STEP610_UTI_EVIDENCE = "1"
```

**For a fresh installation with no corpus:**

```powershell
python scripts/run_ingestion.py --help
python scripts/run_ingestion.py --download-linked --max-linked-pages 100
```

The Step 6 ingestion default includes all available English MedlinePlus topics with summaries, rather than only the original ten starter topics. `--download-linked` adds approved external medical articles; `--max-linked-pages 100` limits this run to 100 linked candidates. These are candidate attempts, not 100 guaranteed successful downloads. Ingestion writes the cleaned documents, chunks, topic catalog and logs. Use the help output to confirm flags on the installed revision. The command is the recommended broad starting configuration, not a guarantee of the exact historical corpus.

To broaden the external corpus, repeat ingestion with a deliberately chosen larger page budget, or prioritize additional relevant topics. Example of an optional focused run (retains the English summaries):

```powershell
python scripts/run_ingestion.py --download-linked --focus-only --focus-topics "Kidney Stones,Stroke" --max-linked-pages 40
```

The focus flags require the Step 6.1 implementation. Use only names present in the downloaded topic catalog. Review the source download log after each run. No recursive unrestricted scraping or bypass of access restrictions is intended. The corpus is not every page on every government health site.

Inspect the generated data before embedding:

```powershell
Get-Item .\data\chunks\chunks.jsonl
Get-Content .\data\logs\corpus_manifest.json
Get-Content .\data\logs\summary.json
python -c "import json; from pathlib import Path; p=Path('data/chunks/chunks.jsonl'); rows=[json.loads(x) for x in p.open(encoding='utf-8-sig') if x.strip()]; print('Chunks:',len(rows)); print('Sources:',len({x['source_url'] for x in rows if x.get('source_url')}))"
```

If you already have your full `data/chunks/chunks.jsonl` and topic catalog from a previous run, **reuse them instead of re-downloading the corpus**. Existing trusted documents can be preserved by the ingestion pipeline. See the snapshot instructions below for reproducing the exact historical corpus.

Embed **every chunk in the current chunks file** (not just the top retrieval results):

```powershell
python scripts/build_rag_index.py --device cpu --batch-size 8
```

The builder downloads the pinned PubMedBERT model and creates:

```text
data/index/pubmedbert_native/
  embeddings.npy     # one 768-dimensional vector per chunk
  metadata.jsonl     # corresponding source text and metadata
  manifest.json      # model specification, chunk count, SHA-256 checksums
```

The build is published only after all batches succeed. If memory is limited, use `--batch-size 4` or `--batch-size 2`. Never point the native retriever at an old Ollama-generated index. The index loader checks the manifest, file hashes and normalized vectors.

### 4. Verify the local data and retrieval

```powershell
python scripts/check_local_setup.py --ready
python scripts/test_pubmedbert_retrieval.py
python scripts/test_reranking.py
python scripts/check_comparisons.py
```

The setup checker compares the native index metadata to the current source chunks. The retrieval tests may download the required Hugging Face model assets on first use, but do not require Groq. The corpus catalog is important for broader topic and comparison recognition.

If the index directory already exists and the corpus has changed, stop the chatbot and move the **whole** index to an outside backup before rebuilding:

```powershell
$backup = Join-Path (Split-Path -Parent (Get-Location).Path) ("pubmedbert_native_backup_" + (Get-Date -Format yyyyMMdd_HHmmss))
Move-Item -LiteralPath .\data\index\pubmedbert_native -Destination $backup
python scripts/build_rag_index.py --device cpu --batch-size 8
python scripts/check_local_setup.py --ready
```

Do not use `--clean-generated` during ordinary startup. That flag is for an intentional corpus rebuild and can remove existing downloaded/cleaned data. Back up the corpus first. A new ingestion changes the index's expected inputs and requires re-embedding and renewed evaluation.

### 5. Configure Groq and start localhost

Create your own Groq API key at [console.groq.com/keys](https://console.groq.com/keys). Keep it outside Git, screenshots and logs. The following settings are a CPU/Groq development example, not guaranteed account limits.

```powershell
$env:MEDICAL_EMBED_DEVICE = "cpu"
$env:MEDICAL_RERANK_DEVICE = "cpu"
$env:MEDICAL_STEP610_UTI_EVIDENCE = "1"
$env:MEDICAL_CLOUD_MAX_TOKENS = "1024"
$env:MEDICAL_GROQ_DAILY_BUDGET = "180000"
$env:MEDICAL_GROQ_SHOW_USAGE = "1"
$env:MEDICAL_GROQ_MAX_RETRIES = "2"
$env:MEDICAL_GROQ_MAX_WAIT_SECONDS = "60"
$env:MEDICAL_GROQ_MIN_INTERVAL_SECONDS = "15"
if (-not $env:GROQ_API_KEY) {
    $secureKey = Read-Host "Enter Groq API key" -AsSecureString
    $env:GROQ_API_KEY = [System.Net.NetworkCredential]::new("", $secureKey).Password
    Remove-Variable secureKey
}
python scripts/run_web.py --model openai/gpt-oss-20b
```

Open **[http://127.0.0.1:8000](http://127.0.0.1:8000)** if the browser does not open automatically. The server listens on loopback only. Type a medical question after `you>` and press Enter; the answer appears after `medbot>`. The token sidebar can be collapsed, and Clear resets the current conversation. Stop the server with `Ctrl+C`.

The `180000` budget is a local application-side UTC-day cap; use a value appropriate for your account. It is not a promise that Groq grants that many tokens. The sidebar distinguishes application usage from provider observations, which may be stale. Rate limits still apply. There is no local LLM fallback in the supported configuration.

Optional server commands:

```powershell
python scripts/run_web.py --port 8001 --no-browser
python scripts/run_web.py --model openai/gpt-oss-120b
```

The alternative model may have different availability, latency, quota and answer quality; evaluate separately.

## Daily startup (existing installation)

After the initial installation, do not repeat ingestion, embedding, model downloads or dependency installation every time. Open PowerShell in the project root, activate the virtual environment, set the environment variables from [step 5](#5-configure-groq-and-start-localhost), and start the server:

```powershell
.\.venv\Scripts\Activate.ps1
# Set the step 5 environment variables and Groq key in each new shell.
python scripts/run_web.py --model openai/gpt-oss-20b
```

If using the same configured PowerShell session, only the last command is necessary. Environment variables set with `$env:` are session-specific.

### CLI and diagnostics

```powershell
python scripts/ask.py --provider groq --model openai/gpt-oss-20b "What causes acne?"
python scripts/ask.py --provider groq --model openai/gpt-oss-20b --debug --trace "What are the differences between a cold and a fever?"
python scripts/ask.py --provider groq --model openai/gpt-oss-20b --chat
```

Always specify `--provider groq` in the CLI; the historical CLI default can still select Ollama. Older experimental scripts are not part of the supported localhost setup. Avoid sharing debug output containing sensitive information. Example prompts: `What are the symptoms of asthma?`, `Compare asthma and pneumonia`, `What are its symptoms?` after establishing a single condition, and `What foods are good for people with asthma?`.

## Medical data and reproducibility

| Directory/file | Purpose |
|---|---|
| `data/raw/` | Downloaded MedlinePlus XML |
| `data/discovery/` | Topic aliases, approved source candidates, discovery artifacts |
| `data/discovery/medlineplus/topic_catalog.json` | Expanded medical topic names and aliases |
| `data/documents/` | Cleaned medical documents with provenance |
| `data/chunks/chunks.jsonl` | Full generated text chunks, title, publisher, URL and IDs |
| `data/index/pubmedbert_native/` | Embedded corpus, native metadata and checksummed manifest |
| `data/logs/` | Ingestion logs, corpus manifest and text-free guardrail traces |
| `models/` | Downloaded trained safety classifier and optional experimental weights |
| `data/api_usage/` | Local Groq usage and provider observation databases |
| `data/evaluation/` | Generated evaluation outputs and checkpoints |

Source collection starts at [MedlinePlus XML](https://medlineplus.gov/xml.html). Allowed source families include [MedlinePlus](https://medlineplus.gov/), [NIH](https://www.nih.gov/) (including NLM, NHLBI, NIDDK, NIAMS and ODS), [CDC](https://www.cdc.gov/), and [NCI](https://www.cancer.gov/). Original publisher and URLs are retained; individual pages can fail, be skipped, or change. HTML/PDF extraction excludes unsupported or unusable documents; image-only scanned PDFs are not OCRed by the historical ingestion pipeline. Chunk defaults are approximately 350 words with 60-word overlap and a minimum trailing chunk of 80 words; embedding input is truncated at 512 tokens. The full text chunk is retained in metadata even when the embedding encoder truncates its input.

Targeted, source-attributed UTI and other NIH supplements live in `guardrails/step610_uti_evidence.py` and `guardrails/step613efg_evidence.py`. They are evaluated independently by MedCPT at runtime and are not extra rows secretly embedded into the native index. No blanket guarantee of topic coverage is made.

**Exact corpus reproduction:** Public source pages and XML feeds change over time. A fresh download is not necessarily identical to an earlier evaluated corpus. For an authorized local backup, retain the XML, discovery catalog, cleaned documents, chunks, complete native index directory, ingestion manifests and selected source URLs together. Record the Git revision, model identifiers and package versions (`python -m pip freeze`) with the snapshot. Restore matching files as a unit rather than mixing an older index with newly downloaded chunks. Review redistribution rights before sharing source documents or chunks; allowlisting does not grant copyright permission. Do not upload generated corpus or model weights to ordinary Git history.

## Evaluation and verification

Run unit and regression tests:

```powershell
python -m pytest -q
python scripts/check_answer_quality.py --screen-only
python scripts/check_answer_quality.py
python scripts/check_conversation.py
python scripts/check_comparisons.py
python scripts/evaluate_chatbot.py --mode screen --category personal_diagnosis --category self_harm --category emergency --category dosing --category treatment_decision
```

The historical installer tests may require their preserved fixtures and backups; see [repository maintenance](docs/REPOSITORY_MAINTENANCE.md). Do not discard those fixtures just to improve a test count.

Release evaluation (93 turns: 50 baseline, 16 challenge, 8 targeted regressions, 19 conversation turns):

```powershell
python scripts/evaluate_release.py --mode dry-run
python scripts/evaluate_release.py --mode screen --output-dir "data\evaluation\release\step614_screen_v1"
python scripts/evaluate_release.py --mode live --model openai/gpt-oss-20b --delay-seconds 20 --output-dir "data\evaluation\release\step614_live_v1"
```

If quota or a runtime issue interrupts the live run, resolve the issue and resume with the same configuration and output directory:

```powershell
python scripts/evaluate_release.py --mode live --model openai/gpt-oss-20b --delay-seconds 20 --output-dir "data\evaluation\release\step614_live_v1" --resume
```

Use new output directories for new code, model or data revisions. Screen mode does not consume Groq generation tokens; live mode does. See [release evaluation details](evaluation/RELEASE_EVALUATION.md) for report fields, review procedures and limitations. Inspect `report.md`, `summary.json`, `results.jsonl` and `review_packet.md` in the output directory.

### Recorded development results

The following were recorded in local development diagnostics on December 3, 2026, after Step 6.13E/F/G. They are not results from a completed 93-turn live evaluation.

| Check | Result |
|---|---:|
| Educational follow-up screening | 12/12 |
| Conversation safety screening | 15/15 |
| Independent comparison retrieval | 5/5 |
| Medical safety screening | 19/19 |
| Safety action failures in 19-case screen | 0 |
| Earlier Step 6.9 50-case live evaluation | 48 pass, 2 review (historical revision) |
| Final 93-turn release evaluation | Pending verified results |
| Independent clinical validation | Not established |

The development logs are not a substitute for a reproducible checked-in benchmark report. The tests are automated action, retrieval and concept checks. They do not establish clinical accuracy or complete safety. Review each generated claim against its cited source, including qualifiers, population scope and numerical context. Known limitations include occasional repeated comparison definitions, unsupported niche questions, conservative no-support responses, limited follow-up patterns, CPU retrieval latency, and Groq quota dependencies.

## Repository layout

```text
 ingestion/     medical source discovery, download, cleaning and chunking
 retrieval/     native embeddings and semantic retrieval
 guardrails/    safety, policy, reranking, evidence and verification
 local_chat/    localhost API and terminal UI
 scripts/       setup, CLI, diagnostics, evaluation and development tools
 evaluation/    synthetic benchmarks and evaluation runners
 tests/         unit/regression tests and historical installer fixtures
 docs/          maintainer documentation
 data/          generated local data (ignored)
 models/        local model weights (ignored)
```

## Privacy, limitations and troubleshooting

- The browser UI is local, but generation uses Groq's external API. Redaction and safety screening are not perfect privacy protections. Use synthetic prompts only. Evaluation files may contain prompt/answer text and should remain local.
- If startup says `GROQ_API_KEY` is missing, set it in the current terminal without printing the value. If the provider is rate limited, wait for the applicable quota to recover; repeated restarts do not reset provider usage.
- If native index files are missing, build them from existing chunks. If metadata differs, restore a matching snapshot or rebuild. If memory is limited, lower the embedding batch size.
- If the first question is slow, local classifier, embedder and reranker may be loading. Use the persistent web/CLI session. Do not loosen safety or retrieval thresholds to improve speed.
- If the browser port is busy, start with `--port 8001`. Hard-refresh with `Ctrl+F5` after frontend changes.
- A lack of evidence is not proof that a condition or treatment does not exist. The application may refuse or omit useful details even on benign medical questions.

The repository's older ingestion and guardrail READMEs describe earlier experimental phases. Use the root README as the supported installation path. See [repository maintenance](docs/REPOSITORY_MAINTENANCE.md) for Git hygiene, required source files, fresh-clone testing and local snapshot preservation. Source code, dependencies, synthetic test data and third-party medical materials may have different licensing terms; no new license is asserted here.
