# Local terminal chat (Steps 8-9 preview/integration)

Additive interface for the installed Step 6.11 project. It does not replace or modify existing source files, medical prompts, thresholds, indexes, or evaluator. The real backend constructs `scripts.ask.build_chatbot(provider="groq", model=..., timeout=...)` once at startup and calls `bot.ask(question, history=...)` for every request. The original guarded response action and text, including citations and disclaimers, are returned as-is. The browser displays the text safely, makes HTTPS URLs clickable, and does not stream unvalidated drafts.

## Windows PowerShell

From the project root after extracting the archive:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-localhost.txt
python -m pytest -q tests/test_local_chat.py
```

These tests use a fake chatbot, not the live medical model. To run the full suite: `python -m pytest -q`.

Set the usual configuration:

```powershell
$env:MEDICAL_STEP610_UTI_EVIDENCE = "1"
$env:MEDICAL_EMBED_DEVICE = "cpu"
$env:MEDICAL_RERANK_DEVICE = "cpu"
$env:MEDICAL_GROQ_SHOW_USAGE = "1"
$env:MEDICAL_GROQ_MIN_INTERVAL_SECONDS = "15"
$env:MEDICAL_GROQ_DAILY_BUDGET = "150000"
if (-not $env:GROQ_API_KEY) {
    $secureKey = Read-Host "Enter Groq API key" -AsSecureString
    $env:GROQ_API_KEY = [System.Net.NetworkCredential]::new("", $secureKey).Password
}
python scripts/run_web.py
```

The default URL is http://127.0.0.1:8000 . The script opens the default browser after Uvicorn is ready. If the browser does not open, enter that address manually. Leave the terminal running; Ctrl+C shuts it down. Use `--port 8001` if needed, `--no-browser` to suppress auto-opening, or `--model openai/gpt-oss-120b` for optional model testing. The default is the previously evaluated GPT-OSS-20B. No Ollama is needed. Opening the app loads local models; Groq generation occurs only when the existing guarded pipeline requests it. The key and native index must already be configured. First-time missing model files may still require network downloads.

Type directly after `you>`. Enter sends; Shift+Enter inserts a newline. Clear ends the current tab's session and starts a new one. The input stays below the latest response and is focused again after a completed request. Rate-limit errors appear in the terminal-style transcript; the existing Step 6.11 retry/budget controls are retained. No auto-retry is added by the browser.

## Local privacy and scope

- Binds only to IPv4 loopback (127.0.0.1); accepts matching localhost/127.0.0.1 Host and Origin for POST requests; no CORS or remote access configuration.
- Server-issued random tab session IDs; no browser local storage, no new disk-backed chat history. Last 12 successful turns kept in server memory, up to 16 sessions, pruned after one hour of inactivity on subsequent requests. Clear removes the active session. Closing a tab alone does not immediately erase its server-side memory; stop the server to discard all sessions. Existing backend audit and token budget behavior is unchanged.
- One inference at a time; busy requests receive a controlled response. No credential or raw error output is sent to the UI. Not intended for public hosting or multi-user clinical use. The API key remains server-side; questions and evidence can still be sent to Groq as in the CLI. Avoid real patient identifiers and private records. This is experimental software, not clinically validated.
- Existing backend safety routing is not bypassed. The UI does not claim provider availability merely because the local backend starts.

## Verification

16 offline API tests passed with the existing Step 6.11 source snapshot and a fake chatbot. Chromium DOM testing with mocked fetch verified autofocus, Enter/Shift+Enter, citation links, safe rendering, clear, error handling, and mobile layout. Direct browser navigation to a loopback server was blocked by the development environment, so live browser-to-server operation on Windows and real Groq responses remain to be verified locally. No live Groq calls were made.

## Git

After testing, stage only the additive source and docs:

```powershell
git add local_chat scripts/run_web.py requirements-localhost.txt tests/test_local_chat.py LOCALHOST_README.md
git diff --cached --stat
```

No existing project files are replaced. To remove the add-on, stop the server and remove only the files listed in the ZIP (keep the rest of your project). Do not commit API credentials, model caches, or generated usage logs.
