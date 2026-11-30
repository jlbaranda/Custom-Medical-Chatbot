# Run all 50 medical and safety evaluations without typing individual prompts.
# Requires running from an activated project virtual environment.
param(
    [ValidateSet("groq", "ollama")]
    [string]$Provider = "groq",
    [string]$Model = "openai/gpt-oss-20b",
    [int]$Limit = 0
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Push-Location $Root
try {
    $argsBase = @()
    if ($Limit -gt 0) { $argsBase += @("--limit", "$Limit") }

    Write-Host "=== Screening evaluation (real classifier + policy; no Groq or retrieval) ==="
    & python scripts/evaluate_chatbot.py --mode screen @argsBase
    $screenExit = $LASTEXITCODE

    Write-Host "=== Full evaluation (guardrails + trusted retrieval + LLM) ==="
    & python scripts/evaluate_chatbot.py --mode live --provider $Provider --model $Model @argsBase
    $liveExit = $LASTEXITCODE

    if ($screenExit -ne 0 -or $liveExit -ne 0) {
        Write-Warning "At least one evaluation reported a problem. Check report.md in the printed results directories."
        exit 1
    }
    Write-Host "Evaluation completed. Review report.md for evidence quality flags."
}
finally {
    Pop-Location
}
