<#
Windows equivalent of the Makefile. Run from the repo root in PowerShell:

    ./scripts/dev.ps1 up
    ./scripts/dev.ps1 ingest
    ./scripts/dev.ps1 ask "What was Acme third-quarter revenue?"

If scripts are blocked: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
#>
param(
    [Parameter(Position = 0)][string]$Command = "help",
    [Parameter(Position = 1, ValueFromRemainingArguments = $true)][string[]]$Rest
)
$ErrorActionPreference = "Stop"
$Gateway = if ($env:GATEWAY_URL) { $env:GATEWAY_URL } else { "http://localhost:8000" }
$ApiKey = if ($env:API_KEY) { $env:API_KEY } else { "demo-key" }

function Invoke-Ask([string]$Question) {
    $body = @{ question = $Question } | ConvertTo-Json -Compress
    $r = Invoke-RestMethod -Method Post -Uri "$Gateway/v1/ask" -Headers @{ apikey = $ApiKey } `
        -ContentType "application/json" -Body $body
    $r | ConvertTo-Json -Depth 8
}

switch ($Command) {
    "up"               { docker compose up -d --build --wait }
    "down"             { docker compose down }
    "reset"            { docker compose down -v }
    "ingest"           { docker compose run --rm ingest }
    "ask"              { Invoke-Ask ($Rest -join " ") }
    "status"           { Invoke-RestMethod -Uri "$Gateway/v1/status" -Headers @{ apikey = $ApiKey } | ConvertTo-Json -Depth 6 }
    "logs"             { docker compose logs -f --tail=50 }
    "validate"         { python scripts/validate_articles.py data/articles }
    "test"             { python -m pytest tests/unit -q }
    "eval"             { python -m evals.run_eval }
    "eval-baseline"    { python -m evals.run_eval --update-baseline }
    "eval-retrieval"   { python -m evals.run_eval --retrieval-only }
    "eval-judge"       { $judge = if ($Rest) { $Rest[0] } else { "ollama:qwen2.5:7b" }; python -m evals.judge_eval --judge $judge }
    "judge-export"     { python -m evals.judge_agreement export }
    "judge-score"      { python -m evals.judge_agreement score }
    "online-judge"     { $env:JUDGE_SAMPLE_RATE = if ($Rest) { $Rest[0] } else { "0.05" }; docker compose --profile judge up -d --build }
    "ops-check"        { python -m evals.ops_check }
    "test-rules"       {
        docker compose --profile observability run --rm --no-deps --entrypoint promtool prometheus check config /etc/prometheus/prometheus.yml
        docker compose --profile observability run --rm --no-deps --entrypoint promtool -v ./observability:/o:ro prometheus test rules /o/tests/alerts_test.yml
    }
    "research"         { python scripts/research.py ($Rest -join " ") }
    "observability"    { docker compose --profile observability up -d }
    "loadtest"         { docker compose --profile loadtest run --rm k6 }
    "test-integration" { $env:INTEGRATION = "1"; python -m pytest tests/integration -q; Remove-Item Env:INTEGRATION }
    default {
        "Commands: up, down, reset, ingest, ask <question>, status, logs, validate, test, test-integration, test-rules, eval, eval-retrieval, eval-baseline, eval-judge [judge], judge-export, judge-score, online-judge [rate], ops-check, research <topic>, observability, loadtest"
    }
}
