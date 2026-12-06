# Daily run. A required step that fails stops the whole run. An optional step that fails only prints a warning,
# so one unavailable source (for example the injury report) does not block the main predictions.
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
.\.venv\Scripts\Activate.ps1
$env:PYTHONPATH = "src"

function Invoke-Step {
    param([string]$Module, [switch]$Optional)
    Write-Host "==> $Module" -ForegroundColor Cyan
    python -m $Module
    if ($LASTEXITCODE -ne 0) {
        if ($Optional) {
            Write-Warning "$Module failed (exit code $LASTEXITCODE). Continuing."
            return
        }
        throw "$Module failed (exit code $LASTEXITCODE). The daily run stopped."
    }
}

# save the injury snapshot, then today's predictions (new games only), then fill in results of finished games
Invoke-Step nba_win_prob.injury_snapshot -Optional
Invoke-Step nba_win_prob.predict
Invoke-Step nba_win_prob.predict_avail -Optional
Invoke-Step nba_win_prob.predict_margin -Optional
Invoke-Step nba_win_prob.predict_elo -Optional
Invoke-Step nba_win_prob.predict_lineup -Optional
Invoke-Step nba_win_prob.score
Invoke-Step nba_win_prob.score_avail -Optional
Invoke-Step nba_win_prob.score_margin -Optional
Invoke-Step nba_win_prob.score_elo -Optional
Invoke-Step nba_win_prob.score_lineup -Optional
Invoke-Step nba_win_prob.dashboard
Start-Process (Join-Path $PSScriptRoot "outputs\dashboard.html")

# save the day's changes to git, but only if something actually changed
git add -A
git diff --cached --quiet
if ($LASTEXITCODE -ne 0) {
    git commit -m "daily run $(Get-Date -Format yyyy-MM-dd)"
}
