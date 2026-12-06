Set-Location C:\nba-win-prob
.\.venv\Scripts\Activate.ps1
$env:PYTHONPATH="src"

# save the injury snapshot, then today's predictions (new games only), then fill in results of finished games
python -m nba_win_prob.injury_snapshot
python -m nba_win_prob.predict
python -m nba_win_prob.predict_avail
python -m nba_win_prob.predict_margin
python -m nba_win_prob.score
python -m nba_win_prob.score_avail
python -m nba_win_prob.score_margin
python -m nba_win_prob.dashboard
Start-Process "C:\nba-win-prob\outputs\dashboard.html"

# save the day's changes to git, but only if something actually changed
git add -A
git diff --cached --quiet
if ($LASTEXITCODE -ne 0) {
    git commit -m "daily run $(Get-Date -Format yyyy-MM-dd)"
}
