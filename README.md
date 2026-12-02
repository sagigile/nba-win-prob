# NBA Pregame Win-Probability Model

Predicts the probability that the home team wins an NBA game **before tip-off**, using only information that was available before that game.

## Results

Trained on the 2015-16 to 2023-24 regular seasons. Evaluated on **2024-25**, a season the model never saw during training.

| Model | Accuracy | Log loss |
|---|---|---|
| Logistic regression | 65.6% | 0.619 |
| Baseline: always pick the home team | 55.0% | – |
| Baseline: pick the team with better recent form | 64.0% | – |

For reference, a 50/50 guess has log loss 0.693 and Brier score 0.25. The model's Brier score is 0.215.

**Honest reading:** the model clearly beats "always pick the home team" and produces better-than-chance probabilities. Its edge over the recent-form baseline is 1.6 points. With roughly 1,200 test games, the standard error of accuracy is about 1.4 points, so this gap is not yet a confident improvement.

## Calibration

![Calibration plot](outputs/calibration.png)

Predicted probabilities track actual home-win rates closely across the middle of the range. At the top of the range (predicted ~92%), the model is overconfident: actual win rate was ~75%. Bins at the extremes contain fewer games, so these points are noisier.

## Method

- **Data:** NBA game logs via `nba_api`, cached locally after the first download.
- **Features:** for each game, each team's rolling 10-game win percentage, rolling point differential, and rest days, computed **only from earlier games in the same season**. The model uses the home team's value minus the away team's value.
- **Leakage protection:** rolling statistics are shifted by one game so a game never sees its own result, and they reset at the start of each season. Train and test are split by season, not randomly.
- **Model:** `StandardScaler` followed by `LogisticRegression`, combined in one scikit-learn pipeline so scaling is learned from training data only.
- **Evaluation:** accuracy, log loss, Brier score, a calibration plot, and two baselines.

## Limitations

- Team-level only: the model does not know about injuries, lineup changes, or roster changes during a season.
- One test season. Results may vary across seasons.
- Games early in each season, before a team has 5 earlier games, are dropped (788 games in this run).

## Run it

```powershell
pip install -r requirements.txt
$env:PYTHONPATH="src"
python -m nba_win_prob.run
```

Run the tests:

```powershell
pytest -v
```

## Project structure

```
src/nba_win_prob/
  fetch.py      download and cache game results
  clean.py      drop unfinished games and duplicates, add the 'won' column
  features.py   rolling team features without leakage
  matchups.py   one row per game: home minus away
  metrics.py    accuracy, log loss, Brier score, baselines
  train.py      split by season, train the model, evaluate
  report.py     calibration plot
  run.py        runs the whole pipeline
tests/          unit tests for each step
```

## Next steps

Version 2 will address roster changes during a season, season-half forecasting, and injury reports. See `docs/superpowers/plans/` for the full plan.