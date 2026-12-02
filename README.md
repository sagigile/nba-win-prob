# NBA Pregame Win-Probability Model

Estimates the probability that the home team wins an NBA game before tip-off, using only information available before that game.

## Final result (2024-25, evaluated once)

Trained on 2015-16 to 2023-24. Features were chosen on 2023-24 (validation season). 2024-25 was used once for the final score.

| Model | Accuracy | Log loss | Brier |
|---|---|---|---|
| Logistic regression (final) | 63.9% | 0.619 | 0.216 |
| Baseline: pick the team with better recent form | 64.1% | – | – |
| Baseline: always pick the home team | 54.0% | – | – |

For reference, a 50/50 guess has log loss 0.693 and Brier score 0.25.

**How to read this:**
- On accuracy, the model matches the simple recent-form baseline on this season. The 0.1-point gap is noise, so the model does not beat that baseline on accuracy here.
- The probabilities carry real information: log loss and Brier score are better than 50/50 guessing, and the calibration plot follows the diagonal across most of the range.

**Development history.** The first version scored 65.6% on 2024-25, using a different feature set and a different set of games (788 games dropped, versus 1,695 in the final version). That number is not the final result. 2024-25 was evaluated during development before features were chosen on 2023-24, so only the final run should be treated as the test result.

## Experiments on the validation season (2023-24)

| Variant | Accuracy | Log loss | Brier |
|---|---|---|---|
| Base (win %, point differential, rest days) | 63.4% | 0.631 | 0.221 |
| Base + venue form (chosen) | 64.1% | 0.619 | 0.215 |
| Base + venue form + opponent strength | 64.2% | 0.618 | 0.215 |

Opponent strength barely changed the results, so it was left out for simplicity.

## Calibration

![Calibration plot](outputs/calibration.png)

Predicted probabilities track actual home-win rates across most of the range. The top bin (predicted ~92%) reached 100% actual, but it contains few games, so that point is noisy.

## Method

- **Data:** NBA regular-season game logs via `nba_api`, cached locally after the first download.
- **Features**, computed for each game from earlier games in the same season only:
  - rolling 10-game win percentage
  - rolling 10-game point differential
  - rest days
  - rolling 10-game win percentage at the same venue (home games for the home team, away games for the away team)
- Each feature enters the model as the home team's value minus the away team's value.
- **Leakage protection:** every rolling statistic is shifted by one game, so a game never sees its own result. Statistics reset at the start of each season. Train and test are split by season, not at random.
- **Model:** `StandardScaler` followed by `LogisticRegression`, in one scikit-learn pipeline, so scaling is fit on training data only.

## Limitations

- **Team-level only.** The model does not know about injuries, lineup changes, or roster changes during a season.
- **Not a betting tool.** Bookmaker odds already reflect this kind of information. The model has not been compared against market odds.
- **Early-season games are dropped** until each team has enough earlier games to compute its statistics (1,695 games in the final run).
- **One test season.** Results may differ in other seasons.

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
  fetch.py       download and cache game results
  clean.py       drop unfinished games and duplicates, add the 'won' column
  features.py    rolling, venue, and opponent-strength features (no leakage)
  matchups.py    one row per game: home minus away
  metrics.py     accuracy, log loss, Brier score, baselines
  train.py       split by season, train the model, evaluate
  report.py      calibration plot
  experiment.py  compare feature variants on the validation season
  run.py         final pipeline, run once on the test season
tests/           unit tests for each step
```

## Roadmap

- **Predict upcoming games** from the current schedule, for daily use.
- **Refresh data daily** instead of loading whole seasons from cache.
- **Roster-aware and injury-aware features** (version 2), since team-level form misses lineup changes.