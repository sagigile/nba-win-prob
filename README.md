# NBA Pregame Win Probability

[![tests](https://github.com/sagigile/nba-win-prob/actions/workflows/tests.yml/badge.svg)](https://github.com/sagigile/nba-win-prob/actions/workflows/tests.yml)

A logistic-regression model that estimates the probability that the home team wins an NBA game, before tip-off. It runs daily, saves every prediction before the game starts, scores it after the game, and shows the results on a static dashboard.

The point of the project is to measure honestly whether the model beats simple baselines on games it has never seen, and to keep that measurement running on live games.

## What it does

- **Daily run.** Each day it predicts the games not yet played, saves the probabilities, fills in the results of finished games, and rebuilds an HTML dashboard.
- **Four models, compared on the same games:**
  1. *Base:* logistic regression on recent form.
  2. *With availability:* the same model plus a roster-strength feature that uses injury reports.
  3. *Margin model:* a linear regression that predicts the final margin and total points, which gives an expected score for each team.
  4. *Elo:* a simple rating baseline, tracked live against the logistic model.
- **Dashboard.** Upcoming games with probabilities, expected scores and missing players; a comparison table of the models; and a track record of finished games with predicted and actual scores.

## Data

- Team game logs and player game logs for the 2015-16 to 2025-26 seasons, from the `nba_api` package (NBA stats endpoints).
- Official NBA injury report PDFs, downloaded on each run and kept as snapshots.

## Method

**Features.** Every feature for a game is computed only from games that were played before it. Rolling statistics use the last 10 games of the same team and season, with `shift(1)` so a game never sees its own result, and at least 5 games of history.

- `win_pct_last10`, `point_diff_last10`, `rest_days`, `venue_win_pct_last10` (home or away form).
- `pts_for_last10`, `pts_against_last10` (used by the margin model).
- For the availability model: `available_strength`, which sums each player's shrunken plus-minus per 48 minutes weighted by expected minutes. Players listed as Out or Doubtful are removed. Missing minutes count at a replacement value.

Each game is represented by the home team's features minus the away team's features.

**Models.**
- Logistic regression (scikit-learn, standardized inputs, L2 with C=1).
- Linear regression for the final margin and for total points, with a normal distribution around the predicted margin to turn it into a win probability for comparison.

**Validation.** Features were chosen on 2022-23 and 2023-24 only. The 2024-25 season was used once as a final test at the start of the project and is not used for any decision since.

## Results

Validation on finished seasons. Each row is a fixed feature set, trained only on earlier seasons.

| Season | Model | Accuracy | Log loss |
|---|---|---|---|
| 2022-23 | Record baseline | 57.3% | — |
| 2022-23 | Recent form only | 60.1% | 0.660 |
| 2022-23 | + venue form (chosen) | 61.3% | 0.652 |
| 2023-24 | Record baseline | 62.1% | — |
| 2023-24 | Recent form only | 63.4% | 0.631 |
| 2023-24 | + venue form (chosen) | 64.1% | 0.619 |
| 2022-23 | Elo baseline (same games) | 63.1% | 0.647 |
| 2023-24 | Elo baseline (same games) | 65.2% | 0.612 |

- **Venue form helps in both seasons.** It is the only extra feature kept.
- **Opponent strength was tested and dropped.** It added less than 0.001 log loss in both seasons.
- **The margin model predicts points better, but not win probability.** Average margin error was 10.4 points against 11.0 for always predicting the average (2022-23), and 11.4 against 12.7 (2023-24). Its log loss was slightly worse than the logistic model's (0.652 vs 0.652 in 2022-23; 0.621 vs 0.619 in 2023-24). Win probability therefore still comes from the logistic model.
- **A simple Elo rating beats the logistic model on both seasons.** Elo (K=20, home advantage 65 points, two-thirds carried between seasons) is trained on nothing but past results. It scores better on accuracy and log loss in both validation seasons, on the same games. This is the strongest finding of the project so far: the logistic model with features is not better than a well-known simple baseline. Whether to switch to Elo has not been decided.
- **Availability adds very little.** Its effect on validation seasons was marginal and not statistically meaningful.

**Live tracking.** The live comparison runs on every daily prediction from the current season. As of this writing it covers 16 finished games, which is far too few to conclude anything. The decision rule is set in advance: models are compared on games where they pick different winners, and no decision is made before 30 such games.

## Limitations

- **Small margins.** Differences between models are around a percentage point, which is within the noise of a single season. Sample sizes are the main constraint.
- **No betting market.** The models are not compared with bookmaker odds, which are usually the strongest benchmark for this problem.
- **Untuned parameters.** The replacement value (-1 points per 48 minutes) and the shrinkage constant (480 minutes) for player values were chosen by hand and have not been tuned.
- **Injury data.** Injury reports are scraped from official PDFs; the parser has been checked on the cases encountered so far, not on every format the league may publish.
- **Only pregame.** The model does not use in-game information.

## Running it

Requirements: Python 3.10+ and the packages in `requirements.txt`.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
$env:PYTHONPATH="src"
```

Run the tests:

```powershell
pytest -v
```

Run the daily pipeline (or schedule `run_nba.ps1`):

```powershell
.\run_nba.ps1
```

Or step by step:

```powershell
python -m nba_win_prob.predict
python -m nba_win_prob.predict_avail
python -m nba_win_prob.predict_margin
python -m nba_win_prob.score
python -m nba_win_prob.score_avail
python -m nba_win_prob.score_margin
python -m nba_win_prob.dashboard
```

To reproduce the validation experiments:

```powershell
python -m nba_win_prob.experiment
python -m nba_win_prob.experiment_margin
python -m nba_win_prob.experiment_elo
```

## Project layout

- `src/nba_win_prob/fetch.py`, `player_fetch.py`: download and cache the data.
- `clean.py`, `features.py`, `points.py`, `matchups.py`: build the per-game features without leakage.
- `train.py`, `margin_model.py`, `availability.py`, `injuries.py`: the models and the injury logic.
- `predict*.py`, `score*.py`: the daily prediction and scoring.
- `dashboard.py`, `dashboard_data.py`: the HTML dashboard.
- `elo.py`, `experiment_elo.py`, `predict_elo.py`, `score_elo.py`: the Elo baseline, its comparison, and its live tracking.
- `experiment*.py`: the validation experiments.
- `tests/`: unit tests.
