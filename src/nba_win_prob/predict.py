import argparse
import logging
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
from nba_api.stats.endpoints import scoreboardv3

from nba_win_prob.clean import clean_team_games
from nba_win_prob.features import add_rolling_features, add_venue_form
from nba_win_prob.fetch import fetch_season_games, load_or_fetch
from nba_win_prob.matchups import build_matchups
from nba_win_prob.train import train_model
from nba_win_prob.upcoming import make_upcoming_rows

log = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = ROOT / "data" / "raw"
OUT_FILE = ROOT / "outputs" / "predictions.csv"

PAST_SEASONS = [f"{y}-{str(y + 1)[-2:]}" for y in range(2015, 2026)]  # 2015-16 .. 2025-26
CURRENT_SEASON = "2026-27"
FEATURES = ["win_pct_last10", "point_diff_last10", "rest_days", "venue_win_pct_last10"]
FEATURE_COLS = [f"diff_{f}" for f in FEATURES]
SCHEDULED = 1  # NBA status code for "not started yet"


def fetch_schedule(date: str) -> pd.DataFrame:
    """Games on one date, one row per game. date format: YYYY-MM-DD."""
    games = scoreboardv3.ScoreboardV3(game_date=date, timeout=60).get_dict()["scoreboard"]["games"]
    return pd.DataFrame([{
        "game_id": g["gameId"],
        "game_date": date,
        "season": CURRENT_SEASON,
        "status": g["gameStatus"],
        "home_team_id": g["homeTeam"]["teamId"],
        "home_abbr": g["homeTeam"]["teamTricode"],
        "away_team_id": g["awayTeam"]["teamId"],
        "away_abbr": g["awayTeam"]["teamTricode"],
    } for g in games])


def load_history() -> pd.DataFrame:
    """Completed team-games: past seasons from the cache, the current season fetched fresh."""
    past = load_or_fetch(PAST_SEASONS, CACHE_DIR)
    current = fetch_season_games(CURRENT_SEASON)
    return pd.concat([past, current], ignore_index=True)


def predict_day(date: str) -> pd.DataFrame:
    schedule = fetch_schedule(date)
    to_predict = schedule[schedule["status"] == SCHEDULED]
    if to_predict.empty:
        log.info("no games waiting to be played on %s", date)
        return pd.DataFrame()

    # only games that finished before this date may inform the prediction
    history = clean_team_games(load_history())
    history = history[history["game_date"] < date]

    combined = pd.concat([history, make_upcoming_rows(to_predict)], ignore_index=True)
    featured = add_venue_form(add_rolling_features(combined))
    matchups = build_matchups(featured, features=FEATURES)

    train = matchups[matchups["home_win"].notna()]
    pred = matchups[matchups["home_win"].isna()]
    if pred.empty:
        log.info("no games on %s had enough history to predict", date)
        return pd.DataFrame()

    model = train_model(train, feature_cols=FEATURE_COLS)
    p = model.predict_proba(pred[FEATURE_COLS])[:, 1]
    return pd.DataFrame({
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "game_date": date,
        "game_id": pred["game_id"].astype(str).values,
        "home_team": pred["home_team"].values,
        "away_team": pred["away_team"].values,
        "home_win_prob": p.round(3),
        "actual_home_win": "",
    })


def save_predictions(df: pd.DataFrame) -> None:
    """Append new predictions. A game that already has a saved prediction is never overwritten."""
    OUT_FILE.parent.mkdir(exist_ok=True)
    if OUT_FILE.exists():
        existing = pd.read_csv(OUT_FILE, dtype={"game_id": str})
        new = df[~df["game_id"].isin(existing["game_id"])]
        if new.empty:
            log.info("these predictions were already saved")
            return
        new.to_csv(OUT_FILE, mode="a", header=False, index=False)
    else:
        df.to_csv(OUT_FILE, index=False)


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description="Predict home-win probabilities for one day.")
    parser.add_argument("--date", default=datetime.now(ZoneInfo("America/New_York")).strftime("%Y-%m-%d"))
    args = parser.parse_args()

    preds = predict_day(args.date)
    if preds.empty:
        return
    save_predictions(preds)
    print(preds[["home_team", "away_team", "home_win_prob"]].to_string(index=False))


if __name__ == "__main__":
    main()