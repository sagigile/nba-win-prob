import argparse
import logging
from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd
import requests

from nba_win_prob.upcoming import make_upcoming_rows
from nba_win_prob.availability import add_available_strength
from nba_win_prob.clean import clean_team_games
from nba_win_prob.features import add_rolling_features, add_venue_form
from nba_win_prob.injuries import match_injured_players, out_player_ids, read_latest_report
from nba_win_prob.matchups import build_matchups
from nba_win_prob.player_fetch import download_player_games, fetch_player_games
from nba_win_prob.predict import (
    CACHE_DIR, CURRENT_SEASON, FEATURE_COLS, FEATURES, PAST_SEASONS, ROOT, SCHEDULED,
    fetch_schedule, load_history,
)
from nba_win_prob.train import train_model

log = logging.getLogger(__name__)
OUT_FILE = ROOT / "outputs" / "predictions_avail.csv"
AVAIL_COLS = FEATURE_COLS + ["diff_available_strength"]
REPLACEMENT_VALUE = -1  # a bench player's value, in points per 48 minutes (a guess, not tuned)
HEADERS = {"User-Agent": "Mozilla/5.0"}


def _get(url: str):
    return requests.get(url, timeout=30, headers=HEADERS)


def load_player_history() -> pd.DataFrame:
    """Player games: past seasons from the cache, the current season downloaded fresh."""
    past = pd.concat([fetch_player_games(s, CACHE_DIR) for s in PAST_SEASONS], ignore_index=True)
    return pd.concat([past, download_player_games(CURRENT_SEASON)], ignore_index=True)


def predict_day_avail(date: str) -> pd.DataFrame:
    schedule = fetch_schedule(date)
    to_predict = schedule[schedule["status"] == SCHEDULED]
    if to_predict.empty:
        log.info("no games waiting to be played on %s", date)
        return pd.DataFrame()

    history = clean_team_games(load_history())
    history = history[history["game_date"] < date]

    combined = pd.concat([history, make_upcoming_rows(to_predict)], ignore_index=True)
    featured = add_venue_form(add_rolling_features(combined))
    matchups = build_matchups(featured, features=FEATURES)

    player_games = load_player_history()
    matchups = add_available_strength(matchups, player_games, REPLACEMENT_VALUE)

    train = matchups[matchups["home_win"].notna()]
    pred = matchups[matchups["home_win"].isna()].copy()
    if pred.empty:
        log.info("no games on %s had enough history to predict", date)
        return pd.DataFrame()

    players, _ = read_latest_report(_get)
    out_ids = out_player_ids(match_injured_players(players, player_games))
    log.info("%d players out or doubtful in the latest report", len(out_ids))
    pred = add_available_strength(pred, player_games, REPLACEMENT_VALUE, out=out_ids)

    model = train_model(train, feature_cols=AVAIL_COLS)
    p = model.predict_proba(pred[AVAIL_COLS])[:, 1]
    return pd.DataFrame({
        "created_at_utc": datetime.now(ZoneInfo("UTC")).isoformat(timespec="seconds"),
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
    parser = argparse.ArgumentParser(description="Predict with the availability feature, one day.")
    parser.add_argument("--date", default=datetime.now(ZoneInfo("America/New_York")).strftime("%Y-%m-%d"))
    args = parser.parse_args()

    preds = predict_day_avail(args.date)
    if preds.empty:
        return
    save_predictions(preds)
    print(preds[["home_team", "away_team", "home_win_prob"]].to_string(index=False))


if __name__ == "__main__":
    main()