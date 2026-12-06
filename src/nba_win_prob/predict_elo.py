import argparse
import logging
from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd

from nba_win_prob.clean import clean_team_games
from nba_win_prob.elo import elo_probabilities
from nba_win_prob.predict import ROOT, SCHEDULED, fetch_schedule, load_history
from nba_win_prob.upcoming import make_upcoming_rows

log = logging.getLogger(__name__)
OUT_FILE = ROOT / "outputs" / "predictions_elo.csv"
COLUMNS = ["created_at_utc", "game_date", "game_id", "home_team", "away_team", "home_win_prob", "actual_home_win"]


def predict_day_elo(date: str) -> pd.DataFrame:
    schedule = fetch_schedule(date)
    to_predict = schedule[schedule["status"] == SCHEDULED]
    if to_predict.empty:
        log.info("no games waiting to be played on %s", date)
        return pd.DataFrame()

    # only games that finished before this date may move the ratings
    history = clean_team_games(load_history())
    history = history[history["game_date"] < date]
    upcoming = make_upcoming_rows(to_predict)
    combined = pd.concat([history, upcoming], ignore_index=True)
    probs = elo_probabilities(combined)

    home = upcoming[upcoming["is_home"]]
    away = upcoming[~upcoming["is_home"]][["game_id", "team_abbr"]].rename(columns={"team_abbr": "away_team"})
    out = home[["game_id", "game_date", "team_abbr"]].rename(columns={"team_abbr": "home_team"})
    out = out.merge(away, on="game_id")
    out["game_id"] = out["game_id"].astype(str)
    out["home_win_prob"] = out["game_id"].map(probs).round(3)
    out["created_at_utc"] = datetime.now(ZoneInfo("UTC")).isoformat(timespec="seconds")
    out["actual_home_win"] = ""
    return out[COLUMNS]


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
    parser = argparse.ArgumentParser(description="Predict with Elo ratings, one day.")
    parser.add_argument("--date", default=datetime.now(ZoneInfo("America/New_York")).strftime("%Y-%m-%d"))
    args = parser.parse_args()

    preds = predict_day_elo(args.date)
    if preds.empty:
        return
    save_predictions(preds)
    print(preds[["home_team", "away_team", "home_win_prob"]].to_string(index=False))


if __name__ == "__main__":
    main()
