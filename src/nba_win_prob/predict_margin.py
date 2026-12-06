import argparse
import logging
from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd

from nba_win_prob.clean import clean_team_games
from nba_win_prob.margin_model import build_margin_matchups, fit_margin_model, predict_margin_model
from nba_win_prob.predict import ROOT, SCHEDULED, fetch_schedule, load_history
from nba_win_prob.upcoming import make_upcoming_rows

log = logging.getLogger(__name__)
OUT_FILE = ROOT / "outputs" / "predictions_margin.csv"
COLUMNS = ["created_at_utc", "game_date", "game_id", "home_team", "away_team", "margin_win_prob",
           "pred_margin", "pred_total", "pred_home_pts", "pred_away_pts",
           "actual_home_win", "actual_home_pts", "actual_away_pts"]


def predict_day_margin(date: str) -> pd.DataFrame:
    schedule = fetch_schedule(date)
    to_predict = schedule[schedule["status"] == SCHEDULED]
    if to_predict.empty:
        log.info("no games waiting to be played on %s", date)
        return pd.DataFrame()

    # only games that finished before this date may inform the prediction
    history = clean_team_games(load_history())
    history = history[history["game_date"] < date]
    combined = pd.concat([history, make_upcoming_rows(to_predict)], ignore_index=True)
    matchups = build_margin_matchups(combined)

    train = matchups[matchups["home_win"].notna()]
    pred = matchups[matchups["home_win"].isna()]
    if pred.empty:
        log.info("no games on %s had enough history to predict", date)
        return pd.DataFrame()

    model = fit_margin_model(train)
    preds = predict_margin_model(model, pred)
    info = pred[["game_id", "game_date", "home_team", "away_team"]].copy()
    out = info.merge(preds, on="game_id")
    out["game_id"] = out["game_id"].astype(str)
    out["created_at_utc"] = datetime.now(ZoneInfo("UTC")).isoformat(timespec="seconds")
    out["margin_win_prob"] = out["margin_win_prob"].round(3)
    for col in ["pred_margin", "pred_total", "pred_home_pts", "pred_away_pts"]:
        out[col] = out[col].round(1)
    out["actual_home_win"] = ""
    out["actual_home_pts"] = ""
    out["actual_away_pts"] = ""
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
    parser = argparse.ArgumentParser(description="Predict the expected score with the margin model, one day.")
    parser.add_argument("--date", default=datetime.now(ZoneInfo("America/New_York")).strftime("%Y-%m-%d"))
    args = parser.parse_args()

    preds = predict_day_margin(args.date)
    if preds.empty:
        return
    save_predictions(preds)
    print(preds[["home_team", "away_team", "pred_home_pts", "pred_away_pts", "margin_win_prob"]].to_string(index=False))


if __name__ == "__main__":
    main()
