import argparse
import logging
from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd
import requests

from nba_win_prob.clean import clean_team_games
from nba_win_prob.injuries import match_injured_players, out_player_ids, read_latest_report
from nba_win_prob.lineup import add_lineup_strength, attach_lineup_diffs, lineup_strengths
from nba_win_prob.margin_model import MARGIN_COLS, build_margin_matchups, fit_margin_model, predict_margin_model
from nba_win_prob.predict import ROOT, SCHEDULED, fetch_schedule, load_history
from nba_win_prob.predict_avail import REPLACEMENT_VALUE, load_player_history
from nba_win_prob.upcoming import make_upcoming_rows

log = logging.getLogger(__name__)
OUT_FILE = ROOT / "outputs" / "predictions_lineup.csv"
LINEUP_COLS = MARGIN_COLS + ["diff_lineup"]
HEADERS = {"User-Agent": "Mozilla/5.0"}
COLUMNS = ["created_at_utc", "game_date", "game_id", "home_team", "away_team", "home_win_prob",
           "pred_margin", "actual_home_win"]


def _get(url: str):
    return requests.get(url, timeout=30, headers=HEADERS)


def predict_day_lineup(date: str) -> pd.DataFrame:
    """Margin model with the lineup feature. History uses who actually played; upcoming games use
    the official injury report (Out or Doubtful) as the best guess before tip-off."""
    schedule = fetch_schedule(date)
    to_predict = schedule[schedule["status"] == SCHEDULED]
    if to_predict.empty:
        log.info("no games waiting to be played on %s", date)
        return pd.DataFrame()

    history = clean_team_games(load_history())
    history = history[history["game_date"] < date]
    combined = pd.concat([history, make_upcoming_rows(to_predict)], ignore_index=True)
    matchups = build_margin_matchups(combined)

    train = matchups[matchups["home_win"].notna()]
    pred = matchups[matchups["home_win"].isna()].copy()
    if pred.empty:
        log.info("no games on %s had enough history to predict", date)
        return pd.DataFrame()

    player_games = load_player_history()
    players, _ = read_latest_report(_get)
    out_ids = out_player_ids(match_injured_players(players, player_games))
    log.info("%d players out or doubtful in the latest report", len(out_ids))

    train = attach_lineup_diffs(train, lineup_strengths(player_games)).dropna(subset=["diff_lineup"])
    pred = add_lineup_strength(pred, player_games, REPLACEMENT_VALUE, out_ids=out_ids)

    model = fit_margin_model(train, margin_cols=LINEUP_COLS)
    preds = predict_margin_model(model, pred, margin_cols=LINEUP_COLS)
    info = pred[["game_id", "game_date", "home_team", "away_team"]].copy()
    out = info.merge(preds, on="game_id")
    out["game_id"] = out["game_id"].astype(str)
    out["created_at_utc"] = datetime.now(ZoneInfo("UTC")).isoformat(timespec="seconds")
    out["home_win_prob"] = out["margin_win_prob"].round(3)
    out["pred_margin"] = out["pred_margin"].round(1)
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
    parser = argparse.ArgumentParser(description="Predict with the lineup margin model, one day.")
    parser.add_argument("--date", default=datetime.now(ZoneInfo("America/New_York")).strftime("%Y-%m-%d"))
    args = parser.parse_args()

    preds = predict_day_lineup(args.date)
    if preds.empty:
        return
    save_predictions(preds)
    print(preds[["home_team", "away_team", "home_win_prob", "pred_margin"]].to_string(index=False))


if __name__ == "__main__":
    main()
