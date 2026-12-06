import logging

import numpy as np
import pandas as pd

from nba_win_prob.clean import clean_team_games
from nba_win_prob.margin_model import fill_margin_results
from nba_win_prob.metrics import accuracy, brier, log_loss
from nba_win_prob.predict import ROOT, load_history

log = logging.getLogger(__name__)
OUT_FILE = ROOT / "outputs" / "predictions_margin.csv"


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if not OUT_FILE.exists():
        print("no margin-model predictions yet")
        return
    preds = pd.read_csv(OUT_FILE, dtype={"game_id": str})

    history = clean_team_games(load_history())
    home = history[history["is_home"]][["game_id", "points_for"]]
    away = history[~history["is_home"]][["game_id", "points_for"]]
    both = home.merge(away, on="game_id", suffixes=("_home", "_away"))
    outcomes = {str(g): (int(h), int(a)) for g, h, a in
                zip(both["game_id"], both["points_for_home"], both["points_for_away"])}

    updated = fill_margin_results(preds, outcomes)
    updated.to_csv(OUT_FILE, index=False)

    done = updated[updated["actual_home_pts"].notna()]
    print(f"scored {len(done)} of {len(updated)} margin-model predictions")
    if done.empty:
        return
    y = done["actual_home_win"].astype(int).to_numpy()
    p = done["margin_win_prob"].to_numpy()
    print(f"accuracy {accuracy(y, (p >= 0.5).astype(int)):.3f}, "
          f"log loss {log_loss(y, p):.3f}, brier {brier(y, p):.3f}")
    margin_err = np.abs((done["actual_home_pts"] - done["actual_away_pts"]) - done["pred_margin"])
    total_err = np.abs((done["actual_home_pts"] + done["actual_away_pts"]) - done["pred_total"])
    print(f"points: average error {margin_err.mean():.1f} on the margin, {total_err.mean():.1f} on the total")


if __name__ == "__main__":
    main()
