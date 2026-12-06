import logging

import pandas as pd

from nba_win_prob.clean import clean_team_games
from nba_win_prob.metrics import accuracy, brier, log_loss
from nba_win_prob.predict import ROOT, load_history
from nba_win_prob.score_avail import score_predictions

log = logging.getLogger(__name__)
OUT_FILE = ROOT / "outputs" / "predictions_lineup.csv"


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if not OUT_FILE.exists():
        print("no lineup predictions yet")
        return
    preds = pd.read_csv(OUT_FILE, dtype={"game_id": str})
    history = clean_team_games(load_history())
    home = history[history["is_home"]]
    outcomes = dict(zip(home["game_id"].astype(str), home["won"].astype(int)))

    preds = score_predictions(preds, outcomes)
    preds.to_csv(OUT_FILE, index=False)

    done = preds[preds["actual_home_win"].notna()]
    print(f"scored {len(done)} of {len(preds)} lineup predictions")
    if not done.empty:
        y = done["actual_home_win"].astype(int).to_numpy()
        p = done["home_win_prob"].to_numpy()
        print(f"accuracy {accuracy(y, (p >= 0.5).astype(int)):.3f}, "
              f"log loss {log_loss(y, p):.3f}, brier {brier(y, p):.3f}")


if __name__ == "__main__":
    main()
