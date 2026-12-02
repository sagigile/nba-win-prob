import logging

import pandas as pd

from nba_win_prob.clean import clean_team_games
from nba_win_prob.metrics import accuracy, brier, log_loss
from nba_win_prob.predict import OUT_FILE, load_history
from nba_win_prob.report import calibration_plot

log = logging.getLogger(__name__)


def fill_outcomes(preds: pd.DataFrame, outcomes: dict) -> pd.DataFrame:
    """Record each finished game's result once. Probabilities and existing results are never changed."""
    out = preds.copy()
    blank = out["actual_home_win"].isna()
    out.loc[blank, "actual_home_win"] = out.loc[blank, "game_id"].map(outcomes)
    return out


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if not OUT_FILE.exists():
        print("no predictions saved yet")
        return
    preds = pd.read_csv(OUT_FILE, dtype={"game_id": str})

    # the home team's row of each finished game holds that game's result
    history = clean_team_games(load_history())
    home_rows = history[history["is_home"]]
    outcomes = dict(zip(home_rows["game_id"].astype(str), home_rows["won"].astype(int)))

    updated = fill_outcomes(preds, outcomes)
    updated.to_csv(OUT_FILE, index=False)

    scored = updated[updated["actual_home_win"].notna()]
    print(f"scored {len(scored)} of {len(updated)} saved predictions")
    if scored.empty:
        return

    y = scored["actual_home_win"].astype(int).to_numpy()
    p = scored["home_win_prob"].to_numpy()
    print(f"accuracy  {accuracy(y, (p >= 0.5).astype(int)):.4f}")
    print(f"log loss  {log_loss(y, p):.4f}   (a 50/50 guess scores 0.6931)")
    print(f"brier     {brier(y, p):.4f}   (a 50/50 guess scores 0.2500)")
    plot = calibration_plot(y, p, OUT_FILE.parent / "live_calibration.png")
    print(f"calibration plot: {plot}")


if __name__ == "__main__":
    main()