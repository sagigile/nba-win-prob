import numpy as np
import pandas as pd

from nba_win_prob.experiment_margin import ALL_SEASONS, CACHE_DIR, VALIDATION_SEASONS, load_team_games, log_loss_np
from nba_win_prob.lineup import attach_lineup_diffs, lineup_strengths
from nba_win_prob.margin_model import MARGIN_COLS, build_margin_matchups
from nba_win_prob.points import fit_linear, predict_linear, win_prob_from_margin


def load_player_games() -> pd.DataFrame:
    frames = [pd.read_csv(CACHE_DIR / f"players_{s}.csv", dtype={"game_id": str}) for s in ALL_SEASONS]
    return pd.concat(frames, ignore_index=True)


def evaluate(matchups: pd.DataFrame, train_seasons: list[str], test_season: str, cols: list[str]) -> dict:
    train = matchups[matchups["season"].isin(train_seasons)]
    test = matchups[matchups["season"] == test_season]
    X_train = train[cols].to_numpy(float)
    coef = fit_linear(X_train, train["margin"].to_numpy(float))
    sigma = float(np.std(train["margin"].to_numpy(float) - predict_linear(coef, X_train)))
    pred = predict_linear(coef, test[cols].to_numpy(float))
    p = win_prob_from_margin(pred, sigma)
    y = test["home_win"].to_numpy(float)
    return {
        "margin_mae": float(np.mean(np.abs(test["margin"].to_numpy(float) - pred))),
        "log_loss": log_loss_np(y, p),
        "accuracy": float(np.mean((p >= 0.5) == y)),
        "lineup_coef": float(coef[-1]) if cols[-1] == "diff_lineup" else None,
        "games": len(test),
    }


def main():
    team_games = load_team_games()
    matchups = build_margin_matchups(team_games)
    lineups = lineup_strengths(load_player_games())
    matchups = attach_lineup_diffs(matchups, lineups)

    variants = {
        "current margin model": MARGIN_COLS,
        "+ full roster (control)": MARGIN_COLS + ["diff_full"],
        "+ actual lineup (who played)": MARGIN_COLS + ["diff_lineup"],
    }
    for season in VALIDATION_SEASONS:
        train_seasons = [s for s in ALL_SEASONS if s < season]
        print(f"\n=== validation {season} ===")
        for name, cols in variants.items():
            r = evaluate(matchups, train_seasons, season, cols)
            extra = f"  lineup coef={r['lineup_coef']:.3f}" if r["lineup_coef"] is not None else ""
            print(f"{name:30s} margin MAE={r['margin_mae']:.3f}  log loss={r['log_loss']:.4f}  "
                  f"accuracy={r['accuracy']:.4f}{extra}")


if __name__ == "__main__":
    main()
