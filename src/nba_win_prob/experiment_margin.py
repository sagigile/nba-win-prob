import logging
from pathlib import Path

import numpy as np
import pandas as pd

from nba_win_prob.clean import clean_team_games
from nba_win_prob.margin_model import (
    MARGIN_COLS, TOTAL_COLS, build_margin_matchups, fit_margin_model, predict_margin_model,
)
from nba_win_prob.points import predict_linear

log = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = ROOT / "data" / "raw"
ALL_SEASONS = [f"{y}-{str(y + 1)[-2:]}" for y in range(2015, 2024)]  # 2015-16 .. 2023-24, 2024-25 never used here
VALIDATION_SEASONS = ["2022-23", "2023-24"]
LOGISTIC_COLS = ["diff_win_pct_last10", "diff_point_diff_last10", "diff_rest_days", "diff_venue_win_pct_last10"]


def fit_logistic(X: np.ndarray, y: np.ndarray, C: float = 1.0, iters: int = 50) -> np.ndarray:
    """Same model as sklearn's LogisticRegression (L2, C=1, intercept not penalized), fit by Newton steps."""
    Xb = np.column_stack([np.ones(len(X)), X])
    w = np.zeros(Xb.shape[1])
    penalty = np.eye(Xb.shape[1]) / C
    penalty[0, 0] = 0.0
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-(Xb @ w)))
        grad = Xb.T @ (p - y) + penalty @ w
        hess = Xb.T @ (Xb * (p * (1.0 - p))[:, None]) + penalty
        step = np.linalg.solve(hess, grad)
        w -= step
        if np.max(np.abs(step)) < 1e-8:
            break
    return w


def predict_logistic(w: np.ndarray, X: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-(np.column_stack([np.ones(len(X)), X]) @ w)))


def log_loss_np(y: np.ndarray, p: np.ndarray) -> float:
    p = np.clip(p, 1e-15, 1 - 1e-15)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def load_team_games() -> pd.DataFrame:
    frames = [pd.read_csv(CACHE_DIR / f"{s}.csv", dtype={"game_id": str}) for s in ALL_SEASONS]
    return clean_team_games(pd.concat(frames, ignore_index=True))


def evaluate(matchups: pd.DataFrame, train_seasons: list[str], test_season: str) -> dict:
    train = matchups[matchups["season"].isin(train_seasons)]
    test = matchups[matchups["season"] == test_season]
    y = test["home_win"].to_numpy(float)

    mu, sd = train[LOGISTIC_COLS].mean(), train[LOGISTIC_COLS].std()
    w = fit_logistic(((train[LOGISTIC_COLS] - mu) / sd).to_numpy(), train["home_win"].to_numpy(float))
    p_log = predict_logistic(w, ((test[LOGISTIC_COLS] - mu) / sd).to_numpy())

    model = fit_margin_model(train)
    preds = predict_margin_model(model, test)
    p_margin = preds["margin_win_prob"].to_numpy()
    test_margin = test["margin"].to_numpy(float)
    test_total = test["total"].to_numpy(float)

    return {
        "games": len(test),
        "logistic": {"accuracy": float(np.mean((p_log >= 0.5) == y)), "log_loss": log_loss_np(y, p_log),
                     "brier": float(np.mean((p_log - y) ** 2))},
        "margin": {"accuracy": float(np.mean((p_margin >= 0.5) == y)), "log_loss": log_loss_np(y, p_margin),
                   "brier": float(np.mean((p_margin - y) ** 2)), "sigma": model["sigma"],
                   "margin_mae": float(np.mean(np.abs(test_margin - preds["pred_margin"].to_numpy()))),
                   "margin_mae_baseline": float(np.mean(np.abs(test_margin - train["margin"].mean())))},
        "total_mae": float(np.mean(np.abs(test_total - preds["pred_total"].to_numpy()))),
        "total_mae_baseline": float(np.mean(np.abs(test_total - train["total"].mean()))),
    }


def main():
    matchups = build_margin_matchups(load_team_games())
    for season in VALIDATION_SEASONS:
        train_seasons = [s for s in ALL_SEASONS if s < season]
        r = evaluate(matchups, train_seasons, season)
        print(f"\n=== validation {season} ({r['games']} games) ===")
        print(f"logistic   accuracy={r['logistic']['accuracy']:.4f}  log_loss={r['logistic']['log_loss']:.4f}"
              f"  brier={r['logistic']['brier']:.4f}")
        m = r["margin"]
        print(f"margin     accuracy={m['accuracy']:.4f}  log_loss={m['log_loss']:.4f}  brier={m['brier']:.4f}"
              f"  sigma={m['sigma']:.2f}")
        print(f"  margin MAE {m['margin_mae']:.2f} (always-average {m['margin_mae_baseline']:.2f})")
        print(f"  total  MAE {r['total_mae']:.2f} (always-average {r['total_mae_baseline']:.2f})")


if __name__ == "__main__":
    main()
