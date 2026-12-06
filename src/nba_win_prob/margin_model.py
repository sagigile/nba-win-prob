import math

import numpy as np
import pandas as pd

from nba_win_prob.features import add_rolling_features, add_venue_form
from nba_win_prob.matchups import build_matchups
from nba_win_prob.points import add_points_form, fit_linear, predict_linear, win_prob_from_margin

FORM = ["win_pct_last10", "point_diff_last10", "rest_days", "venue_win_pct_last10",
        "pts_for_last10", "pts_against_last10"]
MARGIN_COLS = ["diff_pts_for_last10", "diff_pts_against_last10", "diff_rest_days", "diff_venue_win_pct_last10"]
TOTAL_COLS = ["sum_pts_for", "sum_pts_against"]


def build_margin_matchups(team_games: pd.DataFrame) -> pd.DataFrame:
    """One row per game: the diffs and sums of recent form, plus the real margin and total when known."""
    featured = add_points_form(add_venue_form(add_rolling_features(team_games)))
    matchups = build_matchups(featured, features=FORM)

    home = featured[featured["is_home"]].set_index("game_id")
    away = featured[~featured["is_home"]].set_index("game_id")
    scores = pd.DataFrame({
        "margin": home["points_for"] - away["points_for"],
        "total": home["points_for"] + away["points_for"],
        "sum_pts_for": home["pts_for_last10"] + away["pts_for_last10"],
        "sum_pts_against": home["pts_against_last10"] + away["pts_against_last10"],
    }).reset_index()
    return matchups.merge(scores, on="game_id")


def fit_margin_model(train: pd.DataFrame, margin_cols: list[str] = MARGIN_COLS) -> dict:
    """Fit the margin and total regressions on completed games, and the spread of the margin errors."""
    m_x = train[margin_cols].to_numpy(float)
    m_coef = fit_linear(m_x, train["margin"].to_numpy(float))
    sigma = float(np.std(train["margin"].to_numpy(float) - predict_linear(m_coef, m_x)))
    t_coef = fit_linear(train[TOTAL_COLS].to_numpy(float), train["total"].to_numpy(float))
    return {"margin_coef": m_coef, "total_coef": t_coef, "sigma": sigma}


def predict_margin_model(model: dict, rows: pd.DataFrame, margin_cols: list[str] = MARGIN_COLS) -> pd.DataFrame:
    """Predicted margin, total, both teams' points, and the home win probability implied by the margin."""
    margin = predict_linear(model["margin_coef"], rows[margin_cols].to_numpy(float))
    total = predict_linear(model["total_coef"], rows[TOTAL_COLS].to_numpy(float))
    return pd.DataFrame({
        "game_id": rows["game_id"].to_numpy(),
        "pred_margin": margin,
        "pred_total": total,
        "pred_home_pts": (total + margin) / 2,
        "pred_away_pts": (total - margin) / 2,
        "margin_win_prob": win_prob_from_margin(margin, model["sigma"]),
    })


def fill_margin_results(preds: pd.DataFrame, outcomes: dict) -> pd.DataFrame:
    """Record each finished game's points and result once. outcomes maps game_id to (home_pts, away_pts)."""
    out = preds.copy()
    for i, game_id in out["game_id"].items():
        if pd.isna(out.at[i, "actual_home_pts"]) and game_id in outcomes:
            home_pts, away_pts = outcomes[game_id]
            out.at[i, "actual_home_pts"] = home_pts
            out.at[i, "actual_away_pts"] = away_pts
            out.at[i, "actual_home_win"] = int(home_pts > away_pts)
    return out
