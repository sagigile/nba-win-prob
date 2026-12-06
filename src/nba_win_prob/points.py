import math

import numpy as np
import pandas as pd


def add_points_form(team_games: pd.DataFrame, window: int = 10, min_periods: int = 5) -> pd.DataFrame:
    """Each team's recent points scored and allowed, computed only from games before each row."""
    df = team_games.copy()
    df["game_date"] = pd.to_datetime(df["game_date"])
    df = df.sort_values(["game_date", "game_id"]).reset_index(drop=True)

    # shift(1): a game's form uses only the games that came before it
    team_season = df.groupby(["team_id", "season"])
    df["prev_pts_for"] = team_season["points_for"].shift(1)
    df["prev_pts_against"] = team_season["points_against"].shift(1)

    team_season = df.groupby(["team_id", "season"])
    df["pts_for_last10"] = team_season["prev_pts_for"].transform(
        lambda s: s.rolling(window, min_periods=min_periods).mean())
    df["pts_against_last10"] = team_season["prev_pts_against"].transform(
        lambda s: s.rolling(window, min_periods=min_periods).mean())

    return df.drop(columns=["prev_pts_for", "prev_pts_against"])


def fit_linear(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Least-squares coefficients. The first value is the intercept."""
    Xb = np.column_stack([np.ones(len(X)), X])
    coef, *_ = np.linalg.lstsq(Xb, y, rcond=None)
    return coef


def predict_linear(coef: np.ndarray, X: np.ndarray) -> np.ndarray:
    return np.column_stack([np.ones(len(X)), X]) @ coef


def win_prob_from_margin(margin, sigma: float) -> np.ndarray:
    """P(home team wins), if the final margin is normal around the predicted margin with spread sigma."""
    margin = np.asarray(margin, dtype=float)
    return np.array([0.5 * (1.0 + math.erf(m / (sigma * math.sqrt(2.0)))) for m in margin])
