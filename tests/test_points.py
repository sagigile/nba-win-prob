import numpy as np
import pandas as pd

from nba_win_prob.points import add_points_form, fit_linear, predict_linear, win_prob_from_margin


def _team_games(points_for):
    rows = []
    for i, pf in enumerate(points_for):
        rows.append({"game_id": f"g{i}", "game_date": f"2024-10-{i + 1:02d}", "season": "2024-25",
                     "team_id": 1, "points_for": pf, "points_against": 100, "won": 0})
    return pd.DataFrame(rows)


def test_points_form_uses_only_earlier_games():
    df = add_points_form(_team_games([110] * 5 + [120] * 3), window=10, min_periods=5)
    # the 6th game sees only the five earlier games, all 110, and never its own 120
    assert df.loc[5, "pts_for_last10"] == 110
    assert df.loc[5, "pts_against_last10"] == 100


def test_points_form_is_missing_before_min_periods():
    df = add_points_form(_team_games([110] * 5), window=10, min_periods=5)
    assert pd.isna(df.loc[4, "pts_for_last10"])


def test_fit_linear_recovers_exact_line():
    X = np.array([[1.0], [2.0], [3.0], [4.0]])
    y = 2.0 + 3.0 * X[:, 0]
    coef = fit_linear(X, y)
    assert np.allclose(coef, [2.0, 3.0])
    assert np.allclose(predict_linear(coef, X), y)


def test_zero_margin_is_fifty_fifty_and_bigger_margin_is_more_likely():
    p = win_prob_from_margin(np.array([0.0, 5.0, -5.0]), sigma=12.0)
    assert np.isclose(p[0], 0.5)
    assert p[1] > 0.5 > p[2]
    assert np.isclose(p[1] + p[2], 1.0)
