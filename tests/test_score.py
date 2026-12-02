import numpy as np
import pandas as pd
from nba_win_prob.score import fill_outcomes


def test_fill_outcomes_fills_only_blank_rows():
    preds = pd.DataFrame({
        "game_id": ["1", "2"],
        "home_win_prob": [0.6, 0.4],
        "actual_home_win": [np.nan, 0.0],
    })
    out = fill_outcomes(preds, {"1": 1, "2": 1})
    assert out.loc[0, "actual_home_win"] == 1
    assert out.loc[1, "actual_home_win"] == 0.0  # already recorded, never overwritten


def test_fill_outcomes_leaves_unfinished_games_blank():
    preds = pd.DataFrame({"game_id": ["1"], "home_win_prob": [0.6], "actual_home_win": [np.nan]})
    out = fill_outcomes(preds, {})
    assert np.isnan(out.loc[0, "actual_home_win"])


def test_fill_outcomes_never_changes_probabilities():
    preds = pd.DataFrame({"game_id": ["1"], "home_win_prob": [0.6], "actual_home_win": [np.nan]})
    out = fill_outcomes(preds, {"1": 0})
    assert out.loc[0, "home_win_prob"] == 0.6