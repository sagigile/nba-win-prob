import numpy as np
import pandas as pd

from nba_win_prob.margin_model import MARGIN_COLS, TOTAL_COLS, fill_margin_results, predict_margin_model


def test_fill_margin_results_records_points_once():
    preds = pd.DataFrame([{"game_id": "1", "actual_home_win": np.nan, "actual_home_pts": np.nan,
                           "actual_away_pts": np.nan}])
    filled = fill_margin_results(preds, {"1": (110, 100)})
    assert filled.loc[0, "actual_home_win"] == 1
    assert filled.loc[0, "actual_home_pts"] == 110
    assert filled.loc[0, "actual_away_pts"] == 100

    # a result that is already recorded is never overwritten
    again = fill_margin_results(filled, {"1": (90, 100)})
    assert again.loc[0, "actual_home_pts"] == 110
    assert again.loc[0, "actual_home_win"] == 1


def test_predicted_points_add_up_to_the_predicted_total_and_margin():
    model = {"margin_coef": np.array([4.0, 0, 0, 0, 0]), "total_coef": np.array([200.0, 0.0, 0.0]), "sigma": 13.0}
    rows = pd.DataFrame([{"game_id": "1", **{c: 0.0 for c in MARGIN_COLS + TOTAL_COLS}}])
    out = predict_margin_model(model, rows).iloc[0]
    assert np.isclose(out["pred_margin"], 4.0)
    assert np.isclose(out["pred_total"], 200.0)
    assert np.isclose(out["pred_home_pts"] - out["pred_away_pts"], out["pred_margin"])
    assert np.isclose(out["pred_home_pts"] + out["pred_away_pts"], out["pred_total"])
