import pandas as pd

from nba_win_prob.score_avail import score_predictions


def test_fills_only_unscored_games_and_keeps_existing_results():
    preds = pd.DataFrame({
        "game_id": ["1", "2"],
        "home_win_prob": [0.6, 0.4],
        "actual_home_win": [0, None],
    })
    out = score_predictions(preds, {"1": 1, "2": 1})
    assert out.loc[out["game_id"] == "1", "actual_home_win"].iloc[0] == 0
    assert out.loc[out["game_id"] == "2", "actual_home_win"].iloc[0] == 1