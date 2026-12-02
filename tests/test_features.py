import pandas as pd
import pytest
from nba_win_prob.features import add_rolling_features


@pytest.fixture
def team_games():
    # one team, 8 games in one season, results alternate win/loss
    return pd.DataFrame({
        "season": ["2015-16"] * 8,
        "team_id": [10] * 8,
        "game_id": [str(i) for i in range(8)],
        "game_date": pd.date_range("2015-11-01", periods=8, freq="2D").strftime("%Y-%m-%d"),
        "points_for": [100, 90, 105, 95, 110, 88, 102, 99],
        "points_against": [95, 100, 98, 97, 101, 99, 90, 100],
        "won": [1, 0, 1, 0, 1, 0, 1, 0],
    })


def test_rolling_feature_does_not_use_current_game(team_games):
    base = add_rolling_features(team_games, min_periods=1)
    changed = team_games.copy()
    changed.loc[5, "won"] = 1 - changed.loc[5, "won"]
    after = add_rolling_features(changed, min_periods=1)
    assert base.loc[5, "win_pct_last10"] == after.loc[5, "win_pct_last10"]


def test_rolling_features_are_nan_before_min_history(team_games):
    out = add_rolling_features(team_games, min_periods=5)
    assert out["win_pct_last10"].iloc[:5].isna().all()
    assert not out["win_pct_last10"].iloc[5:].isna().any()


def test_rolling_features_reset_by_season(team_games):
    second = team_games.copy()
    second["season"] = "2016-17"
    second["game_id"] = second["game_id"] + "b"
    second["game_date"] = pd.date_range("2016-11-01", periods=8, freq="2D").strftime("%Y-%m-%d")
    both = pd.concat([team_games, second], ignore_index=True)
    out = add_rolling_features(both, min_periods=1)
    first_of_second = out[out["season"] == "2016-17"].iloc[0]
    assert pd.isna(first_of_second["win_pct_last10"])