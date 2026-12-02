import pandas as pd
import pytest
from nba_win_prob.features import add_rolling_features, add_venue_form, add_opponent_strength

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

@pytest.fixture
def venue_games():
    return pd.DataFrame({
        "season": ["2015-16"] * 6,
        "team_id": [10] * 6,
        "game_id": [str(i) for i in range(6)],
        "game_date": pd.date_range("2015-11-01", periods=6, freq="2D").strftime("%Y-%m-%d"),
        "is_home": [True, False, True, False, True, True],
        "won": [1, 0, 0, 1, 1, 1],
    })


def test_venue_form_uses_only_games_at_the_same_venue(venue_games):
    out = add_venue_form(venue_games, min_periods=1)
    # row 4 is a home game; earlier home games are rows 0 (won) and 2 (lost)
    assert out.loc[4, "venue_win_pct_last10"] == pytest.approx(0.5)
    # row 3 is an away game; the only earlier away game (row 1) was lost
    assert out.loc[3, "venue_win_pct_last10"] == pytest.approx(0.0)


def test_venue_form_does_not_use_current_game(venue_games):
    base = add_venue_form(venue_games, min_periods=1)
    changed = venue_games.copy()
    changed.loc[4, "won"] = 1 - changed.loc[4, "won"]
    after = add_venue_form(changed, min_periods=1)
    assert base.loc[4, "venue_win_pct_last10"] == after.loc[4, "venue_win_pct_last10"]


@pytest.fixture
def three_games():
    # team 10 vs team 20 in three games; team 20 wins game 0, loses game 1, wins game 2
    rows = []
    results_20 = [1, 0, 1]
    for i, date in enumerate(["2015-11-01", "2015-11-03", "2015-11-05"]):
        rows.append({"season": "2015-16", "game_id": str(i), "game_date": date,
                     "team_id": 10, "team_abbr": "AAA", "opponent_abbr": "BBB", "won": 1 - results_20[i]})
        rows.append({"season": "2015-16", "game_id": str(i), "game_date": date,
                     "team_id": 20, "team_abbr": "BBB", "opponent_abbr": "AAA", "won": results_20[i]})
    return pd.DataFrame(rows)


def test_opponent_strength_uses_only_earlier_games(three_games):
    out = add_opponent_strength(three_games, min_periods=1)
    team10 = out[out["team_id"] == 10].reset_index(drop=True)
    # before game 2, team 20 had won game 0 and lost... no: it won game 0 and lost game 1,
    # so its record before game 1 is 1.0. Game 2 must use that, and not game 2's own result.
    assert team10.loc[2, "opp_strength_last10"] == pytest.approx(1.0)


def test_opponent_strength_does_not_use_current_game(three_games):
    base = add_opponent_strength(three_games, min_periods=1)
    changed = three_games.copy()
    changed.loc[5, "won"] = 1 - changed.loc[5, "won"]  # team 20's result in game 2
    after = add_opponent_strength(changed, min_periods=1)
    base_val = base[base["team_id"] == 10].reset_index(drop=True).loc[2, "opp_strength_last10"]
    after_val = after[after["team_id"] == 10].reset_index(drop=True).loc[2, "opp_strength_last10"]
    assert base_val == after_val