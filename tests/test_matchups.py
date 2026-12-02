import pandas as pd
import pytest
from nba_win_prob.matchups import build_matchups


@pytest.fixture
def featured_games():
    # two games, two teams each, values small enough to check by hand
    return pd.DataFrame({
        "game_id": ["1", "1", "2", "2"],
        "game_date": ["2015-11-01", "2015-11-01", "2015-11-03", "2015-11-03"],
        "season": ["2015-16"] * 4,
        "team_id": [10, 20, 10, 30],
        "team_abbr": ["AAA", "BBB", "AAA", "CCC"],
        "is_home": [True, False, False, True],
        "won": [1, 0, 0, 1],
        "win_pct_last10": [0.6, 0.4, 0.7, 0.5],
        "point_diff_last10": [3.0, -3.0, 1.0, -1.0],
        "rest_days": [2.0, 3.0, 2.0, 1.0],
    })


def test_matchup_table_has_one_row_per_game(featured_games):
    out = build_matchups(featured_games)
    assert out["game_id"].is_unique
    assert len(out) == 2


def test_diff_is_home_minus_away(featured_games):
    out = build_matchups(featured_games).set_index("game_id")
    # game 1: home 0.6 minus away 0.4
    assert out.loc["1", "diff_win_pct_last10"] == pytest.approx(0.2)
    # game 2: home 0.5 minus away 0.7
    assert out.loc["2", "diff_win_pct_last10"] == pytest.approx(-0.2)


def test_home_win_comes_from_home_team(featured_games):
    out = build_matchups(featured_games).set_index("game_id")
    assert out.loc["1", "home_win"] == 1
    assert out.loc["2", "home_win"] == 1


def test_rows_with_missing_features_are_dropped(featured_games):
    featured_games.loc[2, "win_pct_last10"] = float("nan")  # team 10 in game 2
    out = build_matchups(featured_games)
    assert list(out["game_id"]) == ["1"]

def test_matchups_accepts_extra_feature(featured_games):
    featured_games["venue_win_pct_last10"] = [0.5, 0.4, 0.6, 0.3]
    out = build_matchups(featured_games, features=["win_pct_last10", "venue_win_pct_last10"])
    assert "diff_venue_win_pct_last10" in out.columns
    # game 1: home team (row 0) 0.5 minus away team (row 1) 0.4
    assert out.set_index("game_id").loc["1", "diff_venue_win_pct_last10"] == pytest.approx(0.1)