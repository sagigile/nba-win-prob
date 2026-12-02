import pandas as pd
import pytest
from nba_win_prob.clean import clean_team_games


@pytest.fixture
def sample_frame():
    # two games, two teams each, small enough to check by hand
    return pd.DataFrame({
        "game_id": ["1", "1", "2", "2"],
        "game_date": ["2015-10-27", "2015-10-27", "2015-10-28", "2015-10-28"],
        "team_id": [10, 20, 10, 30],
        "team_abbr": ["AAA", "BBB", "AAA", "CCC"],
        "is_home": [True, False, False, True],
        "opponent_abbr": ["BBB", "AAA", "CCC", "AAA"],
        "points_for": [100, 90, 95, 110],
        "points_against": [90, 100, 110, 95],
    })


def test_games_without_final_score_are_dropped(sample_frame):
    sample_frame.loc[0, "points_for"] = None
    out = clean_team_games(sample_frame)
    assert not out["points_for"].isna().any()


def test_matchup_table_has_one_row_per_game(sample_frame):
    doubled = pd.concat([sample_frame, sample_frame])
    out = clean_team_games(doubled)
    assert not out.duplicated(["game_id", "team_id"]).any()


def test_won_is_one_when_team_scored_more(sample_frame):
    out = clean_team_games(sample_frame)
    winner = out[(out["game_id"] == "1") & (out["team_id"] == 10)].iloc[0]
    loser = out[(out["game_id"] == "1") & (out["team_id"] == 20)].iloc[0]
    assert winner["won"] == 1
    assert loser["won"] == 0
    