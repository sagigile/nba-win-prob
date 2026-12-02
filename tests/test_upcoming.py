import pandas as pd
import pytest
from nba_win_prob.features import add_rolling_features
from nba_win_prob.upcoming import make_upcoming_rows


@pytest.fixture
def history():
    # team 10's three completed games: won, lost, lost
    return pd.DataFrame({
        "season": ["2015-16"] * 3,
        "team_id": [10] * 3,
        "team_abbr": ["AAA"] * 3,
        "opponent_abbr": ["BBB"] * 3,
        "is_home": [True, False, True],
        "game_id": ["0", "1", "2"],
        "game_date": ["2015-11-01", "2015-11-03", "2015-11-05"],
        "points_for": [100, 90, 95],
        "points_against": [90, 100, 110],
        "won": [1, 0, 0],
    })


@pytest.fixture
def upcoming():
    return pd.DataFrame([{
        "season": "2015-16", "game_id": "3", "game_date": "2015-11-07",
        "home_team_id": 10, "home_abbr": "AAA", "away_team_id": 20, "away_abbr": "BBB",
    }])


def test_make_upcoming_rows_has_one_row_per_team_and_no_result(upcoming):
    rows = make_upcoming_rows(upcoming)
    assert len(rows) == 2
    assert rows["won"].isna().all()
    home_row = rows[rows["team_id"] == 10].iloc[0]
    assert bool(home_row["is_home"]) is True


def test_upcoming_game_uses_all_completed_games(history, upcoming):
    combined = pd.concat([history, make_upcoming_rows(upcoming)], ignore_index=True)
    out = add_rolling_features(combined, min_periods=1)
    pred_row = out[(out["game_id"] == "3") & (out["team_id"] == 10)].iloc[0]
    # team 10 won 1 of its 3 completed games, including the most recent one
    assert pred_row["win_pct_last10"] == pytest.approx(1 / 3)