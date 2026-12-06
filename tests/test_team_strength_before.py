import pandas as pd
import pytest

from nba_win_prob.availability import team_strength_before
from nba_win_prob.availability import add_available_strength, team_strength_before

def test_team_strength_uses_only_that_teams_players_before_date():
    games = pd.DataFrame([
        {"player_id": 1, "team_id": 100, "game_date": "2024-10-20", "minutes": 36, "plus_minus": 48.0},
        {"player_id": 2, "team_id": 100, "game_date": "2024-10-20", "minutes": 36, "plus_minus": 0.0},
        {"player_id": 3, "team_id": 200, "game_date": "2024-10-20", "minutes": 36, "plus_minus": 99.0},
    ])
    result = team_strength_before(games, team_id=100, date="2024-10-24", out=set(), replacement_value=-1)
    value_1 = 48 * 48 / (36 + 480)
    # player 1: 36 of 240 minutes at value_1; player 2 at 0; 168 missing minutes at -1
    expected = 36 / 240 * value_1 + 36 / 240 * 0 + 168 / 240 * (-1)
    assert result == pytest.approx(expected)

def test_adds_home_minus_away_available_strength():
    player_games = pd.DataFrame([
        {"player_id": 1, "team_id": 100, "game_date": "2024-10-20", "minutes": 36, "plus_minus": 48.0},
        {"player_id": 2, "team_id": 100, "game_date": "2024-10-20", "minutes": 36, "plus_minus": 0.0},
        {"player_id": 3, "team_id": 200, "game_date": "2024-10-20", "minutes": 36, "plus_minus": 0.0},
    ])
    matchups = pd.DataFrame([
        {"game_id": "g1", "game_date": "2024-10-24", "home_team_id": 100, "away_team_id": 200},
    ])
    out = add_available_strength(matchups, player_games, replacement_value=-1)
    home = team_strength_before(player_games, 100, "2024-10-24", set(), -1)
    away = team_strength_before(player_games, 200, "2024-10-24", set(), -1)
    assert out.iloc[0]["diff_available_strength"] == pytest.approx(home - away)

def test_accepts_timestamp_dates():
    games = pd.DataFrame([
        {"player_id": 1, "team_id": 100, "game_date": "2024-10-20", "minutes": 36, "plus_minus": 48.0},
    ])
    result = team_strength_before(games, 100, pd.Timestamp("2024-10-24"), set(), -1)
    value_1 = 48 * 48 / (36 + 480)
    expected = 36 / 240 * value_1 + 204 / 240 * (-1)
    assert result == pytest.approx(expected)

def test_out_players_are_removed_from_the_home_team():
    player_games = pd.DataFrame([
        {"player_id": 1, "team_id": 100, "game_date": "2024-10-20", "minutes": 36, "plus_minus": 48.0},
        {"player_id": 2, "team_id": 100, "game_date": "2024-10-20", "minutes": 36, "plus_minus": 0.0},
        {"player_id": 3, "team_id": 200, "game_date": "2024-10-20", "minutes": 36, "plus_minus": 0.0},
    ])
    matchups = pd.DataFrame([
        {"game_id": "g1", "game_date": "2024-10-24", "home_team_id": 100, "away_team_id": 200},
    ])
    out = add_available_strength(matchups, player_games, replacement_value=-1, out={1})
    home = team_strength_before(player_games, 100, "2024-10-24", {1}, -1)
    away = team_strength_before(player_games, 200, "2024-10-24", set(), -1)
    assert out.iloc[0]["diff_available_strength"] == pytest.approx(home - away)