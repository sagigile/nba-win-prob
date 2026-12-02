import pytest
import pandas as pd

from nba_win_prob.player_value import expected_minutes_before, player_value_per_48, player_values_before

def test_value_is_per_48_minutes_with_shrinkage():
    # 60 minutes played, +12 total plus-minus
    games = [(36, 12), (24, 0)]  # (minutes, plus_minus)
    result = player_value_per_48(games)
    assert result == pytest.approx(48 * 12 / (60 + 480))


def test_no_games_gives_zero_value():
    assert player_value_per_48([]) == pytest.approx(0.0)

def test_values_use_only_games_before_the_date():
    games = pd.DataFrame([
        {"player_id": 1, "game_date": "2024-10-22", "minutes": 36, "plus_minus": 12.0},
        {"player_id": 1, "game_date": "2024-10-25", "minutes": 36, "plus_minus": -20.0},
    ])
    values = player_values_before(games, date="2024-10-24")
    # the game on 2024-10-25 must be ignored
    assert values[1] == pytest.approx(player_value_per_48([(36, 12.0)]))

def test_expected_minutes_is_average_of_last_games_before_date():
    games = pd.DataFrame([
        {"player_id": 1, "game_date": "2024-10-20", "minutes": 20, "plus_minus": 0},
        {"player_id": 1, "game_date": "2024-10-22", "minutes": 30, "plus_minus": 0},
        {"player_id": 1, "game_date": "2024-10-25", "minutes": 40, "plus_minus": 0},
    ])
    minutes = expected_minutes_before(games, date="2024-10-24", last_n=10)
    # the game on 2024-10-25 is after the date, so it must be ignored
    assert minutes[1] == pytest.approx(25.0)