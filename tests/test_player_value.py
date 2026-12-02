import pytest

from nba_win_prob.player_value import player_value_per_48


def test_value_is_per_48_minutes_with_shrinkage():
    # 60 minutes played, +12 total plus-minus
    games = [(36, 12), (24, 0)]  # (minutes, plus_minus)
    result = player_value_per_48(games)
    assert result == pytest.approx(48 * 12 / (60 + 480))


def test_no_games_gives_zero_value():
    assert player_value_per_48([]) == pytest.approx(0.0)