import pytest

from nba_win_prob.availability import player_contribution


def test_contribution_of_star_over_replacement():
    # 36 of 240 team minutes, value +8 vs a replacement at -1
    result = player_contribution(minutes=36, value=8, replacement_value=-1)
    assert result == pytest.approx(1.35)


def test_player_with_no_minutes_contributes_nothing():
    result = player_contribution(minutes=0, value=8, replacement_value=-1)
    assert result == pytest.approx(0.0)