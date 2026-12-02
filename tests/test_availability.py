import pytest

from nba_win_prob.availability import player_contribution, team_available_strength, team_strength

def test_contribution_of_star_over_replacement():
    # 36 of 240 team minutes, value +8 vs a replacement at -1
    result = player_contribution(minutes=36, value=8, replacement_value=-1)
    assert result == pytest.approx(1.35)


def test_player_with_no_minutes_contributes_nothing():
    result = player_contribution(minutes=0, value=8, replacement_value=-1)
    assert result == pytest.approx(0.0)

def test_losing_star_drops_strength_by_his_contribution():
    # full strength: star 36 min at +8, the rest 204 min at +2
    full = team_strength([(36, 8), (204, 2)], replacement_value=-1)
    # star out: his 36 minutes go to a replacement at -1
    without_star = team_strength([(204, 2)], replacement_value=-1)
    assert full == pytest.approx(2.9)
    assert without_star == pytest.approx(1.55)
    assert full - without_star == pytest.approx(
        player_contribution(minutes=36, value=8, replacement_value=-1)
    )

def test_available_strength_skips_out_players():
    expected = {1: 36, 2: 204}   # player id -> expected minutes
    values = {1: 8, 2: 2}        # player id -> value
    assert team_available_strength(expected, values, out=set(), replacement_value=-1) == pytest.approx(2.9)
    assert team_available_strength(expected, values, out={1}, replacement_value=-1) == pytest.approx(1.55)