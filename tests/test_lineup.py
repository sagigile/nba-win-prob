import pytest
import pandas as pd

from nba_win_prob.lineup import lineup_strengths


def _row(game_id, date, team_id, player_id, minutes, plus_minus=0):
    return {"season": "2024-25", "game_id": game_id, "game_date": date, "team_id": team_id,
            "player_id": player_id, "player_name": f"P{player_id}", "minutes": minutes,
            "plus_minus": plus_minus}


def _history():
    rows = []
    for i, date in enumerate(["2024-10-01", "2024-10-02", "2024-10-03"]):
        rows.append(_row(f"g{i}", date, 1, 1, 30))   # a regular starter
        rows.append(_row(f"g{i}", date, 1, 2, 10))   # a bench player
    return rows


def test_absent_regular_lowers_the_lineup_strength_but_not_the_full_roster():
    rows = _history() + [_row("g3", "2024-10-05", 1, 2, 12)]  # the starter does not play in g3
    out = lineup_strengths(pd.DataFrame(rows)).set_index(["game_id", "team_id"])
    game = out.loc[("g3", 1)]
    assert game["lineup_strength"] < game["full_strength"]


def test_players_who_played_are_not_marked_out():
    rows = _history() + [_row("g3", "2024-10-05", 1, 1, 30), _row("g3", "2024-10-05", 1, 2, 10)]
    out = lineup_strengths(pd.DataFrame(rows)).set_index(["game_id", "team_id"])
    game = out.loc[("g3", 1)]
    assert game["lineup_strength"] == game["full_strength"]


def test_first_game_has_no_history_so_both_strengths_are_the_replacement():
    out = lineup_strengths(pd.DataFrame([_row("g0", "2024-10-01", 1, 1, 30)])).iloc[0]
    assert out["full_strength"] == -1.0
    assert out["lineup_strength"] == -1.0


def _team_history(team_id, starter, bench):
    rows = []
    for i, date in enumerate(["2024-10-01", "2024-10-02", "2024-10-03"]):
        rows.append(_row(f"t{team_id}-{i}", date, team_id, starter, 30))
        rows.append(_row(f"t{team_id}-{i}", date, team_id, bench, 10))
    return rows


def test_live_lineup_matches_the_history_when_out_is_who_did_not_play():
    from nba_win_prob.lineup import team_lineup_before

    rows = _history() + [_row("g3", "2024-10-05", 1, 2, 12)]  # the starter does not play in g3
    player_games = pd.DataFrame(rows)
    history = lineup_strengths(player_games).set_index(["game_id", "team_id"])
    _, live_lineup = team_lineup_before(player_games, 1, "2024-10-05", out_ids={1}, replacement_value=-1.0)
    assert live_lineup == pytest.approx(history.loc[("g3", 1), "lineup_strength"])


def test_live_out_ignores_players_who_are_not_regulars():
    from nba_win_prob.lineup import team_lineup_before

    player_games = pd.DataFrame(_history())  # player 2 is a bench player, about 10 minutes
    full, lineup = team_lineup_before(player_games, 1, "2024-10-05", out_ids={2}, replacement_value=-1.0)
    assert lineup == full


def test_add_lineup_strength_marks_the_home_side_down_when_its_starter_is_out():
    from nba_win_prob.lineup import add_lineup_strength

    player_games = pd.DataFrame(_team_history(1, starter=1, bench=2) + _team_history(2, starter=3, bench=4))
    matchups = pd.DataFrame({"game_id": ["g9"], "game_date": ["2024-10-05"],
                             "home_team_id": [1], "away_team_id": [2]})
    healthy = add_lineup_strength(matchups, player_games, -1.0)
    injured = add_lineup_strength(matchups, player_games, -1.0, out_ids={1})
    assert healthy.loc[0, "diff_lineup"] == pytest.approx(healthy.loc[0, "diff_full"])
    assert injured.loc[0, "diff_lineup"] < injured.loc[0, "diff_full"]
    assert injured.loc[0, "diff_full"] == pytest.approx(healthy.loc[0, "diff_full"])


def test_attach_lineup_diffs_joins_home_and_away_strengths_by_game_and_team():
    from nba_win_prob.lineup import attach_lineup_diffs

    matchups = pd.DataFrame({"game_id": ["7"], "home_team_id": [1], "away_team_id": [2]})
    lineups = pd.DataFrame({"game_id": ["7", "7"], "team_id": [1, 2],
                            "full_strength": [2.0, 0.5], "lineup_strength": [1.0, 0.5]})
    out = attach_lineup_diffs(matchups, lineups)
    assert out.loc[0, "diff_full"] == pytest.approx(1.5)
    assert out.loc[0, "diff_lineup"] == pytest.approx(0.5)
