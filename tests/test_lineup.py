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
