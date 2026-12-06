import pandas as pd

from nba_win_prob.injuries import injury_name_to_full, match_injured_players


def test_full_name_from_report_name():
    assert injury_name_to_full("Braun, Christian") == "Christian Braun"
    assert injury_name_to_full("Holmes II, DaRon") == "DaRon Holmes II"
    assert injury_name_to_full("Pippen Jr., Scotty") == "Scotty Pippen Jr."


def test_matches_report_names_to_player_ids():
    players = pd.DataFrame([{"player": "Braun, Christian"}, {"player": "Nobody, Test"}])
    games = pd.DataFrame([{"player_id": 1, "player_name": "Christian Braun"}])
    out = match_injured_players(players, games)
    assert out.loc[0, "player_id"] == 1
    assert pd.isna(out.loc[1, "player_id"])