import pandas as pd

from nba_win_prob.dashboard_data import missing_players_by_abbr


def test_missing_players_are_grouped_by_team_abbreviation():
    injuries = pd.DataFrame([
        {"player": "Holmgren, Chet", "team": "Oklahoma City Thunder", "status": "Out", "reason": "Injury"},
        {"player": "Braun, Christian", "team": "Denver Nuggets", "status": "Questionable", "reason": "Injury"},
        {"player": "Barlow, Dominick", "team": "Philadelphia 76ers", "status": "Doubtful", "reason": "Injury"},
    ])
    result = missing_players_by_abbr(injuries)
    assert result == {"OKC": ["Holmgren, Chet"], "PHI": ["Barlow, Dominick"]}


def test_g_league_players_are_not_listed_as_missing():
    injuries = pd.DataFrame([
        {"player": "Holmgren, Chet", "team": "Oklahoma City Thunder", "status": "Out", "reason": "Injury"},
        {"player": "Smith, John", "team": "Houston Rockets", "status": "Out", "reason": "G League - Two-Way"},
    ])
    result = missing_players_by_abbr(injuries)
    assert result == {"OKC": ["Holmgren, Chet"]}