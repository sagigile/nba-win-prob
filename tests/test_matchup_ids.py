import pandas as pd

from nba_win_prob.matchups import build_matchups


def test_matchups_carry_team_ids():
    team_games = pd.DataFrame([
        {"game_id": "g1", "game_date": "2024-10-24", "season": "2024-25", "team_id": 100,
         "team_abbr": "AAA", "is_home": True, "won": True,
         "win_pct_last10": 0.6, "point_diff_last10": 3.0, "rest_days": 2.0},
        {"game_id": "g1", "game_date": "2024-10-24", "season": "2024-25", "team_id": 200,
         "team_abbr": "BBB", "is_home": False, "won": False,
         "win_pct_last10": 0.4, "point_diff_last10": -3.0, "rest_days": 1.0},
    ])
    out = build_matchups(team_games)
    assert out.iloc[0]["home_team_id"] == 100
    assert out.iloc[0]["away_team_id"] == 200