import pandas as pd

from nba_win_prob.dashboard import render_dashboard


def test_upcoming_game_shows_injury_adjusted_probability_and_missing_players():
    preds = pd.DataFrame([{
        "game_date": "2026-12-06", "game_id": "1",
        "home_team": "OKC", "away_team": "LAL",
        "home_win_prob": 0.524, "actual_home_win": None,
    }])
    avail = pd.DataFrame([{"game_id": "1", "home_win_prob": 0.37}])
    missing = {"OKC": ["Holmgren, Chet"]}
    html = render_dashboard(preds, "2026-12-06 13:00", avail=avail, missing=missing)
    assert "37%" in html
    assert "Holmgren, Chet" in html