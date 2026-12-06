import pandas as pd

from nba_win_prob.elo import HOME_ADVANTAGE, elo_probabilities


def _games(rows):
    out = []
    for gid, date, home, away, home_pts, away_pts in rows:
        out.append({"game_id": gid, "game_date": date, "season": "2024-25", "team_id": home,
                    "is_home": True, "points_for": home_pts, "points_against": away_pts,
                    "won": int(home_pts > away_pts)})
        out.append({"game_id": gid, "game_date": date, "season": "2024-25", "team_id": away,
                    "is_home": False, "points_for": away_pts, "points_against": home_pts,
                    "won": int(away_pts > home_pts)})
    return pd.DataFrame(out)


def test_first_game_uses_equal_ratings_plus_home_advantage():
    probs = elo_probabilities(_games([("1", "2024-10-01", 10, 20, 100, 90)]))
    expected = 1 / (1 + 10 ** (-HOME_ADVANTAGE / 400))
    assert abs(probs["1"] - expected) < 1e-9


def test_probability_for_a_game_uses_only_earlier_games():
    # team 10 beats team 20 in game 1; game 2 is predicted after that result
    probs = elo_probabilities(_games([
        ("1", "2024-10-01", 10, 20, 120, 100),
        ("2", "2024-10-03", 20, 10, 100, 99),
    ]))
    # team 10 (away in game 2) is now rated higher, so the home team's probability is lower than the first game's
    assert probs["2"] < probs["1"]
