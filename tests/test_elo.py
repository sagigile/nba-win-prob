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


def test_upcoming_games_get_a_probability_without_changing_ratings():
    import numpy as np
    history = _games([("1", "2024-10-01", 10, 20, 120, 100)])
    upcoming = _games([("2", "2024-10-03", 10, 20, 0, 0)])
    upcoming["won"] = np.nan
    combined = pd.concat([history, upcoming], ignore_index=True)
    with_upcoming = elo_probabilities(combined)
    without = elo_probabilities(history)
    # the upcoming game gets a probability, and the history's ratings are unchanged by it
    assert "2" in with_upcoming.index
    assert with_upcoming["1"] == without["1"]
    # a third game after the upcoming one sees the same ratings as if the upcoming game were absent
    third = _games([("3", "2024-10-05", 10, 20, 0, 0)])
    third_after = elo_probabilities(pd.concat([combined, third], ignore_index=True))
    third_before = elo_probabilities(pd.concat([history, third], ignore_index=True))
    assert abs(third_after["3"] - third_before["3"]) < 1e-12
