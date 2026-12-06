from collections import defaultdict, deque

import pandas as pd

from nba_win_prob.availability import team_strength

PRIOR_MINUTES = 480  # same shrinkage as player_value.py


def _strength(expected: dict, values: dict, out: set, replacement_value: float) -> float:
    players = [(minutes, values[pid]) for pid, minutes in expected.items() if pid not in out and pid in values]
    return team_strength(players, replacement_value)


def lineup_strengths(player_games: pd.DataFrame, replacement_value: float = -1.0,
                     last_n: int = 10, regular_minutes: float = 15.0) -> pd.DataFrame:
    """Per (game_id, team_id): strength with the full expected roster, and with the players who actually
    did not play (and usually do) removed. Uses only games from earlier dates."""
    games = player_games.copy()
    games["game_date"] = pd.to_datetime(games["game_date"])
    games["minutes"] = games["minutes"].fillna(0).astype(float)
    games["plus_minus"] = games["plus_minus"].fillna(0).astype(float)

    totals = defaultdict(lambda: defaultdict(lambda: [0.0, 0.0]))   # team -> player -> [minutes, plus_minus]
    recent = defaultdict(lambda: defaultdict(lambda: deque(maxlen=last_n)))  # team -> player -> last minutes
    rows = []

    for _, day in games.sort_values(["game_date", "game_id"]).groupby("game_date", sort=True):
        # features for every game of this date, from games before this date only
        for (game_id, team_id), grp in day.groupby(["game_id", "team_id"]):
            played = set(grp.loc[grp["minutes"] > 0, "player_id"].astype(int))
            expected = {pid: sum(q) / len(q) for pid, q in recent[team_id].items() if len(q) > 0}
            values = {pid: 48 * t[1] / (t[0] + PRIOR_MINUTES) for pid, t in totals[team_id].items()}
            out = {pid for pid, minutes in expected.items() if minutes >= regular_minutes and pid not in played}
            rows.append({
                "game_id": game_id,
                "team_id": team_id,
                "full_strength": _strength(expected, values, set(), replacement_value),
                "lineup_strength": _strength(expected, values, out, replacement_value),
            })
        # only now add this date's results, so later dates see them
        for row in day.itertuples():
            pid = int(row.player_id)
            totals[row.team_id][pid][0] += row.minutes
            totals[row.team_id][pid][1] += row.plus_minus
            recent[row.team_id][pid].append(row.minutes)

    return pd.DataFrame(rows, columns=["game_id", "team_id", "full_strength", "lineup_strength"])
