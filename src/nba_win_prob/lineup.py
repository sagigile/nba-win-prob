from collections import defaultdict, deque

import pandas as pd

from nba_win_prob.availability import team_available_strength, team_strength
from nba_win_prob.player_value import expected_minutes_before, player_values_before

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


def team_lineup_before(player_games: pd.DataFrame, team_id: int, date, out_ids: set[int],
                       replacement_value: float, last_n: int = 10,
                       regular_minutes: float = 15.0) -> tuple[float, float]:
    """(full_strength, lineup_strength) of one team on a date, using only earlier games.

    out_ids: players reported out or doubtful. Only regulars (expected minutes >= regular_minutes)
    count as missing, the same rule as lineup_strengths.
    """
    team_games = player_games[player_games["team_id"] == team_id]
    values = player_values_before(team_games, date)
    expected = expected_minutes_before(team_games, date, last_n=last_n)
    regulars_out = {pid for pid in out_ids if expected.get(pid, 0.0) >= regular_minutes}
    full = team_available_strength(expected, values, set(), replacement_value)
    lineup = team_available_strength(expected, values, regulars_out, replacement_value)
    return full, lineup


def add_lineup_strength(matchups: pd.DataFrame, player_games: pd.DataFrame, replacement_value: float,
                        out_ids: set[int] = frozenset(), last_n: int = 10,
                        regular_minutes: float = 15.0) -> pd.DataFrame:
    """Add diff_full and diff_lineup (home minus away). out_ids applies to every row,
    so use it only for upcoming games."""
    out = matchups.copy()
    full_diffs, lineup_diffs = [], []
    for row in matchups.itertuples():
        home_full, home_lineup = team_lineup_before(player_games, row.home_team_id, row.game_date, out_ids,
                                                    replacement_value, last_n, regular_minutes)
        away_full, away_lineup = team_lineup_before(player_games, row.away_team_id, row.game_date, out_ids,
                                                    replacement_value, last_n, regular_minutes)
        full_diffs.append(home_full - away_full)
        lineup_diffs.append(home_lineup - away_lineup)
    out["diff_full"] = full_diffs
    out["diff_lineup"] = lineup_diffs
    return out


def attach_lineup_diffs(matchups: pd.DataFrame, lineups: pd.DataFrame) -> pd.DataFrame:
    """Join lineup_strengths output onto matchups as diff_full and diff_lineup (home minus away)."""
    lineups = lineups.assign(game_id=lineups["game_id"].astype(str))
    home = lineups.rename(columns={"team_id": "home_team_id", "full_strength": "home_full",
                                   "lineup_strength": "home_lineup"})
    away = lineups.rename(columns={"team_id": "away_team_id", "full_strength": "away_full",
                                   "lineup_strength": "away_lineup"})
    out = matchups.assign(game_id=matchups["game_id"].astype(str))
    out = out.merge(home, on=["game_id", "home_team_id"]).merge(away, on=["game_id", "away_team_id"])
    out["diff_full"] = out["home_full"] - out["away_full"]
    out["diff_lineup"] = out["home_lineup"] - out["away_lineup"]
    return out.drop(columns=["home_full", "home_lineup", "away_full", "away_lineup"])

