import pandas as pd

from nba_win_prob.player_value import expected_minutes_before, player_values_before

TEAM_MINUTES_PER_GAME = 240  # 5 players on the floor x 48 minutes


def player_contribution(minutes: float, value: float, replacement_value: float) -> float:
    """How much a player adds over the replacement who plays his minutes."""
    return minutes / TEAM_MINUTES_PER_GAME * (value - replacement_value)


def team_strength(players: list[tuple[float, float]], replacement_value: float) -> float:
    """Team value per game, from (minutes, value) of the players available.

    Minutes nobody available plays are given to a replacement.
    """
    played = sum(minutes for minutes, _ in players)
    missing = TEAM_MINUTES_PER_GAME - played
    available = sum(minutes / TEAM_MINUTES_PER_GAME * value for minutes, value in players)
    return available + missing / TEAM_MINUTES_PER_GAME * replacement_value


def team_available_strength(
    expected: dict[int, float],
    values: dict[int, float],
    out: set[int],
    replacement_value: float,
) -> float:
    """Team strength from expected minutes per player id, skipping players who are out
    or have no value yet."""
    players = [
        (minutes, values[player_id])
        for player_id, minutes in expected.items()
        if player_id not in out and player_id in values
    ]
    return team_strength(players, replacement_value)


def team_strength_before(
    player_games: pd.DataFrame,
    team_id: int,
    date: str,
    out: set[int],
    replacement_value: float,
    last_n: int = 10,
) -> float:
    """Available strength of one team on a date, using only that team's earlier games."""
    team_games = player_games[player_games["team_id"] == team_id]
    values = player_values_before(team_games, date)
    expected = expected_minutes_before(team_games, date, last_n=last_n)
    return team_available_strength(expected, values, out, replacement_value)


def add_available_strength(
    matchups: pd.DataFrame,
    player_games: pd.DataFrame,
    replacement_value: float,
    last_n: int = 10,
    out: set[int] = frozenset(),
) -> pd.DataFrame:
    """Add diff_available_strength: home team's strength minus away team's, per game.

    out: player ids who are not playing. Applies to every row, so use it only for upcoming games.
    """
    out_matchups = matchups.copy()
    diffs = []
    for row in matchups.itertuples():
        home = team_strength_before(player_games, row.home_team_id, row.game_date, out, replacement_value, last_n)
        away = team_strength_before(player_games, row.away_team_id, row.game_date, out, replacement_value, last_n)
        diffs.append(home - away)
    out_matchups["diff_available_strength"] = diffs
    return out_matchups