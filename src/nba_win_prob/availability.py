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