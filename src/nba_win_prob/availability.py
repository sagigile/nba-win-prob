TEAM_MINUTES_PER_GAME = 240  # 5 players on the floor x 48 minutes


def player_contribution(minutes: float, value: float, replacement_value: float) -> float:
    """How much a player adds over the replacement who plays his minutes."""
    return minutes / TEAM_MINUTES_PER_GAME * (value - replacement_value)