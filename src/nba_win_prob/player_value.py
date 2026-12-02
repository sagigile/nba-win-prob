PRIOR_MINUTES = 480  # shrinkage: as if every player also had 480 minutes at zero plus-minus


def player_value_per_48(games: list[tuple[float, float]]) -> float:
    """Plus-minus per 48 minutes, shrunk toward zero. games: (minutes, plus_minus)."""
    total_minutes = sum(minutes for minutes, _ in games)
    total_plus_minus = sum(plus_minus for _, plus_minus in games)
    return 48 * total_plus_minus / (total_minutes + PRIOR_MINUTES)