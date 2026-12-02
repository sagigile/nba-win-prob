import pandas as pd

PRIOR_MINUTES = 480  # shrinkage: as if every player also had 480 minutes at zero plus-minus


def player_value_per_48(games: list[tuple[float, float]]) -> float:
    """Plus-minus per 48 minutes, shrunk toward zero. games: (minutes, plus_minus)."""
    total_minutes = sum(minutes for minutes, _ in games)
    total_plus_minus = sum(plus_minus for _, plus_minus in games)
    return 48 * total_plus_minus / (total_minutes + PRIOR_MINUTES)


def player_values_before(player_games: pd.DataFrame, date: str) -> dict[int, float]:
    """Each player's value per 48, using only games strictly before date (yyyy-mm-dd).

    Players with no earlier games are missing from the result.
    """
    past = player_games[player_games["game_date"] < date]
    values = {}
    for player_id, group in past.groupby("player_id"):
        games = list(zip(group["minutes"], group["plus_minus"]))
        values[int(player_id)] = player_value_per_48(games)
    return values


def expected_minutes_before(player_games: pd.DataFrame, date: str, last_n: int = 10) -> dict[int, float]:
    """Each player's average minutes over his last_n games before date (yyyy-mm-dd)."""
    past = player_games[player_games["game_date"] < date].sort_values("game_date")
    minutes = {}
    for player_id, group in past.groupby("player_id"):
        recent = group.tail(last_n)
        minutes[int(player_id)] = float(recent["minutes"].mean())
    return minutes