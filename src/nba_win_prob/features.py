import pandas as pd


def add_rolling_features(team_games: pd.DataFrame, window: int = 10, min_periods: int = 5) -> pd.DataFrame:
    """Add each team's recent form, computed only from games played before each row."""
    df = team_games.copy()
    df["game_date"] = pd.to_datetime(df["game_date"])
    df = df.sort_values(["game_date", "game_id"]).reset_index(drop=True)
    df["point_diff"] = df["points_for"] - df["points_against"]

    # shift(1) moves every result down one row, so each game only sees games before it
    team_season = df.groupby(["team_id", "season"])
    df["prev_won"] = team_season["won"].shift(1)
    df["prev_point_diff"] = team_season["point_diff"].shift(1)

    team_season = df.groupby(["team_id", "season"])
    df["win_pct_last10"] = team_season["prev_won"].transform(
        lambda s: s.rolling(window, min_periods=min_periods).mean())
    df["point_diff_last10"] = team_season["prev_point_diff"].transform(
        lambda s: s.rolling(window, min_periods=min_periods).mean())
    df["rest_days"] = team_season["game_date"].diff().dt.days

    return df.drop(columns=["point_diff", "prev_won", "prev_point_diff"])



def add_venue_form(team_games: pd.DataFrame, window: int = 10, min_periods: int = 5) -> pd.DataFrame:
    """Each team's win rate over its last games at the same venue (home or away)."""
    df = team_games.copy()
    df["game_date"] = pd.to_datetime(df["game_date"])
    df = df.sort_values(["game_date", "game_id"]).reset_index(drop=True)

    # group by venue too, so a home game only looks back at earlier home games
    venue = df.groupby(["team_id", "season", "is_home"])
    df["prev_venue_won"] = venue["won"].shift(1)

    venue = df.groupby(["team_id", "season", "is_home"])
    df["venue_win_pct_last10"] = venue["prev_venue_won"].transform(
        lambda s: s.rolling(window, min_periods=min_periods).mean())

    return df.drop(columns=["prev_venue_won"])



def add_opponent_strength(team_games: pd.DataFrame, window: int = 10, min_periods: int = 5) -> pd.DataFrame:
    """Average pre-game win rate of the opponents a team faced recently."""
    df = team_games.copy()
    df["game_date"] = pd.to_datetime(df["game_date"])
    df = df.sort_values(["game_date", "game_id"]).reset_index(drop=True)

    # each team's win rate so far this season, measured before each game
    team_season = df.groupby(["team_id", "season"])
    df["pre_game_pct"] = team_season["won"].transform(
        lambda s: s.shift(1).expanding(min_periods=1).mean())

    # pair each row with the opponent's row in the same game, to read the opponent's rate
    other = df[["game_id", "team_id", "pre_game_pct"]].rename(
        columns={"team_id": "opp_team_id", "pre_game_pct": "opp_pre_game_pct"})
    df = df.merge(other, on="game_id")
    df = df[df["team_id"] != df["opp_team_id"]]
    df = df.sort_values(["game_date", "game_id"]).reset_index(drop=True)

    # shift(1): a game's opponent strength uses only the opponents faced before it
    team_season = df.groupby(["team_id", "season"])
    df["opp_strength_last10"] = team_season["opp_pre_game_pct"].transform(
        lambda s: s.shift(1).rolling(window, min_periods=min_periods).mean())

    return df.drop(columns=["pre_game_pct", "opp_team_id", "opp_pre_game_pct"])