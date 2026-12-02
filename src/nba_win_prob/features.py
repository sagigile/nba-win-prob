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