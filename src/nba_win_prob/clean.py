import pandas as pd


def clean_team_games(df: pd.DataFrame) -> pd.DataFrame:
    """Drop unfinished games and duplicate rows, add the 'won' column."""
    out = df.dropna(subset=["points_for", "points_against"])
    out = out.drop_duplicates(subset=["game_id", "team_id"], keep="first")
    out = out.assign(won=(out["points_for"] > out["points_against"]).astype(int))
    out = out.sort_values(["game_date", "game_id"])
    return out.reset_index(drop=True)
    