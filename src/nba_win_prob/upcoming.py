import numpy as np
import pandas as pd


def make_upcoming_rows(upcoming: pd.DataFrame) -> pd.DataFrame:
    """Two rows per game (one per team), with no result yet, so features can be computed for them."""
    base = ["season", "game_id", "game_date"]
    home = upcoming[base].assign(
        team_id=upcoming["home_team_id"], team_abbr=upcoming["home_abbr"],
        opponent_abbr=upcoming["away_abbr"], is_home=True)
    away = upcoming[base].assign(
        team_id=upcoming["away_team_id"], team_abbr=upcoming["away_abbr"],
        opponent_abbr=upcoming["home_abbr"], is_home=False)

    rows = pd.concat([home, away], ignore_index=True)
    rows["won"] = np.nan
    rows["points_for"] = np.nan
    rows["points_against"] = np.nan
    return rows