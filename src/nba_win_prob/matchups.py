import logging

import pandas as pd

log = logging.getLogger(__name__)
FEATURES = ["win_pct_last10", "point_diff_last10", "rest_days"]


def build_matchups(team_games: pd.DataFrame, features: list[str] = FEATURES) -> pd.DataFrame:
    """One row per game: the home team's features minus the away team's features."""
    home = team_games[team_games["is_home"]]
    away = team_games[~team_games["is_home"]]
    merged = home.merge(away, on="game_id", suffixes=("_home", "_away"))

    out = pd.DataFrame({
        "game_id": merged["game_id"],
        "game_date": merged["game_date_home"],
        "season": merged["season_home"],
        "home_team": merged["team_abbr_home"],
        "away_team": merged["team_abbr_away"],
        "home_team_id": merged["team_id_home"],
        "away_team_id": merged["team_id_away"],
        "home_win": merged["won_home"],
    })
    for col in features:
        out[f"diff_{col}"] = merged[f"{col}_home"] - merged[f"{col}_away"]

    before = len(out)
    out = out.dropna(subset=[f"diff_{col}" for col in features]).reset_index(drop=True)
    log.info("dropped %d games with missing features", before - len(out))
    return out