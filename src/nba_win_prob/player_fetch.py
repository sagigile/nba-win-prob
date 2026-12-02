import time
from pathlib import Path

import pandas as pd
from nba_api.stats.endpoints import leaguegamelog


def to_player_games(raw: pd.DataFrame, season: str) -> pd.DataFrame:
    """Turn a raw player game log into our column names. game_id stays text."""
    return pd.DataFrame({
        "season": season,
        "game_id": raw["GAME_ID"].astype(str),
        "game_date": raw["GAME_DATE"],
        "player_id": raw["PLAYER_ID"],
        "player_name": raw["PLAYER_NAME"],
        "team_id": raw["TEAM_ID"],
        "minutes": raw["MIN"],
        "plus_minus": raw["PLUS_MINUS"],
    })


def fetch_player_games(season: str, cache_dir: Path) -> pd.DataFrame:
    """Player game logs for one season. Reads the cache if it exists, otherwise downloads it."""
    cache_file = cache_dir / f"players_{season}.csv"
    if cache_file.exists():
        return pd.read_csv(cache_file, dtype={"game_id": str})
    raw = leaguegamelog.LeagueGameLog(
        season=season,
        season_type_all_star="Regular Season",
        player_or_team_abbreviation="P",
        timeout=60,
    ).get_data_frames()[0]
    time.sleep(1)  # be polite to the NBA API between requests
    df = to_player_games(raw, season=season)
    cache_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(cache_file, index=False)
    return df