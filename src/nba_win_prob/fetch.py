from pathlib import Path
import time

import pandas as pd
from nba_api.stats.endpoints import leaguegamelog


def fetch_season_games(season: str) -> pd.DataFrame:
    """Download one regular season: one row per team per game."""
    raw = leaguegamelog.LeagueGameLog(
        season=season, season_type_all_star="Regular Season", timeout=60
    ).get_data_frames()[0]

    df = pd.DataFrame({
        "game_id": raw["GAME_ID"],
        "game_date": raw["GAME_DATE"],
        "team_id": raw["TEAM_ID"],
        "team_abbr": raw["TEAM_ABBREVIATION"],
        "is_home": raw["MATCHUP"].str.contains(" vs. "),
        "opponent_abbr": raw["MATCHUP"].str.split(" ").str[-1],
        "points_for": raw["PTS"],
    })
    # each game appears twice, once per team; pair the two rows to get points against
    other = df[["game_id", "team_id", "points_for"]].rename(
        columns={"team_id": "opp_team_id", "points_for": "points_against"})
    df = df.merge(other, on="game_id")
    df = df[df["team_id"] != df["opp_team_id"]].drop(columns="opp_team_id")
    return df.reset_index(drop=True)


def load_or_fetch(seasons: list[str], cache_dir: Path) -> pd.DataFrame:
    """Read each season from the cache, fetching only the missing ones."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    frames = []
    for season in seasons:
        path = cache_dir / f"{season}.csv"
        if path.exists():
            frames.append(pd.read_csv(path))
            continue
        df = fetch_season_games(season)   # if this raises, nothing is written below
        df.to_csv(path, index=False)      # written only after a full, successful download
        frames.append(df)
        time.sleep(1)                     # pause between requests, to be polite to the server
    return pd.concat(frames, ignore_index=True)

def test_cached_season_is_read_without_fetching(tmp_path, monkeypatch):
    from nba_win_prob import fetch
    import pandas as pd

    cached = pd.DataFrame({"game_id": ["1"], "team_id": [10], "points_for": [100], "points_against": [90]})
    cached.to_csv(tmp_path / "2015-16.csv", index=False)

    def must_not_fetch(season):
        raise AssertionError("should read from cache, not fetch")

    monkeypatch.setattr(fetch, "fetch_season_games", must_not_fetch)
    out = fetch.load_or_fetch(["2015-16"], tmp_path)
    assert len(out) == 1