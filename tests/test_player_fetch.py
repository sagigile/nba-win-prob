import pandas as pd

from nba_win_prob.player_fetch import fetch_player_games, to_player_games
from nba_win_prob.player_fetch import download_player_games


def test_maps_raw_player_log_to_clean_columns():
    raw = pd.DataFrame([{
        "GAME_ID": "0022400001",
        "GAME_DATE": "2024-10-22",
        "PLAYER_ID": 2544,
        "PLAYER_NAME": "LeBron James",
        "TEAM_ID": 1610612747,
        "MIN": 36,
        "PLUS_MINUS": 12.0,
    }])
    out = to_player_games(raw, season="2024-25")
    row = out.iloc[0]
    assert row["season"] == "2024-25"
    assert row["game_id"] == "0022400001"
    assert row["player_id"] == 2544
    assert row["minutes"] == 36
    assert row["plus_minus"] == 12.0

def test_reads_cached_season_without_downloading(tmp_path):
    cached = pd.DataFrame([{
        "season": "2023-24",
        "game_id": "0022300001",
        "game_date": "2023-10-24",
        "player_id": 2544,
        "player_name": "LeBron James",
        "team_id": 1610612747,
        "minutes": 36,
        "plus_minus": 12.0,
    }])
    cached.to_csv(tmp_path / "players_2023-24.csv", index=False)
    out = fetch_player_games("2023-24", cache_dir=tmp_path)
    assert len(out) == 1
    assert out.iloc[0]["game_id"] == "0022300001"

def test_download_player_games_returns_clean_rows(monkeypatch):
    raw = pd.DataFrame([{
        "GAME_ID": "0022600001", "GAME_DATE": "2026-10-21", "PLAYER_ID": 2544,
        "PLAYER_NAME": "LeBron James", "TEAM_ID": 1610612747, "MIN": 30, "PLUS_MINUS": 5.0,
    }])

    class FakeLog:
        def __init__(self, **kwargs):
            pass

        def get_data_frames(self):
            return [raw]

    monkeypatch.setattr("nba_win_prob.player_fetch.leaguegamelog.LeagueGameLog", FakeLog)
    monkeypatch.setattr("nba_win_prob.player_fetch.time.sleep", lambda s: None)
    out = download_player_games("2026-27")
    assert len(out) == 1
    assert out.iloc[0]["season"] == "2026-27"