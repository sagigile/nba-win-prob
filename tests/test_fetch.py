import pytest


def test_fetch_failure_does_not_write_partial_cache(tmp_path, monkeypatch):
    from nba_win_prob import fetch

    def broken(season):
        raise ConnectionError("rate limited")

    monkeypatch.setattr(fetch, "fetch_season_games", broken)
    with pytest.raises(ConnectionError):
        fetch.load_or_fetch(["2015-16"], tmp_path)
    assert list(tmp_path.iterdir()) == []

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