import pandas as pd
import pytest
from nba_win_prob.dashboard import render_dashboard, summarize


@pytest.fixture
def preds():
    return pd.DataFrame({
        "game_date": ["2026-12-02", "2026-12-02", "2026-12-01", "2026-12-01"],
        "game_id": ["1", "2", "3", "4"],
        "home_team": ["BOS", "DET", "MIA", "LAL"],
        "away_team": ["CHA", "MEM", "NYK", "DEN"],
        "home_win_prob": [0.793, 0.439, 0.8, 0.3],
        "actual_home_win": [None, None, 1.0, 1.0],
    })


def test_dashboard_shows_todays_probabilities(preds):
    page = render_dashboard(preds, generated_at="2026-12-02 13:40")
    assert "BOS" in page and "CHA" in page
    assert "79%" in page
    assert 'dir="rtl"' in page


def test_summary_counts_only_finished_games(preds):
    s = summarize(preds)
    assert s["n"] == 2
    # game 3: predicted home (0.8), home won -> hit; game 4: predicted away (0.3), home won -> miss
    assert s["accuracy"] == pytest.approx(0.5)


def test_team_names_are_escaped(preds):
    preds.loc[0, "home_team"] = "<b>X</b>"
    page = render_dashboard(preds, generated_at="now")
    assert "<b>X</b>" not in page
    assert "&lt;b&gt;" in page


def test_renders_empty_states_without_crashing(preds):
    page = render_dashboard(preds.iloc[0:0], generated_at="now")
    assert "אין משחקים" in page

def test_home_and_away_are_labeled(preds):
    page = render_dashboard(preds, generated_at="now")
    assert "<small>בית</small>" in page
    assert "<small>חוץ</small>" in page