import io

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import pytest

from nba_win_prob.injuries import (
    latest_injuries,
    latest_report_url,
    out_player_ids,
    parse_injury_lines,
    pdf_text,
    read_latest_report,
    teams_not_submitted,
    write_snapshot,
)

SAMPLE = """Injury Report: 12/05/25 05:30 PM
Page 2 of 12
Young, Trae Out
Injury/Illness - Right Knee; MCL Sprain
Larsson, Pelle Available Injury/Illness - Right Toe; Sprain
Rozier, Terry Out Not With Team
Pippen Jr., Scotty Out G League - Two-Way
"""

REAL_TEXT = (
    "Braun,\nChristian\nQuestionable\nInjury/Illness\n-\nIllness\n"
    "Holmes\nII,\nDaRon\nOut\nG\nLeague\n-\nOn\nAssignment\n"
    "Denver\nNuggets\nHukporti,\nAriel\nOut\nInjury/Illness\n-\nRight\nAchilles\nTendon\n"
)

TEAM_TEXT = (
    "Denver\nNuggets\nBraun,\nChristian\nQuestionable\nInjury/Illness\n-\nIllness\n"
    "Philadelphia\n76ers\nBarlow,\nDominick\nOut\nInjury/Illness\n-\nLow\nBack\nInjury\nManagement\n"
)

NOT_SUBMITTED_TEXT = (
    "Denver\nNuggets\nBraun,\nChristian\nQuestionable\n"
    "Cleveland\nCavaliers\nNOT\nYET\nSUBMITTED\n"
    "Philadelphia\n76ers\nBarlow,\nDominick\nOut\n"
)


class FakeResponse:
    def __init__(self, text: str = "", content: bytes = b""):
        self.text = text
        self.content = content


def _pdf_with(line: str) -> bytes:
    plt.rcParams["pdf.fonttype"] = 42
    fig = plt.figure()
    fig.text(0.1, 0.5, line)
    buf = io.BytesIO()
    fig.savefig(buf, format="pdf")
    plt.close(fig)
    return buf.getvalue()


def test_parses_name_and_status_and_ignores_headers():
    rows = parse_injury_lines(SAMPLE)
    assert [(r["player"], r["status"]) for r in rows] == [
        ("Young, Trae", "Out"),
        ("Larsson, Pelle", "Available"),
        ("Rozier, Terry", "Out"),
        ("Pippen Jr., Scotty", "Out"),
    ]


def test_picks_latest_report_from_mixed_filename_formats():
    html = """
    <a href="https://ak-static.cms.nba.com/referee/injury/Injury-Report_2025-12-19_05PM.pdf">a</a>
    <a href="https://ak-static.cms.nba.com/referee/injury/Injury-Report_2025-12-30_06_00PM.pdf">b</a>
    <a href="https://ak-static.cms.nba.com/referee/injury/Injury-Report_2025-12-19_07PM.pdf">c</a>
    """
    assert latest_report_url(html).endswith("Injury-Report_2025-12-30_06_00PM.pdf")


def test_extracts_text_from_pdf_bytes():
    assert "Young, Trae Out" in pdf_text(_pdf_with("Young, Trae Out"))


def test_latest_injuries_downloads_newest_report_and_parses_it():
    index_url = "https://www.nba.com/players/injury-report"
    old_url = "https://ak-static.cms.nba.com/referee/injury/Injury-Report_2025-12-19_05PM.pdf"
    new_url = "https://ak-static.cms.nba.com/referee/injury/Injury-Report_2025-12-30_06_00PM.pdf"
    pages = {
        index_url: FakeResponse(text=f'<a href="{old_url}">old</a><a href="{new_url}">new</a>'),
        new_url: FakeResponse(content=_pdf_with("Young, Trae Out")),
        old_url: FakeResponse(content=_pdf_with("Rozier, Terry Out")),
    }
    df = latest_injuries(lambda url: pages[url])
    assert df.iloc[0]["player"] == "Young, Trae"
    assert df.iloc[0]["status"] == "Out"
    assert (df["report_url"] == new_url).all()


def test_parses_word_per_line_extraction():
    rows = parse_injury_lines(REAL_TEXT)
    assert [(r["player"], r["status"]) for r in rows] == [
        ("Braun, Christian", "Questionable"),
        ("Holmes II, DaRon", "Out"),
        ("Hukporti, Ariel", "Out"),
    ]


def test_each_player_gets_the_team_listed_before_him():
    rows = parse_injury_lines(TEAM_TEXT)
    assert [(r["player"], r["team"]) for r in rows] == [
        ("Braun, Christian", "Denver Nuggets"),
        ("Barlow, Dominick", "Philadelphia 76ers"),
    ]


def test_finds_teams_that_have_not_submitted():
    assert teams_not_submitted(NOT_SUBMITTED_TEXT) == {"Cleveland Cavaliers"}


def test_snapshot_records_players_and_unsubmitted_teams(tmp_path):
    players = pd.DataFrame([{
        "player": "Braun, Christian",
        "team": "Denver Nuggets",
        "status": "Questionable",
        "reason": "Illness",
        "report_url": "u",
    }])
    path = tmp_path / "injuries.csv"
    write_snapshot(players, {"Cleveland Cavaliers"}, fetched_at="2026-12-02 15:30", path=path)
    saved = pd.read_csv(path)
    assert len(saved) == 2
    assert set(saved["status"]) == {"Questionable", "NOT YET SUBMITTED"}
    assert saved["fetched_at"].eq("2026-12-02 15:30").all()


def test_read_latest_report_returns_players_and_unsubmitted_teams():
    index_url = "https://www.nba.com/players/injury-report"
    report_url = "https://ak-static.cms.nba.com/referee/injury/Injury-Report_2025-12-30_06_00PM.pdf"
    pages = {
        index_url: FakeResponse(text=f'<a href="{report_url}">new</a>'),
        report_url: FakeResponse(content=_pdf_with("Young, Trae Out")),
    }
    players, not_submitted = read_latest_report(lambda url: pages[url])
    assert players.iloc[0]["player"] == "Young, Trae"
    assert not_submitted == set()


def test_out_and_doubtful_matched_players_are_the_missing_ids():
    matched = pd.DataFrame([
        {"player": "A, B", "status": "Out", "player_id": 1.0, "reason": "Injury"},
        {"player": "C, D", "status": "Questionable", "player_id": 2.0, "reason": "Injury"},
        {"player": "E, F", "status": "Doubtful", "player_id": 3.0, "reason": "Injury"},
        {"player": "G, H", "status": "Out", "player_id": None, "reason": "Injury"},
        {"player": "I, J", "status": "Out", "player_id": 4.0, "reason": "G League - Two-Way"},
    ])
    assert out_player_ids(matched) == {1, 3}