from nba_win_prob.injuries import parse_injury_lines
from nba_win_prob.injuries import latest_report_url
from nba_win_prob.injuries import latest_injuries
import io

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from nba_win_prob.injuries import pdf_text

SAMPLE = """Injury Report: 12/05/25 05:30 PM
Page 2 of 12
Young, Trae Out
Injury/Illness - Right Knee; MCL Sprain
Larsson, Pelle Available Injury/Illness - Right Toe; Sprain
Rozier, Terry Out Not With Team
Pippen Jr., Scotty Out G League - Two-Way
"""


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
    plt.rcParams["pdf.fonttype"] = 42  # embed fonts with readable text
    fig = plt.figure()
    fig.text(0.1, 0.5, "Young, Trae Out")
    buf = io.BytesIO()
    fig.savefig(buf, format="pdf")
    plt.close(fig)
    assert "Young, Trae Out" in pdf_text(buf.getvalue())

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

REAL_TEXT = (
    "Braun,\nChristian\nQuestionable\nInjury/Illness\n-\nIllness\n"
    "Holmes\nII,\nDaRon\nOut\nG\nLeague\n-\nOn\nAssignment\n"
    "Denver\nNuggets\nHukporti,\nAriel\nOut\nInjury/Illness\n-\nRight\nAchilles\nTendon\n"
)


def test_parses_word_per_line_extraction():
    rows = parse_injury_lines(REAL_TEXT)
    assert [(r["player"], r["status"]) for r in rows] == [
        ("Braun, Christian", "Questionable"),
        ("Holmes II, DaRon", "Out"),
        ("Hukporti, Ariel", "Out"),
    ]