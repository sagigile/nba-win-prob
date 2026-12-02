import io
import re
from datetime import datetime

import pandas as pd
from pypdf import PdfReader

INDEX_URL = "https://www.nba.com/players/injury-report"
STATUSES = "Out|Questionable|Doubtful|Probable|Available"
PLAYER = re.compile(
    rf"(?P<last>[A-Za-z'.\-]+)(?P<suffix> (?:II|III|IV|Jr\.|Sr\.))?, "
    rf"(?P<first>[A-Za-z'.\-]+) (?P<status>{STATUSES})\b"
)
REPORT_URL = re.compile(r"https://ak-static\.cms\.nba\.com/referee/injury/Injury-Report_[\w\-]+\.pdf")
REPORT_TIME = re.compile(r"Injury-Report_(\d{4}-\d{2}-\d{2})_(\d{1,2})(?:_(\d{2}))?(AM|PM)")


def pdf_text(data: bytes) -> str:
    """All text of a PDF, page by page."""
    reader = PdfReader(io.BytesIO(data))
    return "\n".join(page.extract_text() or "" for page in reader.pages)


def parse_injury_lines(text: str) -> list[dict]:
    """Player rows from an injury report's text, read as one stream of words."""
    flat = " ".join(text.split())
    matches = list(PLAYER.finditer(flat))
    rows = []
    for i, match in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(flat)
        rows.append({
            "player": f"{match['last']}{match['suffix'] or ''}, {match['first']}",
            "status": match["status"],
            "reason": flat[match.end():end].strip(),
        })
    return rows


def _report_datetime(url: str) -> datetime:
    match = REPORT_TIME.search(url)
    date, hour, minute, half = match.group(1), int(match.group(2)), int(match.group(3) or 0), match.group(4)
    hour %= 12  # 12AM is midnight, 12PM is noon
    if half == "PM":
        hour += 12
    return datetime.fromisoformat(f"{date}T{hour:02d}:{minute:02d}")


def latest_report_url(html: str) -> str:
    """The most recent injury report PDF linked from a page."""
    urls = REPORT_URL.findall(html)
    return max(urls, key=_report_datetime)


def latest_injuries(get, index_url: str = INDEX_URL) -> pd.DataFrame:
    """Players listed in the newest injury report. get(url) must return an object with .text and .content."""
    url = latest_report_url(get(index_url).text)
    rows = parse_injury_lines(pdf_text(get(url).content))
    df = pd.DataFrame(rows, columns=["player", "status", "reason"])
    df["report_url"] = url
    return df