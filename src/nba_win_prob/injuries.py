import io
import re
import unicodedata
from datetime import datetime
from pathlib import Path

import pandas as pd
from pypdf import PdfReader

INDEX_URL = "https://www.nba.com/players/injury-report"
TEAMS = [
    "Atlanta Hawks", "Boston Celtics", "Brooklyn Nets", "Charlotte Hornets", "Chicago Bulls",
    "Cleveland Cavaliers", "Dallas Mavericks", "Denver Nuggets", "Detroit Pistons",
    "Golden State Warriors", "Houston Rockets", "Indiana Pacers", "LA Clippers",
    "Los Angeles Lakers", "Memphis Grizzlies", "Miami Heat", "Milwaukee Bucks",
    "Minnesota Timberwolves", "New Orleans Pelicans", "New York Knicks",
    "Oklahoma City Thunder", "Orlando Magic", "Philadelphia 76ers", "Phoenix Suns",
    "Portland Trail Blazers", "Sacramento Kings", "San Antonio Spurs", "Toronto Raptors",
    "Utah Jazz", "Washington Wizards",
]
STATUSES = "Out|Questionable|Doubtful|Probable|Available"
MISSING_STATUSES = ["Out", "Doubtful"]
PLAYER = re.compile(
    rf"(?P<last>[A-Za-z'.\-]+)(?P<suffix> (?:II|III|IV|Jr\.|Sr\.))?, "
    rf"(?P<first>[A-Za-z'.\-]+) (?P<status>{STATUSES})\b"
)
TEAM_NAMES = "|".join(re.escape(team) for team in TEAMS)
TEAM = re.compile(TEAM_NAMES)
NOT_SUBMITTED = re.compile(rf"({TEAM_NAMES})\s+NOT YET SUBMITTED")
NOISE = re.compile(r"NOT YET SUBMITTED")
REPORT_URL = re.compile(r"https://ak-static\.cms\.nba\.com/referee/injury/Injury-Report_[\w\-]+\.pdf")
REPORT_TIME = re.compile(r"Injury-Report_(\d{4}-\d{2}-\d{2})_(\d{1,2})(?:_(\d{2}))?(AM|PM)")
NOT_SUBMITTED_STATUS = "NOT YET SUBMITTED"


def is_nba_roster(reason: str) -> bool:
    """False for G League assignments and two-way players, who are not part of the NBA rotation."""
    return "G League" not in str(reason)


def pdf_text(data: bytes) -> str:
    """All text of a PDF, page by page."""
    reader = PdfReader(io.BytesIO(data))
    return "\n".join(page.extract_text() or "" for page in reader.pages)


def teams_not_submitted(text: str) -> set[str]:
    """Teams whose player list is marked NOT YET SUBMITTED in this report."""
    flat = " ".join(text.split())
    return {m.group(1) for m in NOT_SUBMITTED.finditer(flat)}


def parse_injury_lines(text: str) -> list[dict]:
    """Player rows from an injury report's text: player, team, status, reason."""
    flat = " ".join(text.split())
    team_starts = [(m.start(), m.group()) for m in TEAM.finditer(flat)]
    matches = list(PLAYER.finditer(flat))
    rows = []
    for i, match in enumerate(matches):
        team = None
        for start, name in team_starts:
            if start < match.start():
                team = name
        end = matches[i + 1].start() if i + 1 < len(matches) else len(flat)
        reason = NOISE.sub("", TEAM.sub("", flat[match.end():end])).strip()
        rows.append({
            "player": f"{match['last']}{match['suffix'] or ''}, {match['first']}",
            "team": team,
            "status": match["status"],
            "reason": " ".join(reason.split()),
        })
    return rows


def injury_name_to_full(name: str) -> str:
    """'Holmes II, DaRon' becomes 'DaRon Holmes II'."""
    last, first = name.split(", ", 1)
    return f"{first} {last}"


def _name_key(name: str) -> str:
    """Lowercase, no accents, no periods, single spaces: so names match across sources."""
    plain = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    return " ".join(plain.lower().replace(".", "").split())


def match_injured_players(players: pd.DataFrame, player_games: pd.DataFrame) -> pd.DataFrame:
    """Add player_id to each report row, by matching the name to the player game logs. Unmatched rows get None."""
    lookup = {}
    for player_id, name in zip(player_games["player_id"], player_games["player_name"]):
        lookup.setdefault(_name_key(name), int(player_id))
    out = players.copy()
    out["player_id"] = [lookup.get(_name_key(injury_name_to_full(name))) for name in out["player"]]
    return out


def out_player_ids(matched: pd.DataFrame) -> set[int]:
    """Ids of matched NBA players who are out or doubtful for the game."""
    rows = matched[
        matched["status"].isin(MISSING_STATUSES)
        & matched["player_id"].notna()
        & matched["reason"].map(is_nba_roster)
    ]
    return {int(player_id) for player_id in rows["player_id"]}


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


def read_latest_report(get, index_url: str = INDEX_URL) -> tuple[pd.DataFrame, set[str]]:
    """Players in the newest report, and the teams that have not submitted it yet."""
    url = latest_report_url(get(index_url).text)
    text = pdf_text(get(url).content)
    df = pd.DataFrame(parse_injury_lines(text), columns=["player", "team", "status", "reason"])
    df["report_url"] = url
    return df, teams_not_submitted(text)


def latest_injuries(get, index_url: str = INDEX_URL) -> pd.DataFrame:
    """Players listed in the newest injury report. get(url) must return an object with .text and .content."""
    players, _ = read_latest_report(get, index_url)
    return players


def write_snapshot(players: pd.DataFrame, not_submitted: set[str], fetched_at: str, path: Path) -> pd.DataFrame:
    """Append this report to the snapshot file: one row per player, plus one per team that has not submitted."""
    missing = pd.DataFrame(
        [{"player": "", "team": team, "status": NOT_SUBMITTED_STATUS, "reason": "", "report_url": ""}
         for team in sorted(not_submitted)],
        columns=players.columns,
    )
    new = pd.concat([players, missing], ignore_index=True)
    new["fetched_at"] = fetched_at
    if path.exists():
        new = pd.concat([pd.read_csv(path), new], ignore_index=True)
    new.to_csv(path, index=False)
    return new