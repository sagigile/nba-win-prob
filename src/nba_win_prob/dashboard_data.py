import pandas as pd

from nba_win_prob.injuries import is_nba_roster

ABBR = {
    "Atlanta Hawks": "ATL", "Boston Celtics": "BOS", "Brooklyn Nets": "BKN",
    "Charlotte Hornets": "CHA", "Chicago Bulls": "CHI", "Cleveland Cavaliers": "CLE",
    "Dallas Mavericks": "DAL", "Denver Nuggets": "DEN", "Detroit Pistons": "DET",
    "Golden State Warriors": "GSW", "Houston Rockets": "HOU", "Indiana Pacers": "IND",
    "LA Clippers": "LAC", "Los Angeles Lakers": "LAL", "Memphis Grizzlies": "MEM",
    "Miami Heat": "MIA", "Milwaukee Bucks": "MIL", "Minnesota Timberwolves": "MIN",
    "New Orleans Pelicans": "NOP", "New York Knicks": "NYK", "Oklahoma City Thunder": "OKC",
    "Orlando Magic": "ORL", "Philadelphia 76ers": "PHI", "Phoenix Suns": "PHX",
    "Portland Trail Blazers": "POR", "Sacramento Kings": "SAC", "San Antonio Spurs": "SAS",
    "Toronto Raptors": "TOR", "Utah Jazz": "UTA", "Washington Wizards": "WAS",
}


def missing_players_by_abbr(injuries: pd.DataFrame) -> dict[str, list[str]]:
    """NBA players who are out or doubtful, grouped by team abbreviation (OKC, PHI, ...)."""
    missing = injuries[
        injuries["status"].isin(["Out", "Doubtful"]) & injuries["reason"].map(is_nba_roster)
    ]
    result: dict[str, list[str]] = {}
    for row in missing.itertuples():
        abbr = ABBR.get(row.team, row.team)
        result.setdefault(abbr, []).append(row.player)
    return result