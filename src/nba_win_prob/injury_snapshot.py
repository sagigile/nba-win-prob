from datetime import datetime, timezone

import requests

from nba_win_prob.injuries import read_latest_report, write_snapshot
from nba_win_prob.predict import ROOT

SNAPSHOT_FILE = ROOT / "outputs" / "injuries.csv"
HEADERS = {"User-Agent": "Mozilla/5.0"}


def _get(url: str):
    return requests.get(url, timeout=30, headers=HEADERS)


def main():
    players, not_submitted = read_latest_report(_get)
    fetched_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M")
    write_snapshot(players, not_submitted, fetched_at, SNAPSHOT_FILE)
    print(f"{len(players)} player rows, {len(not_submitted)} teams not submitted, saved to {SNAPSHOT_FILE}")


if __name__ == "__main__":
    main()