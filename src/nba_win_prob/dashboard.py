import html
from datetime import datetime
from pathlib import Path

import pandas as pd

from nba_win_prob.dashboard_data import missing_players_by_abbr
from nba_win_prob.injuries import injury_name_to_full
from nba_win_prob.metrics import accuracy, brier, log_loss
from nba_win_prob.predict import OUT_FILE

ROOT = Path(__file__).resolve().parents[2]
DASHBOARD_FILE = ROOT / "outputs" / "dashboard.html"
AVAIL_FILE = ROOT / "outputs" / "predictions_avail.csv"
INJURIES_FILE = ROOT / "outputs" / "injuries.csv"

MIN_DISAGREEMENTS = 30

CSS = """
:root {
  color-scheme: dark;
  --bg: #14161b; --ink: #ece7dc; --muted: #8d93a0; --line: #282c35;
  --home: #e9b44c; --away: #3b4150; --hit: #8fd1a3; --miss: #e07a68;
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--bg); color: var(--ink);
  font-family: "Assistant", "Segoe UI", sans-serif; font-size: 16px; line-height: 1.6; }
.page { max-width: 880px; margin: 0 auto; padding: 64px 24px 72px; }
h1, h2, h3.day { font-family: "Frank Ruhl Libre", Georgia, serif; font-weight: 700; margin: 0; }
h1 { font-size: 48px; line-height: 1.1; }
header p { margin: 10px 0 0; color: var(--muted); }
section { margin-top: 64px; }
h2 { font-size: 28px; font-weight: 500; margin-bottom: 20px; }
h3.day { font-size: 17px; font-weight: 500; color: var(--muted); margin: 32px 0 4px; }
.game { display: grid; grid-template-columns: 130px 1fr 130px; align-items: center;
  gap: 20px; padding: 18px 0; border-top: 1px solid var(--line); }
.side { display: flex; align-items: baseline; gap: 12px; }
.side.home { justify-content: flex-end; }
.side.away { justify-content: flex-start; }
.team { font-weight: 700; font-size: 20px; letter-spacing: 0.02em; }
.team small { font-size: 12px; font-weight: 400; color: var(--muted); margin-inline-start: 6px; letter-spacing: 0; }
.pct { font-variant-numeric: tabular-nums; font-size: 15px; color: var(--muted); }
.side.home .pct { color: var(--home); font-weight: 700; }
.bar { height: 6px; background: var(--away); position: relative; overflow: hidden; }
.bar span { position: absolute; inset: 0 0 0 auto; width: var(--w); background: var(--home); }
.extra { font-size: 13px; color: var(--muted); margin: -10px 0 18px; }
.extra p { margin: 2px 0; }
.stats { display: flex; gap: 48px; flex-wrap: wrap; margin: 0 0 32px; }
.stat b { display: block; font-family: "Frank Ruhl Libre", serif; font-size: 44px; font-weight: 500;
  line-height: 1.1; font-variant-numeric: tabular-nums; }
.stat span { color: var(--muted); font-size: 14px; }
table { width: 100%; border-collapse: collapse; font-size: 15px; }
th { font-weight: 400; color: var(--muted); text-align: start; padding: 8px 0; border-bottom: 1px solid var(--line); }
td { padding: 12px 0; border-bottom: 1px solid var(--line); }
.num { font-variant-numeric: tabular-nums; text-align: start; }
.hit, .miss { font-weight: 700; text-align: center; }
.hit { color: var(--hit); }
.miss { color: var(--miss); }
.empty { color: var(--muted); }
.verdict { margin: 20px 0 0; font-size: 15px; }
.verdict + .verdict { margin-top: 8px; color: var(--muted); }
footer { margin-top: 72px; color: var(--muted); font-size: 13px; }
@media (max-width: 560px) {
  h1 { font-size: 38px; }
  .game { grid-template-columns: 72px 1fr 72px; gap: 12px; }
  .team { font-size: 17px; }
}
@media (prefers-reduced-motion: no-preference) {
  .bar span { animation: grow 1s cubic-bezier(0.2, 0.7, 0.2, 1) both; transform-origin: right; }
  @keyframes grow { from { transform: scaleX(0); } }
}
"""


def summarize(preds: pd.DataFrame) -> dict:
    done = preds[preds["actual_home_win"].notna()]
    if done.empty:
        return {"n": 0, "accuracy": None, "log_loss": None, "brier": None}
    y = done["actual_home_win"].astype(int).to_numpy()
    p = done["home_win_prob"].to_numpy()
    return {
        "n": len(done),
        "accuracy": accuracy(y, (p >= 0.5).astype(int)),
        "log_loss": log_loss(y, p),
        "brier": brier(y, p),
    }


def _e(value) -> str:
    return html.escape(str(value))


def _pct(value) -> str:
    return "—" if value is None else f"{value * 100:.1f}%"


def _num(value) -> str:
    return "—" if value is None else f"{value:.3f}"


def _names(names: list[str]) -> str:
    """'Holmgren, Chet' becomes 'Chet Holmgren', one player per comma-separated item."""
    return ", ".join(injury_name_to_full(name) for name in names)


def _extra_html(game_id: str, avail_by_id: dict, missing: dict, home: str, away: str) -> str:
    lines = []
    if game_id in avail_by_id:
        lines.append(f"<p>עם כוח זמין ופציעות: {round(avail_by_id[game_id] * 100)}% לבית</p>")
    for abbr in (home, away):
        names = missing.get(abbr, [])
        if names:
            lines.append(f"<p>חסרים {_e(abbr)}: {_e(_names(names))}</p>")
    return f'<div class="extra">{"".join(lines)}</div>' if lines else ""


def _upcoming_html(upcoming: pd.DataFrame, avail_by_id: dict, missing: dict) -> str:
    if upcoming.empty:
        return '<p class="empty">אין משחקים מתוכננים. הרץ את התחזית לפני המשחקים.</p>'
    parts = []
    for day, games in upcoming.groupby("game_date", sort=True):
        rows = []
        for g in games.itertuples():
            home_pct = round(float(g.home_win_prob) * 100)
            away_pct = 100 - home_pct
            extra = _extra_html(str(g.game_id), avail_by_id, missing, g.home_team, g.away_team)
            rows.append(f"""
      <div class="game">
        <div class="side home">
          <span class="team">{_e(g.home_team)}<small>בית</small></span>
          <span class="pct">{home_pct}%</span>
        </div>
        <div class="bar" role="img" aria-label="{_e(g.home_team)} {home_pct}%, {_e(g.away_team)} {away_pct}%">
          <span style="--w:{home_pct}%"></span>
        </div>
        <div class="side away">
          <span class="pct">{away_pct}%</span>
          <span class="team">{_e(g.away_team)}<small>חוץ</small></span>
        </div>
      </div>{extra}""")
        parts.append(f'<h3 class="day">{_e(day)}</h3>' + "".join(rows))
    return "".join(parts)


def _stats_html(s: dict) -> str:
    acc = "—" if s["n"] == 0 else f"{s['accuracy'] * 100:.1f}%"
    log = "—" if s["n"] == 0 else f"{s['log_loss']:.3f}"
    return f"""<div class="stats">
      <div class="stat"><b>{acc}</b><span>דיוק</span></div>
      <div class="stat"><b>{log}</b><span>Log loss, ניחוש 50/50 נותן 0.693</span></div>
      <div class="stat"><b>{s['n']}</b><span>משחקים שנבדקו</span></div>
    </div>"""


def _track_html(done: pd.DataFrame) -> str:
    if done.empty:
        return '<p class="empty">עוד אין משחקים שהסתיימו. התוצאות יופיעו כאן אחרי המשחקים.</p>'
    rows = []
    for g in done.sort_values(["game_date", "game_id"], ascending=False).itertuples():
        p = float(g.home_win_prob)
        home_won = int(g.actual_home_win) == 1
        hit = (p >= 0.5) == home_won
        winner = "בית" if home_won else "חוץ"
        mark = "✓" if hit else "✕"
        label = "נכון" if hit else "שגוי"
        cls = "hit" if hit else "miss"
        rows.append(f"""
        <tr>
          <td>{_e(g.game_date)}</td>
          <td>{_e(g.away_team)} @ {_e(g.home_team)}</td>
          <td class="num">{round(p * 100)}%</td>
          <td>{winner}</td>
          <td class="{cls}" aria-label="{label}">{mark}</td>
        </tr>""")
    return f"""<table>
      <thead><tr><th>תאריך</th><th>משחק</th><th class="num">תחזית לבית</th><th>ניצח</th><th></th></tr></thead>
      <tbody>{"".join(rows)}</tbody>
    </table>"""


def _common_ids(preds: pd.DataFrame, avail: pd.DataFrame) -> set:
    """Game ids that both models have a recorded result for."""
    base_done = preds[preds["actual_home_win"].notna()]
    avail_done = avail[avail["actual_home_win"].notna()]
    return set(base_done["game_id"]) & set(avail_done["game_id"])


def _common_summaries(preds: pd.DataFrame, avail: pd.DataFrame, common: set) -> tuple[dict, dict]:
    """Both models' summaries over the same finished games only, so the comparison is fair."""
    base_done = preds[preds["actual_home_win"].notna()]
    avail_done = avail[avail["actual_home_win"].notna()]
    return (
        summarize(base_done[base_done["game_id"].isin(common)]),
        summarize(avail_done[avail_done["game_id"].isin(common)]),
    )


def _disagreements(preds: pd.DataFrame, avail: pd.DataFrame, common: set) -> tuple[int, int, int]:
    """Games where the two models pick different winners: (how many, base right, injury model right)."""
    base = preds[preds["game_id"].isin(common)][["game_id", "home_win_prob", "actual_home_win"]]
    adj = avail[avail["game_id"].isin(common)][["game_id", "home_win_prob"]]
    both = base.merge(adj, on="game_id", suffixes=("_base", "_avail"))
    differ = both[(both["home_win_prob_base"] >= 0.5) != (both["home_win_prob_avail"] >= 0.5)]
    home_won = differ["actual_home_win"].astype(int) == 1
    base_right = int(((differ["home_win_prob_base"] >= 0.5) == home_won).sum())
    avail_right = int(((differ["home_win_prob_avail"] >= 0.5) == home_won).sum())
    return len(differ), base_right, avail_right


def _verdict(disagree: int, base_right: int, avail_right: int) -> str:
    if disagree < MIN_DISAGREEMENTS:
        return f"עדיין מוקדם להחלטה: {disagree} משחקים שבהם המודלים בחרו צד שונה, צריך לפחות {MIN_DISAGREEMENTS}."
    if avail_right > base_right:
        return "בימים שהמודלים חלקו, המודל עם פציעות צדק יותר."
    if base_right > avail_right:
        return "בימים שהמודלים חלקו, המודל הבסיסי צדק יותר."
    return "בימים שהמודלים חלקו, שניהם צדקו באותה מידה. נשארים עם הבסיסי, כי הוא פשוט יותר."


def _compare_html(preds: pd.DataFrame, avail: pd.DataFrame | None) -> str:
    if avail is None or avail.empty or "actual_home_win" not in avail.columns:
        return '<p class="empty">עוד אין תחזיות של המודל עם פציעות.</p>'
    common = _common_ids(preds, avail)
    if not common:
        return '<p class="empty">עוד אין משחקים שהסתיימו בשני המודלים.</p>'
    base, with_avail = _common_summaries(preds, avail, common)
    disagree, base_right, avail_right = _disagreements(preds, avail, common)
    rows = [
        ("משחקים משותפים", str(base["n"]), str(with_avail["n"])),
        ("דיוק", _pct(base["accuracy"]), _pct(with_avail["accuracy"])),
        ("Log loss", _num(base["log_loss"]), _num(with_avail["log_loss"])),
        ("Brier", _num(base["brier"]), _num(with_avail["brier"])),
    ]
    body = "".join(
        f'<tr><td>{_e(label)}</td><td class="num">{b}</td><td class="num">{a}</td></tr>'
        for label, b, a in rows
    )
    return f"""<table>
      <thead><tr><th>מדד</th><th class="num">בסיסי</th><th class="num">עם פציעות</th></tr></thead>
      <tbody>{body}</tbody>
    </table>
    <p class="verdict">משחקים שבהם המודלים בחרו צד שונה: {disagree}. הבסיסי צדק ב-{base_right}, עם פציעות ב-{avail_right}.</p>
    <p class="verdict">{_e(_verdict(disagree, base_right, avail_right))}</p>"""


def render_dashboard(preds: pd.DataFrame, generated_at: str, avail: pd.DataFrame | None = None,
                     missing: dict | None = None) -> str:
    upcoming = preds[preds["actual_home_win"].isna()]
    done = preds[preds["actual_home_win"].notna()]
    avail_by_id = {} if avail is None or avail.empty else {
        str(gid): float(p) for gid, p in zip(avail["game_id"], avail["home_win_prob"])
    }
    missing = missing or {}
    return f"""<!doctype html>
<html lang="he" dir="rtl">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>תחזיות NBA</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Assistant:wght@400;700&family=Frank+Ruhl+Libre:wght@500;700&display=swap" rel="stylesheet">
<style>{CSS}</style>
</head>
<body>
<main class="page">
  <header>
    <h1>תחזיות NBA</h1>
    <p>הסתברות לניצחון הקבוצה הביתית, נשמרה לפני המשחק.</p>
  </header>

  <section>
    <h2>משחקים קרובים</h2>
    {_upcoming_html(upcoming, avail_by_id, missing)}
  </section>

  <section>
    <h2>השוואת המודלים</h2>
    {_compare_html(preds, avail)}
  </section>

  <section>
    <h2>מה קרה בפועל</h2>
    {_stats_html(summarize(preds))}
    {_track_html(done)}
  </section>

  <footer>עודכן {_e(generated_at)}</footer>
</main>
</body>
</html>"""


def write_dashboard(preds: pd.DataFrame, path: Path = DASHBOARD_FILE, generated_at: str = "",
                    avail: pd.DataFrame | None = None, missing: dict | None = None) -> Path:
    path.parent.mkdir(exist_ok=True)
    path.write_text(render_dashboard(preds, generated_at, avail=avail, missing=missing), encoding="utf-8")
    return path


def main():
    if not OUT_FILE.exists():
        print("no predictions yet")
        return
    preds = pd.read_csv(OUT_FILE, dtype={"game_id": str})
    avail = pd.read_csv(AVAIL_FILE, dtype={"game_id": str}) if AVAIL_FILE.exists() else None
    missing = None
    if INJURIES_FILE.exists():
        injuries = pd.read_csv(INJURIES_FILE, dtype=str)
        latest = injuries[injuries["fetched_at"] == injuries["fetched_at"].max()]
        missing = missing_players_by_abbr(latest)
    path = write_dashboard(preds, generated_at=datetime.now().strftime("%Y-%m-%d %H:%M"),
                           avail=avail, missing=missing)
    print(f"dashboard written to {path}")


if __name__ == "__main__":
    main()