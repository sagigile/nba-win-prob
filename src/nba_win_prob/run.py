import logging
from pathlib import Path

from nba_win_prob.clean import clean_team_games
from nba_win_prob.fetch import load_or_fetch
from nba_win_prob.features import add_rolling_features
from nba_win_prob.matchups import build_matchups
from nba_win_prob.report import calibration_plot
from nba_win_prob.train import FEATURE_COLS, evaluate, split_by_season, train_model

logging.basicConfig(level=logging.INFO, format="%(message)s")

ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = ROOT / "data" / "raw"
OUT_DIR = ROOT / "outputs"
TRAIN_SEASONS = [f"{y}-{str(y + 1)[-2:]}" for y in range(2015, 2024)]  # 2015-16 .. 2023-24
TEST_SEASON = "2024-25"


def main():
    raw = load_or_fetch(TRAIN_SEASONS + [TEST_SEASON], CACHE_DIR)
    matchups = build_matchups(add_rolling_features(clean_team_games(raw)))

    # sanity check: home teams win roughly 55-60% of games in the NBA
    print(f"home team won {matchups['home_win'].mean():.1%} of games")

    train, test = split_by_season(matchups, TRAIN_SEASONS, TEST_SEASON)
    model = train_model(train)
    result = evaluate(model, test)
    print("\nresults on", TEST_SEASON)
    for name, value in result.items():
        print(f"  {name:28s} {value:.4f}")

    OUT_DIR.mkdir(exist_ok=True)
    p = model.predict_proba(test[FEATURE_COLS])[:, 1]
    plot = calibration_plot(test["home_win"].to_numpy(), p, OUT_DIR / "calibration.png")
    print(f"\ncalibration plot saved to {plot}")


if __name__ == "__main__":
    main()