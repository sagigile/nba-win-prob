import logging
from pathlib import Path

from nba_win_prob.clean import clean_team_games
from nba_win_prob.fetch import load_or_fetch
from nba_win_prob.features import add_rolling_features, add_venue_form, add_opponent_strength
from nba_win_prob.matchups import build_matchups
from nba_win_prob.train import split_by_season, train_model, evaluate

logging.basicConfig(level=logging.INFO, format="%(message)s")

ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = ROOT / "data" / "raw"
TRAIN_SEASONS = [f"{y}-{str(y + 1)[-2:]}" for y in range(2015, 2023)]  # 2015-16 .. 2022-23
VALIDATION_SEASON = "2023-24"  # used for choosing features; 2024-25 stays untouched

ALL_FEATURES = ["win_pct_last10", "point_diff_last10", "rest_days",
                "venue_win_pct_last10", "opp_strength_last10"]
VARIANTS = {
    "base": ["win_pct_last10", "point_diff_last10", "rest_days"],
    "base + venue form": ["win_pct_last10", "point_diff_last10", "rest_days", "venue_win_pct_last10"],
    "base + venue + opponents": ALL_FEATURES,
}


def main():
    raw = load_or_fetch(TRAIN_SEASONS + [VALIDATION_SEASON], CACHE_DIR)
    featured = add_opponent_strength(add_venue_form(add_rolling_features(clean_team_games(raw))))

    # build once with every feature, so all variants are scored on the same games
    matchups = build_matchups(featured, features=ALL_FEATURES)
    train, validation = split_by_season(matchups, TRAIN_SEASONS, VALIDATION_SEASON)
    print(f"validation games: {len(validation)}\n")

    for name, features in VARIANTS.items():
        cols = [f"diff_{f}" for f in features]
        model = train_model(train, feature_cols=cols)
        r = evaluate(model, validation, feature_cols=cols)
        print(f"{name:26s} accuracy={r['accuracy']:.4f}  log_loss={r['log_loss']:.4f}  brier={r['brier']:.4f}")
    print(f"\nrecord baseline accuracy={r['baseline_record_accuracy']:.4f}")


if __name__ == "__main__":
    main()