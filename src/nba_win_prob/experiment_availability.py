import pandas as pd

from nba_win_prob.availability import add_available_strength
from nba_win_prob.clean import clean_team_games
from nba_win_prob.features import add_rolling_features, add_venue_form
from nba_win_prob.fetch import load_or_fetch
from nba_win_prob.matchups import build_matchups
from nba_win_prob.player_fetch import fetch_player_games
from nba_win_prob.predict import CACHE_DIR
from nba_win_prob.train import evaluate, split_by_season, train_model

TRAIN_SEASONS = ["2015-16", "2016-17", "2017-18", "2018-19", "2019-20",
                 "2020-21", "2021-22", "2022-23"]
VALIDATION_SEASON = "2023-24"
ALL_SEASONS = TRAIN_SEASONS + [VALIDATION_SEASON]
REPLACEMENT_VALUE = -1  # value of a bench player, in points per 48 minutes (a guess to tune later)

BASE = ["diff_win_pct_last10", "diff_point_diff_last10", "diff_rest_days", "diff_venue_win_pct_last10"]
WITH_AVAILABILITY = BASE + ["diff_available_strength"]


def main():
    raw = load_or_fetch(ALL_SEASONS, CACHE_DIR)
    team_games = add_venue_form(add_rolling_features(clean_team_games(raw)))
    matchups = build_matchups(team_games, features=["win_pct_last10", "point_diff_last10",
                                                    "rest_days", "venue_win_pct_last10"])

    player_games = pd.concat(
        [fetch_player_games(season, CACHE_DIR) for season in ALL_SEASONS],
        ignore_index=True,
    )
    matchups = add_available_strength(matchups, player_games, replacement_value=REPLACEMENT_VALUE)

    train, test = split_by_season(matchups, TRAIN_SEASONS, VALIDATION_SEASON)
    for name, cols in [("base", BASE), ("with availability", WITH_AVAILABILITY)]:
        model = train_model(train, feature_cols=cols)
        result = evaluate(model, test, feature_cols=cols)
        print(name, {k: round(v, 4) for k, v in result.items()})


if __name__ == "__main__":
    main()