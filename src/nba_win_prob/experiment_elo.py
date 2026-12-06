import numpy as np

from nba_win_prob.elo import elo_probabilities
from nba_win_prob.experiment_margin import ALL_SEASONS, VALIDATION_SEASONS, evaluate, load_team_games, log_loss_np
from nba_win_prob.margin_model import build_margin_matchups


def main():
    team_games = load_team_games()
    matchups = build_margin_matchups(team_games)
    elo = elo_probabilities(team_games)

    for season in VALIDATION_SEASONS:
        train_seasons = [s for s in ALL_SEASONS if s < season]
        logistic = evaluate(matchups, train_seasons, season)["logistic"]
        test = matchups[matchups["season"] == season]
        y = test["home_win"].to_numpy(float)
        p = test["game_id"].astype(str).map(elo).to_numpy(float)
        print(f"\n=== validation {season} ({len(test)} games, same games for both) ===")
        print(f"logistic   accuracy={logistic['accuracy']:.4f}  log_loss={logistic['log_loss']:.4f}")
        print(f"elo        accuracy={np.mean((p >= 0.5) == y):.4f}  log_loss={log_loss_np(y, p):.4f}")


if __name__ == "__main__":
    main()
