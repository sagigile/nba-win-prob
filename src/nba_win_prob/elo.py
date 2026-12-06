import pandas as pd

START_RATING = 1500.0
K = 20.0                 # how much one game moves a rating
HOME_ADVANTAGE = 65.0    # extra Elo points for the home team
SEASON_CARRY = 2 / 3     # share of last season's rating kept at the start of a new season


def elo_probabilities(team_games: pd.DataFrame) -> pd.Series:
    """Pregame home-win probability from Elo ratings, indexed by game_id. Each game uses only earlier games."""
    games = team_games.copy()
    games["game_date"] = pd.to_datetime(games["game_date"])
    home = games[games["is_home"]]
    away = games[~games["is_home"]][["game_id", "team_id"]].rename(columns={"team_id": "away_id"})
    pairs = home.merge(away, on="game_id").sort_values(["game_date", "game_id"])

    ratings: dict = {}
    last_season: dict = {}

    def rating(team, season) -> float:
        if team not in ratings:
            ratings[team] = START_RATING
        elif last_season[team] != season:
            ratings[team] = START_RATING + SEASON_CARRY * (ratings[team] - START_RATING)
        last_season[team] = season
        return ratings[team]

    probs = {}
    for row in pairs.itertuples():
        r_home = rating(row.team_id, row.season)
        r_away = rating(row.away_id, row.season)
        p = 1 / (1 + 10 ** (-(r_home + HOME_ADVANTAGE - r_away) / 400))
        probs[str(row.game_id)] = p
        if pd.isna(row.won):
            continue  # upcoming game: predicted, but its result is not known yet, so ratings stay as they are
        shift = K * (int(row.won) - p)
        ratings[row.team_id] = r_home + shift
        ratings[row.away_id] = r_away - shift
    return pd.Series(probs, name="elo_home_win_prob")
