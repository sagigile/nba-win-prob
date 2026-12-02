import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from nba_win_prob.metrics import accuracy, log_loss, brier, baseline_home, baseline_record

FEATURE_COLS = ["diff_win_pct_last10", "diff_point_diff_last10", "diff_rest_days"]


def split_by_season(matchups: pd.DataFrame, train_seasons: list[str], test_season: str):
    train = matchups[matchups["season"].isin(train_seasons)]
    test = matchups[matchups["season"] == test_season]
    return train, test


def train_model(train_df: pd.DataFrame, feature_cols: list[str] = FEATURE_COLS) -> Pipeline:
    model = Pipeline([
        ("scale", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000)),
    ])
    model.fit(train_df[feature_cols], train_df["home_win"])
    return model


def evaluate(model: Pipeline, test_df: pd.DataFrame, feature_cols: list[str] = FEATURE_COLS) -> dict:
    y = test_df["home_win"].to_numpy()
    p = model.predict_proba(test_df[feature_cols])[:, 1]
    labels = (p >= 0.5).astype(int)

    home_labels = (baseline_home(test_df) >= 0.5).astype(int)
    record_labels = (baseline_record(test_df) >= 0.5).astype(int)

    return {
        "accuracy": accuracy(y, labels),
        "log_loss": log_loss(y, p),
        "brier": brier(y, p),
        "baseline_home_accuracy": accuracy(y, home_labels),
        "baseline_record_accuracy": accuracy(y, record_labels),
    }