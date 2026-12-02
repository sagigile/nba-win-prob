import numpy as np
import pandas as pd
import pytest
from nba_win_prob.train import split_by_season, train_model, evaluate


@pytest.fixture
def matchups_two_seasons():
    rng = np.random.default_rng(0)
    n = 40
    diff_form = rng.normal(0, 0.2, n)
    return pd.DataFrame({
        "game_id": [str(i) for i in range(n)],
        "season": ["2015-16"] * 20 + ["2016-17"] * 20,
        "diff_win_pct_last10": diff_form,
        "diff_point_diff_last10": rng.normal(0, 5, n),
        "diff_rest_days": rng.integers(-2, 3, n).astype(float),
        # the home team tends to win when its form is better
        "home_win": (diff_form + rng.normal(0, 0.1, n) > 0).astype(int),
    })


def test_split_keeps_test_season_out_of_training(matchups_two_seasons):
    train, test = split_by_season(matchups_two_seasons, ["2015-16"], "2016-17")
    assert set(train["season"]) == {"2015-16"}
    assert set(test["season"]) == {"2016-17"}


def test_model_returns_probabilities_between_0_and_1(matchups_two_seasons):
    train, test = split_by_season(matchups_two_seasons, ["2015-16"], "2016-17")
    model = train_model(train)
    p = model.predict_proba(test[["diff_win_pct_last10", "diff_point_diff_last10", "diff_rest_days"]])[:, 1]
    assert ((p >= 0) & (p <= 1)).all()


def test_evaluate_reports_model_and_both_baselines(matchups_two_seasons):
    train, test = split_by_season(matchups_two_seasons, ["2015-16"], "2016-17")
    model = train_model(train)
    result = evaluate(model, test)
    assert set(result) == {
        "accuracy", "log_loss", "brier",
        "baseline_home_accuracy", "baseline_record_accuracy",
    }

def test_train_and_evaluate_accept_custom_feature_columns(matchups_two_seasons):
    cols = ["diff_win_pct_last10"]
    train, test = split_by_season(matchups_two_seasons, ["2015-16"], "2016-17")
    model = train_model(train, feature_cols=cols)
    result = evaluate(model, test, feature_cols=cols)
    assert "accuracy" in result