import numpy as np
import pandas as pd
import pytest
from nba_win_prob.metrics import accuracy, log_loss, brier, baseline_home, baseline_record


@pytest.fixture
def matchups():
    return pd.DataFrame({
        "home_win": [1, 1, 0, 0],
        "diff_win_pct_last10": [0.2, -0.1, 0.3, -0.4],
    })


def test_baseline_home_always_predicts_home_win(matchups):
    assert (baseline_home(matchups) == 1.0).all()


def test_baseline_record_predicts_team_with_better_form(matchups):
    assert list(baseline_record(matchups)) == [1.0, 0.0, 1.0, 0.0]


def test_baseline_record_gives_half_on_tie():
    tied = pd.DataFrame({"diff_win_pct_last10": [0.0]})
    assert baseline_record(tied)[0] == 0.5


def test_accuracy_of_record_baseline(matchups):
    # predictions 1,0,1,0 against actual 1,1,0,0: two matches out of four
    labels = (baseline_record(matchups) >= 0.5).astype(int)
    assert accuracy(matchups["home_win"], labels) == pytest.approx(0.5)


def test_log_loss_of_a_coin_flip_is_ln_2():
    y = np.array([1, 0])
    p = np.array([0.5, 0.5])
    assert log_loss(y, p) == pytest.approx(np.log(2))


def test_brier_of_confident_correct_predictions():
    y = np.array([1, 0, 1, 0])
    p = np.array([0.9, 0.1, 0.9, 0.1])
    # each prediction is off by 0.1, so the squared error is 0.01
    assert brier(y, p) == pytest.approx(0.01)
    