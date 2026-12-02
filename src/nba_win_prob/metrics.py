import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss as sk_log_loss


def accuracy(y_true, y_pred_label) -> float:
    return float(accuracy_score(y_true, y_pred_label))


def log_loss(y_true, p) -> float:
    return float(sk_log_loss(y_true, p, labels=[0, 1]))


def brier(y_true, p) -> float:
    return float(brier_score_loss(y_true, p))


def baseline_home(matchups: pd.DataFrame) -> np.ndarray:
    """Always predict that the home team wins."""
    return np.ones(len(matchups))


def baseline_record(matchups: pd.DataFrame) -> np.ndarray:
    """Predict the team with the better recent form; 0.5 when they are tied."""
    diff = matchups["diff_win_pct_last10"].to_numpy()
    return np.where(diff > 0, 1.0, np.where(diff < 0, 0.0, 0.5))