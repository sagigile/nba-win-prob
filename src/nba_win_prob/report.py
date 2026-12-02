from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # draw straight to a file, no window, so it works anywhere
import matplotlib.pyplot as plt
import numpy as np
from sklearn.calibration import calibration_curve


def calibration_plot(y_true: np.ndarray, p: np.ndarray, out_path: Path) -> Path:
    # prob_true: how often home teams actually won in each bin
    # prob_pred: the average probability the model predicted in that bin
    prob_true, prob_pred = calibration_curve(y_true, p, n_bins=10)

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], linestyle="--", label="perfect calibration")
    ax.plot(prob_pred, prob_true, marker="o", label="model")
    ax.set_xlabel("predicted probability of home win")
    ax.set_ylabel("actual home win rate")
    ax.set_title("Calibration")
    ax.legend()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return out_path