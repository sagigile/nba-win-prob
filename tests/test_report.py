import numpy as np
from nba_win_prob.report import calibration_plot


def test_calibration_plot_writes_png(tmp_path):
    out = calibration_plot(
        np.array([0, 1, 1, 0]),
        np.array([0.2, 0.8, 0.6, 0.4]),
        tmp_path / "cal.png",
    )
    assert out.exists()
    assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"  # the PNG file signature