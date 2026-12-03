import numpy as np


def risk_category(p, thr):
    return np.where(
        p >= thr,
        "High",
        np.where(p >= 0.5 * thr, "Medium", "Low")
    )