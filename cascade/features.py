"""Window features for stage-2 fault typing."""

from __future__ import annotations

import numpy as np

FEATURE_NAMES = [
    "stuck_frac",
    "n_peaks",
    "max_abs_z",
    "mean_shift",
    "slope_norm",
    "var_ratio",
    "end_shift",
]


def window_features(window: np.ndarray, channel: int, mean: float, std: float) -> np.ndarray:
    std = float(max(std, 1e-3))
    col = window[:, channel].astype(np.float64)
    n = len(col)
    z = (col - mean) / std
    abs_z = np.abs(z)
    run = 1
    best = 1
    for i in range(1, n):
        if abs(col[i] - col[i - 1]) <= 1e-6 * max(1.0, abs(col[i])):
            run += 1
            best = max(best, run)
        else:
            run = 1
    t = np.arange(n, dtype=np.float64)
    slope = float(np.polyfit(t, col, 1)[0]) if n >= 2 else 0.0
    return np.array(
        [
            best / n,
            float((abs_z >= 4.0).sum()),
            float(abs_z.max()) if n else 0.0,
            float(abs(col.mean() - mean) / std),
            float(abs(slope) * n / std),
            float(max(col.var(), 1e-12) / max(std * std, 1e-12)),
            float(abs(col[-1] - col[0]) / std),
        ],
        dtype=np.float64,
    )


def dominant_channel(x: np.ndarray, mean: np.ndarray, std: np.ndarray) -> int:
    z = np.abs((x - mean) / np.maximum(std, 1e-3))
    return int(np.argmax(z))
