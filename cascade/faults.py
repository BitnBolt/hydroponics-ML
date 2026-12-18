"""Planted fault episodes (same magnitudes as the TinyML study)."""

from __future__ import annotations

import numpy as np

from cascade.config import FAULT_LEN, FAULTS


def inject_episode(
    window: np.ndarray,
    channel: int,
    kind: str,
    rng: np.random.Generator,
    mean: float,
    std: float,
) -> tuple[np.ndarray, np.ndarray]:
    y = window.copy()
    n = len(y)
    std = float(max(std, 1e-3))
    if kind == "bias_up":
        y[:, channel] = y[:, channel] + np.float32(0.15 * mean)
        idx = np.arange(n)
    elif kind == "bias_down":
        y[:, channel] = y[:, channel] - np.float32(0.15 * mean)
        idx = np.arange(n)
    elif kind == "drift_up":
        y[:, channel] = y[:, channel] + np.linspace(0, 0.20 * mean, n, dtype=np.float32)
        idx = np.arange(n)
    elif kind == "drift_down":
        y[:, channel] = y[:, channel] - np.linspace(0, 0.20 * mean, n, dtype=np.float32)
        idx = np.arange(n)
    elif kind == "precision":
        y[:, channel] = y[:, channel] + rng.normal(0.0, 0.25 * std, n).astype(np.float32)
        idx = np.arange(n)
    elif kind == "spike":
        k = 2
        idx = rng.choice(n, size=k, replace=False)
        signs = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=k)
        y[idx, channel] = y[idx, channel] + signs * np.float32(5.0 * std)
    elif kind == "stuck":
        y[:, channel] = np.float32(y[0, channel])
        idx = np.arange(n)
    else:
        raise ValueError(kind)
    return y, np.asarray(idx, dtype=int)


def onset_list(test_len: int, fault_len: int = FAULT_LEN, n_onsets: int = 8) -> list[int]:
    span = test_len - fault_len - 1
    return [int(v) for v in np.linspace(max(8, fault_len), span, n_onsets)]
