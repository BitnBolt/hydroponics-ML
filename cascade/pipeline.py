"""End-to-end two-stage cascade on a node stream."""

from __future__ import annotations

import copy

import numpy as np
import pandas as pd

from cascade.config import NODES, WINDOW
from cascade.features import dominant_channel, window_features
from cascade.stage1 import EWMAAlarm
from cascade.stage2 import Stage2


class Cascade:
    """Stage 1 EWMA alarm → stage 2 type label (RF or rules)."""

    def __init__(self, dim: int, stage2: Stage2 | None = None) -> None:
        self.alarm = EWMAAlarm(dim)
        self.stage2 = stage2 or Stage2()
        self.buf: list[np.ndarray] = []
        self.ref_mean = np.zeros(dim, dtype=np.float64)
        self.ref_std = np.ones(dim, dtype=np.float64)
        self._ref_n = 0

    def reset(self) -> None:
        dim = self.alarm.dim
        self.alarm.reset()
        self.buf = []
        self.ref_mean = np.zeros(dim, dtype=np.float64)
        self.ref_std = np.ones(dim, dtype=np.float64)
        self._ref_n = 0

    def _update_ref(self, x: np.ndarray) -> None:
        self._ref_n += 1
        if self._ref_n == 1:
            self.ref_mean = x.astype(np.float64)
            self.ref_std = np.ones_like(self.ref_mean)
            return
        # Welford for stage-2 baseline.
        delta = x - self.ref_mean
        self.ref_mean = self.ref_mean + delta / self._ref_n
        # Keep EWMA std as a practical scale once ready.
        if self.alarm.n >= 2:
            self.ref_std = np.sqrt(np.maximum(self.alarm.var, 1e-8)).astype(np.float64)

    def step(self, x: np.ndarray, valid: bool = True) -> dict:
        x = np.asarray(x, dtype=np.float32)
        if not valid:
            return {
                "anomaly": 1,
                "score": float("nan"),
                "fault_type": "bad_reading",
                "channel": -1,
            }
        alarm, score = self.alarm.step(x)
        self._update_ref(x)
        self.buf.append(x.copy())
        if len(self.buf) > WINDOW:
            self.buf = self.buf[-WINDOW:]
        if not alarm:
            return {
                "anomaly": 0,
                "score": score,
                "fault_type": "normal",
                "channel": -1,
            }
        win = np.stack(self.buf, axis=0)
        ch = dominant_channel(x, self.ref_mean, self.ref_std)
        feat = window_features(win, ch, float(self.ref_mean[ch]), float(self.ref_std[ch]))
        label = self.stage2.predict(feat)
        return {
            "anomaly": 1,
            "score": score,
            "fault_type": label,
            "channel": ch,
            "features": feat,
        }


def score_dataframe(df: pd.DataFrame, node: str, stage2: Stage2 | None = None) -> pd.DataFrame:
    channels = NODES[node]["channels"]
    time_col = NODES[node]["time"]
    cas = Cascade(len(channels), stage2=stage2)
    rows = []
    prev_stretch = None
    for _, row in df.iterrows():
        stretch = int(row["stretch"])
        if prev_stretch is not None and stretch != prev_stretch:
            cas.reset()
        prev_stretch = stretch
        x = row[channels].to_numpy(np.float32)
        out = cas.step(x, valid=bool(row["valid"]))
        rows.append(
            {
                time_col: row[time_col],
                **{c: row[c] for c in channels},
                "stretch": stretch,
                "valid": bool(row["valid"]),
                "anomaly": out["anomaly"],
                "score": out["score"],
                "fault_type": out["fault_type"],
                "channel_idx": out["channel"],
            }
        )
    return pd.DataFrame(rows)


def clone_cascade(cas: Cascade) -> Cascade:
    return copy.deepcopy(cas)
