"""Stage 1 — primary anomaly alarm: online EWMA (TinyML)."""

from __future__ import annotations

import numpy as np

from cascade.config import EWMA_ALPHA, READY_MIN, RING


class ScoreRing:
    def __init__(self) -> None:
        self.buf = np.zeros(RING, dtype=np.float32)
        self.count = 0
        self.i = 0

    def push(self, score: float) -> None:
        self.buf[self.i] = np.float32(score)
        self.i = (self.i + 1) % RING
        if self.count < RING:
            self.count += 1

    def ready(self) -> bool:
        return self.count >= RING

    def threshold(self) -> float:
        if self.count < RING:
            return float("inf")
        return float(np.sort(self.buf)[RING - 2])


class EWMAAlarm:
    """Running EWMA reference. Alarm when score > 2nd-largest of last 256 scores."""

    name = "ewma"

    def __init__(self, dim: int, alpha: float = EWMA_ALPHA) -> None:
        self.dim = dim
        self.alpha = np.float32(alpha)
        self.n = 0
        self.mean = np.zeros(dim, dtype=np.float32)
        self.var = np.zeros(dim, dtype=np.float32)
        self.ring = ScoreRing()

    def reset(self) -> None:
        self.__init__(self.dim, float(self.alpha))

    def ready(self) -> bool:
        return self.n >= READY_MIN

    def score(self, x: np.ndarray) -> float:
        if self.n < 2:
            return 0.0
        sigma = np.sqrt(np.maximum(self.var, np.float32(1e-8)))
        return float(np.max(np.abs(x - self.mean) / sigma))

    def learn(self, x: np.ndarray) -> None:
        if self.n == 0:
            self.mean = x.astype(np.float32, copy=True)
            self.var[:] = 0
            self.n = 1
            return
        a = self.alpha
        diff = x - self.mean
        self.mean = (np.float32(1) - a) * self.mean + a * x
        self.var = (np.float32(1) - a) * (self.var + a * diff * diff)
        self.n += 1

    def step(self, x: np.ndarray) -> tuple[bool, float]:
        """Score, maybe alarm, then always learn. Returns (alarm, score)."""
        x = np.asarray(x, dtype=np.float32)
        if not self.ready():
            self.learn(x)
            return False, 0.0
        score = self.score(x)
        alarm = bool(self.ring.ready() and score > self.ring.threshold())
        self.learn(x)
        self.ring.push(score)
        return alarm, score
