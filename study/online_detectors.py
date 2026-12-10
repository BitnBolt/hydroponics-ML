"""Online anomaly detectors whose state fits an ESP32.

Each detector exposes one score per sample (higher means more anomalous).
The reference keeps updating on every sample, including alarms. Freezing the
reference after the first alarm latches the detector on a non-stationary
hydroponic stream. The on-device threshold is the second-largest score among
the last RING scores, which is about a 0.4% tail of recent behaviour. No raw
sample is stored except that fixed ring.
"""

from __future__ import annotations

import copy

import numpy as np

RING = 256
READY_MIN = 32
HST_TREES = 8
HST_HEIGHT = 5
HST_WINDOW = 128
CUSUM_K = np.float32(0.5)
EWMA_ALPHA = np.float32(0.05)


def _f32(x) -> np.ndarray:
    return np.asarray(x, dtype=np.float32)


class ScoreRing:
    """Fixed ring. Threshold is the second-largest value once the ring is full."""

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
            return np.float32(1e30)
        ordered = np.sort(self.buf)
        return float(ordered[RING - 2])

    def nbytes(self) -> int:
        return int(self.buf.nbytes + 8)


def solve_float32(a: np.ndarray, b: np.ndarray) -> np.ndarray | None:
    """Gaussian elimination with partial pivoting. Matches the C solver's order."""
    dim = int(b.shape[0])
    m = np.empty((dim, dim + 1), dtype=np.float32)
    m[:, :dim] = a
    m[:, dim] = b
    for col in range(dim):
        piv = col + int(np.argmax(np.abs(m[col:, col])))
        if abs(float(m[piv, col])) < 1e-12:
            return None
        if piv != col:
            m[[col, piv]] = m[[piv, col]]
        pivot = m[col, col]
        m[col] = m[col] / pivot
        for row in range(dim):
            if row == col:
                continue
            m[row] = m[row] - m[col] * m[row, col]
    return m[:, dim].copy()


class ZScore:
    name = "zscore"

    def __init__(self, dim: int) -> None:
        self.dim = dim
        self.n = np.float32(0)
        self.mean = np.zeros(dim, dtype=np.float32)
        self.m2 = np.zeros(dim, dtype=np.float32)
        self.ring = ScoreRing()

    def ready(self) -> bool:
        return float(self.n) >= READY_MIN

    def score(self, x: np.ndarray) -> float:
        if float(self.n) < 2:
            return 0.0
        var = self.m2 / self.n
        sigma = np.sqrt(np.maximum(var, np.float32(1e-8)))
        z = np.abs(x - self.mean) / sigma
        return float(np.max(z))

    def learn(self, x: np.ndarray) -> None:
        self.n = np.float32(float(self.n) + 1.0)
        delta = x - self.mean
        self.mean = self.mean + delta / self.n
        delta2 = x - self.mean
        self.m2 = self.m2 + delta * delta2

    def nbytes(self) -> int:
        return int(self.mean.nbytes + self.m2.nbytes + 4 + self.ring.nbytes())


class EWMA:
    name = "ewma"

    def __init__(self, dim: int) -> None:
        self.dim = dim
        self.n = 0
        self.mean = np.zeros(dim, dtype=np.float32)
        self.var = np.zeros(dim, dtype=np.float32)
        self.ring = ScoreRing()

    def ready(self) -> bool:
        return self.n >= READY_MIN

    def score(self, x: np.ndarray) -> float:
        if self.n < 2:
            return 0.0
        sigma = np.sqrt(np.maximum(self.var, np.float32(1e-8)))
        z = np.abs(x - self.mean) / sigma
        return float(np.max(z))

    def learn(self, x: np.ndarray) -> None:
        if self.n == 0:
            self.mean = x.copy()
            self.var[:] = 0
            self.n = 1
            return
        diff = x - self.mean
        self.mean = (np.float32(1) - EWMA_ALPHA) * self.mean + EWMA_ALPHA * x
        self.var = (np.float32(1) - EWMA_ALPHA) * (self.var + EWMA_ALPHA * diff * diff)
        self.n += 1

    def nbytes(self) -> int:
        return int(self.mean.nbytes + self.var.nbytes + 4 + self.ring.nbytes())


class CUSUM:
    name = "cusum"

    def __init__(self, dim: int) -> None:
        self.dim = dim
        self.n = np.float32(0)
        self.mean = np.zeros(dim, dtype=np.float32)
        self.m2 = np.zeros(dim, dtype=np.float32)
        self.gp = np.zeros(dim, dtype=np.float32)
        self.gn = np.zeros(dim, dtype=np.float32)
        self.ring = ScoreRing()

    def ready(self) -> bool:
        return float(self.n) >= READY_MIN

    def score(self, x: np.ndarray) -> float:
        """Advance the cumulative sums. The reference mean is unchanged here."""
        if float(self.n) < 2:
            return 0.0
        var = self.m2 / self.n
        sigma = np.sqrt(np.maximum(var, np.float32(1e-8)))
        z = (x - self.mean) / sigma
        self.gp = np.maximum(np.float32(0), self.gp + z - CUSUM_K)
        self.gn = np.maximum(np.float32(0), self.gn - z - CUSUM_K)
        return float(max(np.max(self.gp), np.max(self.gn)))

    def learn(self, x: np.ndarray) -> None:
        self.n = np.float32(float(self.n) + 1.0)
        delta = x - self.mean
        self.mean = self.mean + delta / self.n
        delta2 = x - self.mean
        self.m2 = self.m2 + delta * delta2

    def nbytes(self) -> int:
        return int(
            self.mean.nbytes + self.m2.nbytes + self.gp.nbytes + self.gn.nbytes + 4 + self.ring.nbytes()
        )


class Mahalanobis:
    name = "mahalanobis"

    def __init__(self, dim: int) -> None:
        self.dim = dim
        self.n = np.float32(0)
        self.mean = np.zeros(dim, dtype=np.float32)
        self.m2 = np.zeros((dim, dim), dtype=np.float32)
        self.ring = ScoreRing()

    def ready(self) -> bool:
        return float(self.n) >= max(READY_MIN, self.dim + 2)

    def score(self, x: np.ndarray) -> float:
        n = float(self.n)
        if n < self.dim + 1:
            return 0.0
        delta = x - self.mean
        cov = self.m2 / np.float32(n)
        trace = float(np.trace(cov))
        ridge = np.float32(1e-4 * (trace / self.dim) + 1e-5)
        cov = cov.copy()
        cov.flat[:: self.dim + 1] += ridge
        solved = solve_float32(cov, delta)
        if solved is None:
            return 0.0
        dist2 = float(np.dot(delta, solved))
        if dist2 < 0:
            return 0.0
        return float(np.sqrt(np.float32(dist2)))

    def learn(self, x: np.ndarray) -> None:
        self.n = np.float32(float(self.n) + 1.0)
        delta = x - self.mean
        self.mean = self.mean + delta / self.n
        delta2 = x - self.mean
        self.m2 = self.m2 + np.outer(delta, delta2)

    def nbytes(self) -> int:
        return int(self.mean.nbytes + self.m2.nbytes + 4 + self.ring.nbytes())


class StuckRun:
    name = "stuck"

    def __init__(self, dim: int) -> None:
        self.dim = dim
        self.n = 0
        self.last = np.zeros(dim, dtype=np.float32)
        self.run = np.zeros(dim, dtype=np.int32)
        self.ring = ScoreRing()

    def ready(self) -> bool:
        return self.n >= READY_MIN

    def score(self, x: np.ndarray) -> float:
        if self.n == 0:
            self.last = x.copy()
            self.run[:] = 1
            self.n = 1
            return 1.0
        tol = np.float32(1e-3) + np.float32(1e-4) * np.abs(self.last)
        same = np.abs(x - self.last) <= tol
        run = np.where(same, self.run + 1, 1).astype(np.int32)
        self.run = run
        self.last = x.copy()
        self.n += 1
        return float(np.max(self.run))

    def learn(self, x: np.ndarray) -> None:
        return None

    def nbytes(self) -> int:
        return int(self.last.nbytes + self.run.nbytes + 4 + self.ring.nbytes())


class HalfSpaceTrees:
    """Windowed half-space trees (Tan, Ting, Liu, 2011), fixed-size arrays."""

    name = "hst"

    def __init__(self, dim: int, seed: int = 42) -> None:
        self.dim = dim
        self.n_trees = HST_TREES
        self.height = HST_HEIGHT
        self.window = HST_WINDOW
        self.n_nodes = 2 ** (HST_HEIGHT + 1) - 1
        self.leaf_start = 2 ** HST_HEIGHT - 1
        self.rng = np.random.default_rng(seed)
        self.built = False
        self.counter = 0
        self.first_window = True
        self.seen = 0
        self.feature = np.zeros((HST_TREES, self.n_nodes), dtype=np.int16)
        self.threshold = np.zeros((HST_TREES, self.n_nodes), dtype=np.float32)
        self.l_mass = np.zeros((HST_TREES, self.n_nodes), dtype=np.int32)
        self.r_mass = np.zeros((HST_TREES, self.n_nodes), dtype=np.int32)
        self.limits = np.zeros((dim, 2), dtype=np.float32)
        self._init_min = np.full(dim, np.inf, dtype=np.float64)
        self._init_max = np.full(dim, -np.inf, dtype=np.float64)
        self.ring = ScoreRing()

    def ready(self) -> bool:
        return (not self.first_window) and self.built

    def _build_node(self, tree: int, node: int, limits: list[list[float]], depth: int) -> None:
        if depth == self.height:
            return
        widths = [max(limits[i][1] - limits[i][0], 1e-6) for i in range(self.dim)]
        feat = int(self.rng.choice(self.dim, p=np.asarray(widths) / sum(widths)))
        a, b = limits[feat]
        pad = 0.15 * (b - a)
        lo, hi = a + pad, b - pad
        if hi <= lo:
            at = 0.5 * (a + b)
        else:
            at = float(self.rng.uniform(lo, hi))
        self.feature[tree, node] = feat
        self.threshold[tree, node] = np.float32(at)
        saved = (limits[feat][0], limits[feat][1])
        limits[feat][0], limits[feat][1] = saved[0], at
        self._build_node(tree, 2 * node + 1, limits, depth + 1)
        limits[feat][0], limits[feat][1] = at, saved[1]
        self._build_node(tree, 2 * node + 2, limits, depth + 1)
        limits[feat][0], limits[feat][1] = saved

    def _ensure(self, x: np.ndarray) -> None:
        if self.built:
            return
        self._init_min = np.minimum(self._init_min, x)
        self._init_max = np.maximum(self._init_max, x)
        self.seen += 1
        if self.seen < 64:
            return
        span = np.maximum(self._init_max - self._init_min, 1.0)
        lo = self._init_min - 0.1 * span
        hi = self._init_max + 0.1 * span
        self.limits[:, 0] = lo
        self.limits[:, 1] = hi
        for tree in range(self.n_trees):
            limits = self.limits.astype(np.float64).tolist()
            self._build_node(tree, 0, limits, 0)
        self.built = True

    def _walk(self, tree: int, x: np.ndarray):
        node = 0
        while True:
            yield node
            if node >= self.leaf_start:
                break
            feat = int(self.feature[tree, node])
            if float(x[feat]) < float(self.threshold[tree, node]):
                node = 2 * node + 1
            else:
                node = 2 * node + 2

    def score(self, x: np.ndarray) -> float:
        if self.first_window or not self.built:
            return 0.0
        total = 0.0
        size_limit = 0.1 * self.window
        for tree in range(self.n_trees):
            for depth, node in enumerate(self._walk(tree, x)):
                mass = int(self.r_mass[tree, node])
                total += mass * (2 ** depth)
                if mass < size_limit:
                    break
        max_score = self.n_trees * self.window * (2 ** (self.height + 1) - 1)
        return float(1.0 - (total / max_score))

    def learn(self, x: np.ndarray) -> None:
        self._ensure(x)
        if not self.built:
            return
        for tree in range(self.n_trees):
            for node in self._walk(tree, x):
                self.l_mass[tree, node] += 1
        self.counter += 1
        if self.counter == self.window:
            self.r_mass[:, :] = self.l_mass
            self.l_mass[:, :] = 0
            self.first_window = False
            self.counter = 0

    def nbytes(self) -> int:
        return int(
            self.feature.nbytes
            + self.threshold.nbytes
            + self.l_mass.nbytes
            + self.r_mass.nbytes
            + self.limits.nbytes
            + self.ring.nbytes()
        )


def step(det, x: np.ndarray) -> bool:
    """Score one sample, then always update the reference and the score ring."""
    if not det.ready():
        det.learn(x)
        if det.name == "stuck":
            det.score(x)
        return False
    score = float(det.score(x))
    alarm = bool(det.ring.ready() and score > det.ring.threshold())
    det.learn(x)
    det.ring.push(score)
    return alarm


class Combo:
    def __init__(self, name: str, members: list, rule: str) -> None:
        self.name = name
        self.members = members
        self.rule = rule

    def nbytes(self) -> int:
        return int(sum(m.nbytes() for m in self.members))


def combo_alarm(combo: Combo, x: np.ndarray) -> bool:
    flags = [step(m, x) for m in combo.members]
    count = sum(flags)
    if combo.rule == "or":
        return count >= 1
    if combo.rule == "vote2":
        return count >= 2
    raise ValueError(combo.rule)


def clone(det):
    return copy.deepcopy(det)


def make_singles(dim: int) -> list:
    return [
        ZScore(dim),
        EWMA(dim),
        CUSUM(dim),
        Mahalanobis(dim),
        StuckRun(dim),
        HalfSpaceTrees(dim),
    ]


def make_systems(dim: int) -> list:
    singles = make_singles(dim)
    by = {d.name: d for d in singles}

    def take(*names: str) -> list:
        return [clone(by[n]) for n in names]

    systems: list = list(singles)
    systems.append(Combo("or_z_cusum", take("zscore", "cusum"), "or"))
    systems.append(Combo("or_z_cusum_stuck", take("zscore", "cusum", "stuck"), "or"))
    systems.append(Combo("or_cusum_mahalanobis", take("cusum", "mahalanobis"), "or"))
    systems.append(
        Combo(
            "or_z_cusum_stuck_maha",
            take("zscore", "cusum", "stuck", "mahalanobis"),
            "or",
        )
    )
    systems.append(
        Combo("vote2_z_cusum_maha", take("zscore", "cusum", "mahalanobis"), "vote2")
    )
    return systems
