"""Stage 2 — classify fault type after stage 1 alarms.

Default: Random Forest on window features (framework role of XGB/RF).
Also ships a tiny rule fallback for boards without the RF blob.
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier

from cascade.config import CLASSES, MODEL_DIR
from cascade.features import FEATURE_NAMES


def classify_rules(f: np.ndarray) -> str:
    """TinyML fallback. f is a vector in FEATURE_NAMES order."""
    stuck_frac, n_peaks, max_abs_z, mean_shift, slope_norm, _var_ratio, end_shift = f
    if stuck_frac >= 0.80 and max_abs_z < 3.5:
        return "stuck"
    if n_peaks <= 3 and max_abs_z >= 4.0 and mean_shift < 2.5:
        return "spike"
    if slope_norm >= 2.5 and end_shift >= 2.0:
        return "drift"
    if slope_norm >= 1.8 and slope_norm >= 0.7 * max(mean_shift, 1e-6):
        return "drift"
    if mean_shift >= 1.5 and slope_norm < 2.5 and end_shift < 4.0:
        return "bias"
    if mean_shift < 1.5 and max_abs_z < 3.5 and slope_norm < 2.0:
        return "precision"
    if max_abs_z >= 4.0:
        return "spike"
    if stuck_frac >= 0.60:
        return "stuck"
    if mean_shift >= 1.2:
        return "bias"
    return "precision"


def train_random_forest(X: np.ndarray, y: np.ndarray, seed: int = 0) -> RandomForestClassifier:
    clf = RandomForestClassifier(
        n_estimators=64,
        max_depth=8,
        min_samples_leaf=3,
        class_weight="balanced_subsample",
        random_state=seed,
        n_jobs=-1,
    )
    clf.fit(X, y)
    return clf


def save_model(clf: RandomForestClassifier, path: Path | None = None) -> Path:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    path = path or (MODEL_DIR / "stage2_rf.joblib")
    joblib.dump({"model": clf, "features": FEATURE_NAMES, "classes": CLASSES}, path)
    return path


def load_model(path: Path | None = None) -> RandomForestClassifier:
    path = path or (MODEL_DIR / "stage2_rf.joblib")
    blob = joblib.load(path)
    return blob["model"]


class Stage2:
    def __init__(self, clf: RandomForestClassifier | None = None) -> None:
        self.clf = clf

    @classmethod
    def from_disk(cls, path: Path | None = None) -> "Stage2":
        return cls(load_model(path))

    def predict(self, f: np.ndarray) -> str:
        f = np.asarray(f, dtype=np.float64).reshape(1, -1)
        if self.clf is None:
            return classify_rules(f.ravel())
        return str(self.clf.predict(f)[0])

    def predict_proba(self, f: np.ndarray) -> dict[str, float]:
        f = np.asarray(f, dtype=np.float64).reshape(1, -1)
        if self.clf is None:
            label = classify_rules(f.ravel())
            return {c: (1.0 if c == label else 0.0) for c in CLASSES}
        probs = self.clf.predict_proba(f)[0]
        return {str(c): float(p) for c, p in zip(self.clf.classes_, probs)}
