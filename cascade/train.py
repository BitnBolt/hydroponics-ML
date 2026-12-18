"""Train stage-2 Random Forest from EWMA alarms on planted faults."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cascade.config import (  # noqa: E402
    FAULT_LEN,
    FAULTS,
    FINE_TO_COARSE,
    MODEL_DIR,
    N_ONSETS,
    NODES,
    RESULT_DIR,
)
from cascade.faults import inject_episode, onset_list  # noqa: E402
from cascade.features import FEATURE_NAMES, window_features  # noqa: E402
from cascade.nodes import load_node, longest_stretches  # noqa: E402
from cascade.stage1 import EWMAAlarm  # noqa: E402
from cascade.stage2 import Stage2, save_model, train_random_forest  # noqa: E402


def _snapshot(det: EWMAAlarm) -> EWMAAlarm:
    import copy

    return copy.deepcopy(det)


def collect_alarm_examples(node: str, stretches: list[pd.DataFrame]) -> list[dict]:
    channels = NODES[node]["channels"]
    rows: list[dict] = []
    for stretch_i, g in enumerate(stretches, start=1):
        good = g[g["valid"]].reset_index(drop=True)
        if len(good) < 600:
            continue
        x = good[channels].to_numpy(np.float32)
        split = len(x) // 2
        warmup, test = x[:split], x[split:]
        mean = warmup.mean(axis=0)
        std = np.maximum(warmup.std(axis=0), 1e-3)
        onsets = onset_list(len(test), FAULT_LEN, N_ONSETS)

        det = EWMAAlarm(x.shape[1])
        for row in warmup:
            det.step(row)
        snaps = {}
        # Walk clean test once to freeze snapshots at onsets.
        d = _snapshot(det)
        wanted = set(onsets)
        for i, row in enumerate(test):
            if i in wanted:
                snaps[i] = _snapshot(d)
            d.step(row)

        for onset in onsets:
            for ch, cname in enumerate(channels):
                for kind in FAULTS:
                    rng = np.random.default_rng(1000 + onset + ch * 19 + FAULTS.index(kind))
                    episode, _ = inject_episode(
                        test[onset : onset + FAULT_LEN],
                        ch,
                        kind,
                        rng,
                        float(mean[ch]),
                        float(std[ch]),
                    )
                    d2 = _snapshot(snaps[onset])
                    first = None
                    for t in range(len(episode)):
                        alarm, _ = d2.step(episode[t])
                        if alarm:
                            first = t
                            break
                    if first is None:
                        continue
                    win = episode[: first + 1]
                    if len(win) < 4:
                        win = episode
                    feat = window_features(win, ch, float(mean[ch]), float(std[ch]))
                    rows.append(
                        {
                            "node": node,
                            "stretch": stretch_i,
                            "channel": cname,
                            "fault_fine": kind,
                            "fault_type": FINE_TO_COARSE[kind],
                            **{FEATURE_NAMES[i]: float(feat[i]) for i in range(len(FEATURE_NAMES))},
                        }
                    )
    return rows


def main() -> None:
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    all_rows: list[dict] = []
    for node in NODES:
        print(f"collect {node}", flush=True)
        df = load_node(node)
        stretches = longest_stretches(df, k=4, min_rows=600)
        if not stretches and node == "LMS":
            stretches = longest_stretches(df, k=1, min_rows=200)
        part = collect_alarm_examples(node, stretches)
        print(f"  examples {len(part)}", flush=True)
        all_rows.extend(part)

    data = pd.DataFrame(all_rows)
    if data.empty:
        raise RuntimeError("no training examples; EWMA never alarmed on planted faults")
    data.to_csv(RESULT_DIR / "stage2_train_examples.csv", index=False)

    X = data[FEATURE_NAMES].to_numpy(np.float64)
    y = data["fault_type"].to_numpy()
    # Hold out 25% by row for a quick check (shuffled).
    rng = np.random.default_rng(0)
    idx = rng.permutation(len(data))
    cut = int(0.75 * len(idx))
    tr, te = idx[:cut], idx[cut:]
    clf = train_random_forest(X[tr], y[tr], seed=0)
    pred = clf.predict(X[te])
    acc = float((pred == y[te]).mean())
    path = save_model(clf)
    summary = {
        "n_examples": int(len(data)),
        "holdout_accuracy": acc,
        "model_path": str(path),
        "stage1": "ewma",
        "stage2": "random_forest",
        "why_not_isolation_forest": (
            "EWMA won the TinyML comparison under a 2% false-alarm rule; "
            "Isolation Forest is kept only as an offline baseline in evaluate.py."
        ),
        "class_counts": data["fault_type"].value_counts().to_dict(),
    }
    (RESULT_DIR / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    # Smoke-load
    Stage2.from_disk(path)
    print("saved", path, flush=True)


if __name__ == "__main__":
    main()
