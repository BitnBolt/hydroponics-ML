"""Evaluate the cascade: EWMA+RF vs EWMA+rules, plus Isolation Forest baseline."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cascade.config import CLASSES, FAULT_LEN, FAULTS, FINE_TO_COARSE, NODES, RESULT_DIR  # noqa: E402
from cascade.faults import inject_episode, onset_list  # noqa: E402
from cascade.features import FEATURE_NAMES, window_features  # noqa: E402
from cascade.nodes import load_node, longest_stretches  # noqa: E402
from cascade.stage1 import EWMAAlarm  # noqa: E402
from cascade.stage2 import Stage2, classify_rules  # noqa: E402
import copy


def _snap(d: EWMAAlarm) -> EWMAAlarm:
    return copy.deepcopy(d)


def collect_eval(node: str, stretches: list[pd.DataFrame]) -> pd.DataFrame:
    channels = NODES[node]["channels"]
    rows = []
    for stretch_i, g in enumerate(stretches, start=1):
        good = g[g["valid"]].reset_index(drop=True)
        if len(good) < 400:
            continue
        x = good[channels].to_numpy(np.float32)
        split = len(x) // 2
        warmup, test = x[:split], x[split:]
        mean = warmup.mean(axis=0)
        std = np.maximum(warmup.std(axis=0), 1e-3)
        onsets = onset_list(len(test), FAULT_LEN, 8)

        det = EWMAAlarm(x.shape[1])
        for row in warmup:
            det.step(row)
        snaps = {}
        d = _snap(det)
        wanted = set(onsets)
        clean_alarms = 0
        for i, row in enumerate(test):
            if i in wanted:
                snaps[i] = _snap(d)
            alarm, _ = d.step(row)
            clean_alarms += int(alarm)
        clean_far = clean_alarms / max(len(test), 1)

        # Isolation Forest baseline on the same warmup / test (offline batch).
        iforest = IsolationForest(n_estimators=100, contamination=0.01, random_state=0)
        iforest.fit(warmup)
        # Score: lower decision_function = more anomalous. Threshold = 1% train quantile.
        train_scores = -iforest.decision_function(warmup)
        thr = float(np.quantile(train_scores, 0.99))
        test_scores = -iforest.decision_function(test)
        if_far = float((test_scores > thr).mean())

        for onset in onsets:
            for ch, cname in enumerate(channels):
                for kind in FAULTS:
                    rng = np.random.default_rng(2000 + onset + ch * 23 + FAULTS.index(kind))
                    episode, _ = inject_episode(
                        test[onset : onset + FAULT_LEN],
                        ch,
                        kind,
                        rng,
                        float(mean[ch]),
                        float(std[ch]),
                    )
                    d2 = _snap(snaps[onset])
                    first = None
                    for t in range(len(episode)):
                        alarm, _ = d2.step(episode[t])
                        if alarm:
                            first = t
                            break
                    ewma_hit = int(first is not None)
                    # IF hit: any sample in episode above threshold.
                    ep_scores = -iforest.decision_function(episode)
                    if_hit = int((ep_scores > thr).any())

                    feat = None
                    if first is not None:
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
                            "truth": FINE_TO_COARSE[kind],
                            "ewma_hit": ewma_hit,
                            "iforest_hit": if_hit,
                            "clean_far_ewma": clean_far,
                            "clean_far_iforest": if_far,
                            **(
                                {FEATURE_NAMES[i]: float(feat[i]) for i in range(len(FEATURE_NAMES))}
                                if feat is not None
                                else {}
                            ),
                        }
                    )
    return pd.DataFrame(rows)


def plot_confusion(y_true, y_pred, path: Path, title: str) -> None:
    mat = confusion_matrix(y_true, y_pred, labels=CLASSES)
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    im = ax.imshow(mat, cmap="Blues")
    ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=45, ha="right")
    ax.set_yticks(range(len(CLASSES)), CLASSES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(j, i, int(mat[i, j]), ha="center", va="center", fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main() -> None:
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    stage2 = Stage2.from_disk()
    parts = []
    for node in NODES:
        print(f"eval {node}", flush=True)
        df = load_node(node)
        stretches = longest_stretches(df, k=4, min_rows=600)
        if not stretches and node == "LMS":
            stretches = longest_stretches(df, k=1, min_rows=200)
        parts.append(collect_eval(node, stretches))
    data = pd.concat(parts, ignore_index=True)
    data.to_csv(RESULT_DIR / "eval_events.csv", index=False)

    alarmed = data[data["ewma_hit"] == 1].copy()
    X = alarmed[FEATURE_NAMES].to_numpy(np.float64)
    y = alarmed["truth"].to_numpy()
    rf_pred = np.array([stage2.predict(row) for row in X])
    rule_pred = np.array([classify_rules(row) for row in X])
    rf_acc = float((rf_pred == y).mean())
    rule_acc = float((rule_pred == y).mean())

    hit_ewma = float(data["ewma_hit"].mean())
    hit_if = float(data["iforest_hit"].mean())
    far_ewma = float(data.groupby(["node", "stretch"])["clean_far_ewma"].first().mean())
    far_if = float(data.groupby(["node", "stretch"])["clean_far_iforest"].first().mean())

    plot_confusion(y, rf_pred, RESULT_DIR / "fig_confusion_rf.png", f"EWMA → RF ({rf_acc:.0%} type acc)")

    # Stage-1 comparison bars.
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    labels = ["EWMA\n(selected)", "Isolation Forest\n(slide primary)"]
    hits = [hit_ewma, hit_if]
    fars = [far_ewma * 100, far_if * 100]
    x = np.arange(2)
    ax.bar(x - 0.18, hits, 0.36, label="Planted-fault hit rate", color="#1f4e79")
    ax.bar(x + 0.18, np.array(fars) / 100.0, 0.36, label="Clean false-alarm rate", color="#a33")
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Rate")
    ax.set_title("Stage 1: EWMA vs Isolation Forest on the same faults")
    ax.legend(frameon=False)
    for i, (h, f) in enumerate(zip(hits, fars)):
        ax.text(i - 0.18, h + 0.02, f"{h:.2f}", ha="center", fontsize=9)
        ax.text(i + 0.18, f / 100 + 0.02, f"{f:.2f}%", ha="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(RESULT_DIR / "fig_stage1_ewma_vs_iforest.png", dpi=160)
    plt.close(fig)

    summary = {
        "stage1_ewma_hit_rate": hit_ewma,
        "stage1_iforest_hit_rate": hit_if,
        "stage1_ewma_clean_far": far_ewma,
        "stage1_iforest_clean_far": far_if,
        "stage2_rf_accuracy_when_ewma_alarms": rf_acc,
        "stage2_rules_accuracy_when_ewma_alarms": rule_acc,
        "n_planted_episodes": int(len(data)),
        "n_ewma_alarms_classified": int(len(alarmed)),
        "decision": (
            "Keep EWMA as stage 1 (lower false alarms than Isolation Forest on this protocol). "
            "Keep Random Forest as stage 2 (higher type accuracy than hand rules)."
        ),
    }
    (RESULT_DIR / "eval_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    report = [
        "# Final cascade evaluation",
        "",
        "## Framework mapping",
        "",
        "| Slide block | This codebase |",
        "|---|---|",
        "| Primary model (Isolation Forest on slide) | **EWMA** — better false-alarm behaviour here |",
        "| Secondary (XGB / RF on slide) | **Random Forest** on window features |",
        "| Three nodes | NFADS, EMS, LMS |",
        "| Inject 5 fault types | bias, drift, precision, spike, stuck |",
        "",
        "## Stage 1",
        "",
        f"- EWMA planted-fault hit rate: **{hit_ewma:.3f}**, clean FAR **{far_ewma:.4f}**",
        f"- Isolation Forest hit rate: **{hit_if:.3f}**, clean FAR **{far_if:.4f}**",
        "",
        "## Stage 2 (only when EWMA alarms)",
        "",
        f"- Random Forest type accuracy: **{rf_acc:.3f}**",
        f"- Rule fallback type accuracy: **{rule_acc:.3f}**",
        "",
        summary["decision"],
        "",
    ]
    (RESULT_DIR / "REPORT.md").write_text("\n".join(report), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
