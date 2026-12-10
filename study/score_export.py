"""Score existing node exports with the selected EWMA.

No board is required. The chart is the same one `winner.h` selects. A gap
longer than 10 minutes starts a new chart, because a gap that long is a
power-off and the on-device memory would have been empty. Impossible
readings are marked as alarms and are not taught to the chart.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from online_detectors import EWMA, step

ROOT = Path(__file__).resolve().parents[1]
DATA_OWN = ROOT / "data" / "own"
OUT = ROOT / "results" / "scored"
GAP_S = 600


def score_rows(times: pd.Series, values: np.ndarray, valid: np.ndarray) -> pd.DataFrame:
    det = EWMA(values.shape[1])
    anomaly = np.zeros(len(values), dtype=np.int8)
    score = np.zeros(len(values), dtype=np.float32)
    reason = np.empty(len(values), dtype=object)
    stretch = np.zeros(len(values), dtype=np.int32)
    stretch_id = 1
    prev = None
    for i in range(len(values)):
        t = times.iloc[i]
        if prev is not None and (t - prev).total_seconds() > GAP_S:
            det = EWMA(values.shape[1])
            stretch_id += 1
        prev = t
        stretch[i] = stretch_id
        x = values[i]
        if not valid[i]:
            anomaly[i] = 1
            reason[i] = "bad_reading"
            continue
        can_alarm = det.ready() and det.ring.ready()
        if det.ready():
            score[i] = np.float32(det.score(x))
        alarm = step(det, x)
        anomaly[i] = int(alarm)
        if alarm:
            reason[i] = "chart"
        elif can_alarm:
            reason[i] = "clear"
        else:
            reason[i] = "warmup"
    return pd.DataFrame(
        {
            "anomaly": anomaly,
            "score": score,
            "reason": reason,
            "stretch": stretch,
        }
    )


def load_nfads(path: Path) -> pd.DataFrame:
    df = pd.read_csv(
        path,
        usecols=["createdAt", "ec", "waterTemp"],
        low_memory=False,
    )
    df["createdAt"] = pd.to_datetime(df["createdAt"], utc=True, errors="coerce")
    df["ec"] = pd.to_numeric(df["ec"], errors="coerce")
    df["waterTemp"] = pd.to_numeric(df["waterTemp"], errors="coerce")
    df = df.dropna(subset=["createdAt", "ec", "waterTemp"]).sort_values("createdAt")
    valid = (
        (df["ec"] >= 0)
        & (df["ec"] < 20000)
        & (df["waterTemp"] > -5)
        & (df["waterTemp"] < 60)
    ).to_numpy()
    scored = score_rows(df["createdAt"].reset_index(drop=True), df[["ec", "waterTemp"]].to_numpy(np.float32), valid)
    out = df.reset_index(drop=True)
    return pd.concat([out, scored], axis=1)


def load_ems(path: Path) -> pd.DataFrame:
    cols = ["createdAt", "dht22Temp", "dht22Moisture", "pressure"]
    df = pd.read_csv(path, usecols=cols, low_memory=False)
    df["createdAt"] = pd.to_datetime(df["createdAt"], utc=True, errors="coerce")
    for col in cols[1:]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["createdAt"]).sort_values("createdAt")
    present = df[cols[1:]].notna().all(axis=1)
    df = df.loc[present].reset_index(drop=True)
    valid = (
        (df["dht22Temp"] > 0)
        & (df["dht22Temp"] < 60)
        & (df["dht22Moisture"] >= 0)
        & (df["dht22Moisture"] <= 100)
        & (df["pressure"] > 1000)
        & (df["pressure"] < 150000)
    ).to_numpy()
    scored = score_rows(
        df["createdAt"],
        df[cols[1:]].to_numpy(np.float32),
        valid,
    )
    return pd.concat([df, scored], axis=1)


def summarize(name: str, df: pd.DataFrame) -> dict:
    chart = df["reason"] == "chart"
    bad = df["reason"] == "bad_reading"
    scored = df["reason"] != "bad_reading"
    return {
        "name": name,
        "rows": int(len(df)),
        "stretches": int(df["stretch"].nunique()),
        "warmup": int((df["reason"] == "warmup").sum()),
        "bad_reading": int(bad.sum()),
        "chart_alarms": int(chart.sum()),
        "chart_rate_on_scored": float(chart.sum() / max(int(scored.sum()), 1)),
        "start": str(df["createdAt"].iloc[0]),
        "end": str(df["createdAt"].iloc[-1]),
    }


def plot_daily(frames: list[tuple[str, pd.DataFrame]], path: Path) -> None:
    fig, axes = plt.subplots(len(frames), 1, figsize=(8.2, 3.2 * len(frames)), sharex=False)
    if len(frames) == 1:
        axes = [axes]
    for ax, (name, df) in zip(axes, frames):
        day = df["createdAt"].dt.floor("D")
        chart = df["reason"] == "chart"
        bad = df["reason"] == "bad_reading"
        daily = pd.DataFrame({"day": day, "chart": chart, "bad": bad}).groupby("day").sum()
        ax.bar(daily.index, daily["chart"], width=0.8, color="#1f4e79", label="chart alarm")
        ax.bar(daily.index, daily["bad"], width=0.8, bottom=daily["chart"], color="#a33", label="impossible reading")
        ax.set_ylabel("rows")
        ax.set_title(name)
        ax.legend(frameon=False)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Score node exports with the selected EWMA.")
    parser.add_argument("--nfads", type=Path, default=DATA_OWN / "test.nfads.csv")
    parser.add_argument("--ems", type=Path, default=DATA_OWN / "test.ems.csv")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    nfads = load_nfads(args.nfads)
    ems = load_ems(args.ems)
    nfads.to_csv(OUT / "nfads_ewma.csv", index=False)
    ems.to_csv(OUT / "ems_ewma.csv", index=False)
    plot_daily(
        [("Nutrient node (EC, water temperature)", nfads), ("Climate node (temperature, humidity, pressure)", ems)],
        OUT / "fig_export_alarms.png",
    )
    rows = [summarize("nfads", nfads), summarize("ems", ems)]
    pd.DataFrame(rows).to_csv(OUT / "summary.csv", index=False)
    for row in rows:
        print(row, flush=True)


if __name__ == "__main__":
    main()
