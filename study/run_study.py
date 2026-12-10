"""Compare online TinyML anomaly detectors on hydroponics streams.

The selection rule is fixed in `choose_winner` and is applied only after every
model has been scored. Fault magnitudes match the project's existing injection
(15% bias, drift to 20% of the normal mean, noise at 0.25 standard deviations,
spikes at 5 standard deviations on 1/50 of the samples, and a frozen reading).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from online_detectors import Combo, clone, combo_alarm, make_systems, step

ROOT = Path(__file__).resolve().parents[1]
DATA_PUBLIC = ROOT / "data" / "public"
DATA_OWN = ROOT / "data" / "own"
OUT = ROOT / "results"
FAULTS = (
    "bias_up",
    "bias_down",
    "drift_up",
    "drift_down",
    "precision",
    "spike",
    "stuck",
)
FAULT_LEN = 40
N_ONSETS = 8
GAP_S = 600
MIN_RUN = 600
MAX_RUNS = 4


def _longest_runs(frame: pd.DataFrame) -> list[pd.DataFrame]:
    """Split on gaps longer than 10 minutes and keep the longest stretches."""
    dt = frame["createdAt"].diff().dt.total_seconds().fillna(0)
    block = (dt > GAP_S).cumsum()
    runs = [g for _, g in frame.groupby(block, sort=False) if len(g) >= MIN_RUN]
    runs.sort(key=len, reverse=True)
    return runs[:MAX_RUNS]


def _piece(run: pd.DataFrame, columns: list[str]) -> dict:
    dt = run["createdAt"].diff().dt.total_seconds()
    return {
        "X": run[columns].to_numpy(np.float32),
        "median_dt_s": float(dt.median()),
        "start": str(run["createdAt"].iloc[0]),
        "end": str(run["createdAt"].iloc[-1]),
    }


def load_own_nodes() -> list[dict]:
    """BitnBolt nutrient and climate logs. Dead and derived channels stay out."""
    nf = pd.read_csv(
        DATA_OWN / "test.nfads.csv",
        usecols=["ec", "ph", "waterTemp", "createdAt"],
        low_memory=False,
    )
    nf["createdAt"] = pd.to_datetime(nf["createdAt"], utc=True, errors="coerce")
    nf["ec"] = pd.to_numeric(nf["ec"], errors="coerce")
    nf["ph"] = pd.to_numeric(nf["ph"], errors="coerce")
    nf["waterTemp"] = pd.to_numeric(nf["waterTemp"], errors="coerce")
    ph_nonzero = int((nf["ph"].fillna(0) != 0).sum())
    nf = nf.dropna(subset=["createdAt", "ec", "waterTemp"]).sort_values("createdAt")
    # -127 is the disconnected DS18B20 reading. Negative EC is not a concentration.
    nf = nf[(nf["ec"] >= 0) & (nf["ec"] < 20000) & (nf["waterTemp"] > -5) & (nf["waterTemp"] < 60)]
    nf_runs = _longest_runs(nf)
    nf_channels = ["ec", "waterTemp"]

    em = pd.read_csv(
        DATA_OWN / "test.ems.csv",
        usecols=["dht22Temp", "dht22Moisture", "oxygen", "pressure", "carbonDioxide", "createdAt"],
        low_memory=False,
    )
    em["createdAt"] = pd.to_datetime(em["createdAt"], utc=True, errors="coerce")
    for col in ("dht22Temp", "dht22Moisture", "oxygen", "pressure", "carbonDioxide"):
        em[col] = pd.to_numeric(em[col], errors="coerce")
    em = em.dropna(subset=["createdAt"]).sort_values("createdAt")
    co2_n = int(em["carbonDioxide"].notna().sum())
    ox = em["oxygen"].dropna()
    ox_zero = float((ox == 0).mean()) if len(ox) else 1.0
    em = em.dropna(subset=["dht22Temp", "dht22Moisture", "pressure"])
    em = em[(em["dht22Temp"] > 0) & (em["dht22Temp"] < 60)]
    em = em[(em["dht22Moisture"] >= 0) & (em["dht22Moisture"] <= 100)]
    em = em[(em["pressure"] > 1000) & (em["pressure"] < 150000)]
    em_runs = _longest_runs(em)
    em_channels = ["dht22Temp", "dht22Moisture", "pressure"]

    nodes = []
    if nf_runs:
        pieces = [_piece(r, nf_channels) for r in nf_runs]
        nodes.append(
            {
                "name": "bitnbolt_nfads",
                "role": (
                    "BitnBolt nutrient node, longest continuous stretches of the existing export. "
                    f"TDS is left out because it is calculated from EC. pH is left out "
                    f"({ph_nonzero} non-zero sample). "
                    "waterFlow and the pump flags are left out. Rows with water temperature at -127 "
                    "or a negative EC are left out."
                ),
                "citation": "test.nfads.csv from hydroponics.bitnbolt.in.",
                "channels": nf_channels,
                "pieces": pieces,
            }
        )
    if em_runs:
        pieces = [_piece(r, em_channels) for r in em_runs]
        nodes.append(
            {
                "name": "bitnbolt_ems",
                "role": (
                    "BitnBolt climate node, longest continuous stretches of the existing export. "
                    f"Carbon dioxide is left out ({co2_n} samples). Oxygen is left out "
                    f"({ox_zero:.0%} of its readings are 0). Fan and pump flags are left out."
                ),
                "citation": "test.ems.csv from hydroponics.bitnbolt.in.",
                "channels": em_channels,
                "pieces": pieces,
            }
        )
    return nodes


def load_streams() -> list[dict]:
    pond = pd.read_csv(DATA_PUBLIC / "pond_iot_2023.csv")
    pond["created_date"] = pd.to_datetime(pond["created_date"], format="mixed")
    pond = pond.sort_values("created_date")
    pond_x = pond[["water_pH", "TDS", "water_temp"]].apply(pd.to_numeric, errors="coerce")
    pond_x = pond_x.replace([np.inf, -np.inf], np.nan).dropna().to_numpy(np.float32)

    lettuce = pd.read_excel(DATA_PUBLIC / "lettuce_tds.xlsx")
    lettuce = lettuce.sort_values("Datetime")
    let_x = lettuce[["TDS"]].apply(pd.to_numeric, errors="coerce").dropna().to_numpy(np.float32)

    lms = pd.read_csv(DATA_OWN / "test.lms.csv")
    lms["createdAt"] = pd.to_datetime(lms["createdAt"], utc=True)
    lms = lms.sort_values("createdAt")
    lms_x = lms[["bh1750", "ldr", "tsl2591"]].apply(pd.to_numeric, errors="coerce")
    lms_x = lms_x.replace([np.inf, -np.inf], np.nan).dropna().to_numpy(np.float32)

    return [
        {
            "name": "pond_ph_tds_temp",
            "role": "Public aquaponic NFT pond. Independent pH, TDS, and water temperature.",
            "citation": "Siswanto et al., Mendeley Data, doi:10.17632/yd36bx6f8f.2, file pond_iot_2023.csv (filtered normal-operation table).",
            "channels": ["water_pH", "TDS", "water_temp"],
            "X": pond_x,
        },
        {
            "name": "lettuce_tds",
            "role": "Public hydroponic lettuce nutrient series, one TDS channel, ESP32.",
            "citation": "Lena, Mendeley Data, doi:10.17632/kjkpy2zv7m.1.",
            "channels": ["TDS"],
            "X": let_x,
        },
        {
            "name": "bitnbolt_lms",
            "role": "BitnBolt light node. Own log. No nutrient channels in this file.",
            "citation": "test.lms.csv recorded by the LMS node.",
            "channels": ["bh1750", "ldr", "tsl2591"],
            "X": lms_x,
        },
    ] + load_own_nodes()


def stream_matrices(stream: dict) -> list[dict]:
    """One matrix per continuous stretch. A single series is a stretch of one."""
    if "pieces" in stream:
        out = []
        for i, piece in enumerate(stream["pieces"], start=1):
            out.append(
                {
                    "name": stream["name"],
                    "stretch": f"{stream['name']}_{i}",
                    "channels": stream["channels"],
                    "X": piece["X"],
                    "median_dt_s": piece["median_dt_s"],
                }
            )
        return out
    return [
        {
            "name": stream["name"],
            "stretch": stream["name"],
            "channels": stream["channels"],
            "X": stream["X"],
            "median_dt_s": float("nan"),
        }
    ]


def inject_episode(window: np.ndarray, channel: int, kind: str, rng: np.random.Generator, mean: float, std: float):
    """Corrupt a short episode. Drift reaches its full size inside this episode."""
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


def run_alarms(det, x: np.ndarray) -> np.ndarray:
    alarms = np.zeros(len(x), dtype=bool)
    if isinstance(det, Combo):
        for i in range(len(x)):
            alarms[i] = combo_alarm(det, x[i])
    else:
        for i in range(len(x)):
            alarms[i] = step(det, x[i])
    return alarms


def event_hit(alarms: np.ndarray, fault_idx: np.ndarray, kind: str) -> tuple[int, float]:
    if kind == "spike":
        # A hit is an alarm on the spiked sample or one of the next two samples.
        hit_at = []
        for j in fault_idx:
            window = alarms[j : min(len(alarms), j + 3)]
            if window.any():
                hit_at.append(j + int(np.argmax(window)))
        if not hit_at:
            return 0, np.nan
        first = min(hit_at)
        return 1, float(first - int(fault_idx.min()))
    region = alarms[int(fault_idx[0]) :]
    if not region.any():
        return 0, np.nan
    return 1, float(int(np.argmax(region)))


def self_check() -> None:
    rng = np.random.default_rng(0)
    x = (7.0 + rng.normal(0.0, 0.02, 800)).astype(np.float32).reshape(-1, 1)
    y = x.copy()
    y[500:] = y[500:] + np.float32(1.5)
    from online_detectors import ZScore

    det = ZScore(1)
    alarms = run_alarms(det, y)
    if not alarms[500:530].any():
        raise RuntimeError("self-check failed: z-score missed a large bias")


def stream_snapshots(det, x: np.ndarray, onsets: list[int]):
    alarms = np.zeros(len(x), dtype=bool)
    wanted = set(onsets)
    snaps = {}
    for i in range(len(x)):
        if i in wanted:
            snaps[i] = clone(det)
        alarms[i] = step(det, x[i]) if not isinstance(det, Combo) else combo_alarm(det, x[i])
    return alarms, snaps


def evaluate_stream(stream: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    x = stream["X"]
    dim = x.shape[1]
    split = len(x) // 2
    warmup = x[:split]
    test = x[split:]
    base_mean = warmup.mean(axis=0)
    base_std = warmup.std(axis=0)
    span = len(test) - FAULT_LEN - 1
    onsets = [int(v) for v in np.linspace(max(8, FAULT_LEN), span, N_ONSETS)]
    systems = make_systems(dim)
    print(f"  warmup {len(warmup)}  test {len(test)}  onsets {onsets}", flush=True)

    trained = []
    for det in systems:
        print(f"    fit {det.name}", flush=True)
        run_alarms(det, warmup)
        trained.append(det)

    far_rows = []
    hit_rows = []
    for det in trained:
        print(f"    test {det.name}", flush=True)
        alarms, snaps = stream_snapshots(clone(det), test, onsets)
        far_rows.append(
            {
                "dataset": stream["name"],
                "stretch": stream.get("stretch", stream["name"]),
                "model": det.name,
                "clean_far": float(alarms.mean()),
                "clean_alarms": int(alarms.sum()),
                "test_n": int(len(test)),
                "state_bytes": int(det.nbytes()),
            }
        )
        for onset in onsets:
            clean_hit = int(alarms[onset : onset + FAULT_LEN].any())
            for channel, cname in enumerate(stream["channels"]):
                for kind in FAULTS:
                    rng = np.random.default_rng(42 + onset + channel * 17 + FAULTS.index(kind))
                    episode, idx = inject_episode(
                        test[onset : onset + FAULT_LEN],
                        channel,
                        kind,
                        rng,
                        float(base_mean[channel]),
                        float(base_std[channel]),
                    )
                    fal = run_alarms(clone(snaps[onset]), episode)
                    hit, delay = event_hit(fal, idx, kind)
                    hit_rows.append(
                        {
                            "dataset": stream["name"],
                            "model": det.name,
                            "channel": cname,
                            "fault": kind,
                            "onset": onset,
                            "hit": hit,
                            "clean_window": clean_hit,
                            "delay_samples": delay,
                            "state_bytes": int(det.nbytes()),
                        }
                    )
    return pd.DataFrame(far_rows), pd.DataFrame(hit_rows)


def choose_winner(far: pd.DataFrame, hits: pd.DataFrame) -> dict:
    """Locked rule. Do not retune after looking at a favourite model.

    A hit inside a long record is not enough: the same window on the clean
    stream often alarms by chance. Skill is the episode hit rate minus the
    rate of alarms in those same windows with no fault injected.

    1. Average each model with equal weight per dataset.
    2. Eligible if mean clean false-alarm rate <= 2% and skill > 0.
    3. Winner maximises skill, then recall, then minimises false alarms, delay, and bytes.
    4. If nobody is under 2% false alarms, maximise skill - 10 * false-alarm rate.
    """
    grouped = hits.groupby(["model", "dataset"])
    recall = grouped["hit"].mean().groupby("model").mean()
    chance = grouped["clean_window"].mean().groupby("model").mean()
    skill = recall - chance
    delay = (
        hits.dropna(subset=["delay_samples"])
        .groupby(["model", "dataset"])["delay_samples"]
        .median()
        .groupby("model")
        .mean()
    )
    # Several stretches of one node share a dataset name. Average those first
    # so the node counts once. One row per dataset leaves the average unchanged.
    rate = far.groupby(["model", "dataset"])["clean_far"].mean().groupby("model").mean()
    nbytes = far.groupby("model")["state_bytes"].max()
    table = pd.DataFrame(
        {
            "recall": recall,
            "chance_window": chance,
            "skill": skill,
            "median_delay": delay,
            "clean_far": rate,
            "state_bytes": nbytes,
        }
    ).reset_index()
    eligible = table[(table["clean_far"] <= 0.02) & (table["skill"] > 0)].copy()
    if len(eligible):
        pool = eligible.sort_values(
            by=["skill", "recall", "clean_far", "median_delay", "state_bytes"],
            ascending=[False, False, True, True, True],
        )
        rule = "eligible: clean false-alarm rate <= 0.02 and skill > 0, then highest skill"
    else:
        table["fallback"] = table["skill"] - 10.0 * table["clean_far"]
        pool = table.sort_values(["fallback", "state_bytes"], ascending=[False, True])
        rule = "no model stayed under 0.02 false alarms; fallback is skill - 10 * false-alarm rate"
    winner = pool.iloc[0].to_dict()
    winner["rule"] = rule
    return table.sort_values("skill", ascending=False), winner


def plot_summary(table: pd.DataFrame, winner_name: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    ax.scatter(table["clean_far"], table["skill"], s=40, c="#1f4e79")
    for _, row in table.iterrows():
        ax.annotate(row["model"], (row["clean_far"], row["skill"]), fontsize=8, xytext=(4, 4), textcoords="offset points")
    ax.axvline(0.02, color="#a33", ls="--", lw=1, label="2% false-alarm limit")
    ax.set_xlabel("Mean clean false-alarm rate")
    ax.set_ylabel("Skill (episode hit rate minus chance)")
    ax.set_title(f"Online detectors (winner: {winner_name})")
    ax.set_ylim(-0.2, 1.05)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def write_paper(streams, far, hits, table, winner) -> str:
    by_fault = (
        hits.groupby(["model", "fault"])["hit"].mean().unstack("fault").reindex(columns=list(FAULTS))
    )
    by_data = hits.groupby(["dataset", "model"])["hit"].mean().unstack("model")
    lines = []
    lines.append("# Online TinyML anomaly detection for a hydroponic sensor node")
    lines.append("")
    lines.append("## Claim")
    lines.append("")
    lines.append(
        "The result of this study is which online detector, alone or as a small group, "
        "should run on an ESP32 for these hydroponic streams. The detector keeps a running "
        "reference and raises an alarm when the score exceeds the second-largest score in "
        "a ring of the last 256 scores. The reference is updated on every sample. Stopping "
        "the update at the first alarm latches the detector when the crop or the room "
        "drifts. Fault samples are not used as labelled training rows."
    )
    lines.append("")
    lines.append("## What was available")
    lines.append("")
    lines.append(
        "The nutrient and climate exports are included as continuous stretches: a gap longer than "
        "10 minutes starts a new stretch, and only the longest stretches with at least 600 rows "
        "are scored. TDS is not a second nutrient sensor on this node. pH, water flow, carbon dioxide, "
        "and oxygen are left out because those channels are stuck or almost empty in the export. "
        "Pump, fan, and valve flags are left out. The SmartHydroKit archive "
        "(doi:10.17632/wwrd59md8n.1) contains manuscript figures and no sensor table, so it was not used. "
        "pH and TDS on the public pond file are separate instruments. That is different from the "
        "BitnBolt nutrient node, where TDS is computed from the EC probe."
    )
    lines.append("")
    for s in streams:
        if "pieces" in s:
            rows = sum(len(p["X"]) for p in s["pieces"])
            dts = [p["median_dt_s"] for p in s["pieces"]]
            med = float(np.median(dts))
            lines.append(
                f"- **{s['name']}** ({rows} rows across {len(s['pieces'])} stretches, "
                f"median spacing {med:.1f} s, channels {', '.join(s['channels'])}). {s['role']} {s['citation']}"
            )
        else:
            lines.append(
                f"- **{s['name']}** ({len(s['X'])} rows, channels {', '.join(s['channels'])}). {s['role']} {s['citation']}"
            )
    lines.append("")
    lines.append("## Detectors")
    lines.append("")
    lines.append(
        "Single models: per-channel z-score (Welford), EWMA (alpha 0.05), CUSUM (allowance 0.5), "
        "full-covariance Mahalanobis, a stuck-run counter, and half-space trees "
        "(8 trees, height 5, window 128; Tan, Ting and Liu, 2011). "
        "Groups: OR of z-score and CUSUM; OR of z-score, CUSUM and stuck; OR of CUSUM and Mahalanobis; "
        "OR of z-score, CUSUM, stuck and Mahalanobis; and a 2-of-3 vote of z-score, CUSUM and Mahalanobis. "
        "State size includes the 256-score ring (1 KB per member)."
    )
    lines.append("")
    lines.append("## How a fault was scored")
    lines.append("")
    lines.append(
        "The first half of each stream is normal warm-up. On the second half, eight short episodes "
        "of 40 samples are corrupted, one channel at a time. Spreading a fault across the rest of a "
        "long record made chance alarms look like detections, so the drift now reaches its full size "
        "inside the 40-sample episode. Magnitudes follow the existing project injection: bias ±15% of "
        "the warm-up mean, drift out to 20% of that mean, extra noise of 0.25 standard deviations, "
        "two spikes of 5 standard deviations, and a reading frozen at the first sample of the episode. "
        "A persistent fault counts as detected if any sample in the episode alarms. A spike counts if "
        "the spiked sample or the next two samples alarm. Skill subtracts the fraction of those same "
        "windows that already alarm when no fault is injected. Clean false alarms are the alarm rate "
        "on the unmodified second half."
    )
    lines.append("")
    lines.append("## Selection rule")
    lines.append("")
    lines.append(winner["rule"] + ".")
    lines.append(
        " Ties then prefer a higher episode hit rate, a lower false-alarm rate, a shorter delay, and a smaller state."
    )
    lines.append("")
    lines.append("## Results")
    lines.append("")
    lines.append("| Model | Skill | Episode hit rate | Chance windows | Median delay (samples) | Clean false-alarm rate | State (bytes) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for _, row in table.sort_values("skill", ascending=False).iterrows():
        delay = row["median_delay"]
        delay_s = "—" if pd.isna(delay) else f"{delay:.1f}"
        lines.append(
            f"| {row['model']} | {row['skill']:.3f} | {row['recall']:.3f} | {row['chance_window']:.3f} | {delay_s} | {row['clean_far']:.4f} | {int(row['state_bytes'])} |"
        )
    lines.append("")
    lines.append(
        f"**Selected for the ESP32 port:** `{winner['model']}` "
        f"(skill {float(winner['skill']):.3f}, episode hit rate {float(winner['recall']):.3f}, "
        f"chance windows {float(winner['chance_window']):.3f}, "
        f"clean false-alarm rate {float(winner['clean_far']):.4f}, "
        f"median delay {float(winner['median_delay']):.1f} samples, state {int(winner['state_bytes'])} bytes)."
    )
    lines.append("")
    if float(winner["skill"]) < 0.5:
        lines.append(
            "This skill is below one half. The port is still the best candidate "
            "under the rule above, and it should not be described as a solved detector."
        )
        lines.append("")
    lines.append("### Recall by fault type")
    lines.append("")
    header = "| Model | " + " | ".join(FAULTS) + " |"
    sep = "|---|" + "|".join(["---:"] * len(FAULTS)) + "|"
    lines.append(header)
    lines.append(sep)
    for model, row in by_fault.iterrows():
        cells = " | ".join(f"{row[f]:.2f}" for f in FAULTS)
        lines.append(f"| {model} | {cells} |")
    lines.append("")
    lines.append("### Recall by dataset")
    lines.append("")
    datasets = list(by_data.index)
    lines.append("| Model | " + " | ".join(datasets) + " |")
    lines.append("|---|" + "|".join(["---:"] * len(datasets)) + "|")
    for model in by_data.columns:
        cells = " | ".join(f"{by_data.loc[ds, model]:.2f}" for ds in datasets)
        lines.append(f"| {model} | {cells} |")
    lines.append("")
    lines.append("## What this does not show")
    lines.append("")
    lines.append(
        "The faults are still injected. The export has no labelled incident, so a hit is not a confirmed "
        "farm event. Multi-day gaps are not crossed, because a gap of days would look like a sudden change. "
        "The dead pH channel, the derived TDS value, the empty carbon-dioxide channel, and oxygen "
        "(mostly stuck at 0) are not in the scored channels. The pond file was published already "
        "restricted to a normal operating band. The ESP32 sources implement the same recurrences in "
        "float32; the board itself was not flashed. Half-space trees are in the comparison. They are "
        "included in the C port only if they are the selected winner."
    )
    lines.append("")
    return "\n".join(lines)


def write_winner_header(model: str) -> None:
    """Point the firmware at the selected detector. Flags are z, cusum, stuck, mahalanobis, vote2."""
    flags = {
        "zscore": (1, 0, 0, 0, 0),
        "cusum": (0, 1, 0, 0, 0),
        "stuck": (0, 0, 1, 0, 0),
        "mahalanobis": (0, 0, 0, 1, 0),
        "or_z_cusum": (1, 1, 0, 0, 0),
        "or_z_cusum_stuck": (1, 1, 1, 0, 0),
        "or_cusum_mahalanobis": (0, 1, 0, 1, 0),
        "or_z_cusum_stuck_maha": (1, 1, 1, 1, 0),
        "vote2_z_cusum_maha": (1, 1, 0, 1, 1),
    }
    path = ROOT / "firmware" / "hydro_node" / "winner.h"
    if model == "ewma":
        path.write_text(
            "\n".join(
                [
                    "#ifndef HYDRO_WINNER_H",
                    "#define HYDRO_WINNER_H",
                    "/* Generated by run_study.py. Do not edit by hand. */",
                    '#define HYDRO_WINNER_NAME "ewma"',
                    "#define HYDRO_WINNER_IN_C 1",
                    "#define HYDRO_SINGLE_EWMA 1",
                    "#define HYDRO_USE_Z 0",
                    "#define HYDRO_USE_CUSUM 0",
                    "#define HYDRO_USE_STUCK 0",
                    "#define HYDRO_USE_MAHA 0",
                    "#define HYDRO_VOTE2 0",
                    "#endif",
                    "",
                ]
            ),
            encoding="utf-8",
        )
        return
    if model not in flags:
        path.write_text(
            "\n".join(
                [
                    "#ifndef HYDRO_WINNER_H",
                    "#define HYDRO_WINNER_H",
                    f"/* {model} is not a combo of the C detectors. See paper_results.md. */",
                    "#define HYDRO_WINNER_NAME \"" + model + "\"",
                    "#define HYDRO_WINNER_IN_C 0",
                    "#endif",
                    "",
                ]
            ),
            encoding="utf-8",
        )
        return
    use_z, use_c, use_s, use_m, vote2 = flags[model]
    path.write_text(
        "\n".join(
            [
                "#ifndef HYDRO_WINNER_H",
                "#define HYDRO_WINNER_H",
                "/* Generated by run_study.py. Do not edit by hand. */",
                f'#define HYDRO_WINNER_NAME "{model}"',
                "#define HYDRO_WINNER_IN_C 1",
                "#define HYDRO_SINGLE_EWMA 0",
                f"#define HYDRO_USE_Z {use_z}",
                f"#define HYDRO_USE_CUSUM {use_c}",
                f"#define HYDRO_USE_STUCK {use_s}",
                f"#define HYDRO_USE_MAHA {use_m}",
                f"#define HYDRO_VOTE2 {vote2}",
                "#endif",
                "",
            ]
        ),
        encoding="utf-8",
    )


def main() -> None:
    self_check()
    OUT.mkdir(parents=True, exist_ok=True)
    far_parts = []
    hit_parts = []
    streams = load_streams()
    used = []
    for stream in streams:
        stretches = stream_matrices(stream)
        print(stream["name"], [s["X"].shape for s in stretches], flush=True)
        ran = False
        for stretch in stretches:
            if len(stretch["X"]) < 600:
                print("  skipped, fewer than 600 rows", stretch["stretch"], flush=True)
                continue
            far, hits = evaluate_stream(stretch)
            far_parts.append(far)
            hit_parts.append(hits)
            ran = True
        if ran:
            used.append(stream)
    far = pd.concat(far_parts, ignore_index=True)
    hits = pd.concat(hit_parts, ignore_index=True)
    table, winner = choose_winner(far, hits)
    far.to_csv(OUT / "clean_false_alarms.csv", index=False)
    hits.to_csv(OUT / "fault_hits.csv", index=False)
    table.to_csv(OUT / "model_summary.csv", index=False)
    (OUT / "winner.json").write_text(json.dumps(winner, indent=2), encoding="utf-8")
    write_winner_header(str(winner["model"]))
    plot_summary(table, winner["model"], OUT / "fig_recall_far.png")
    paper = write_paper(used, far, hits, table, winner)
    (OUT / "paper_results.md").write_text(paper, encoding="utf-8")
    print(table.to_string(index=False), flush=True)
    print("WINNER", winner["model"], winner["rule"], flush=True)


if __name__ == "__main__":
    main()
