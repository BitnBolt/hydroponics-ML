"""Load NFADS / EMS / LMS exports into cascade-ready frames."""

from __future__ import annotations

import pandas as pd

from cascade.config import NODES
from cascade.preprocess import (
    prepare_frame,
    validity_ems,
    validity_lms,
    validity_nfads,
)


def load_node(name: str) -> pd.DataFrame:
    spec = NODES[name]
    cols = [spec["time"], *spec["channels"]]
    df = pd.read_csv(spec["file"], usecols=cols, low_memory=False)
    df[spec["time"]] = pd.to_datetime(df[spec["time"]], format="mixed", utc=True, errors="coerce")
    for c in spec["channels"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=[spec["time"], *spec["channels"]]).sort_values(spec["time"])
    ch = spec["channels"]
    if name == "NFADS":
        valid = validity_nfads(df[ch[0]].to_numpy(), df[ch[1]].to_numpy())
    elif name == "EMS":
        valid = validity_ems(df[ch[0]].to_numpy(), df[ch[1]].to_numpy(), df[ch[2]].to_numpy())
    elif name == "LMS":
        valid = validity_lms(df[ch[0]].to_numpy(), df[ch[1]].to_numpy(), df[ch[2]].to_numpy())
    else:
        raise KeyError(name)
    return prepare_frame(df, ch, spec["time"], valid)


def longest_stretches(df: pd.DataFrame, k: int = 4, min_rows: int = 600) -> list[pd.DataFrame]:
    runs = [g for _, g in df.groupby("stretch", sort=False) if len(g) >= min_rows]
    runs.sort(key=len, reverse=True)
    return runs[:k]
