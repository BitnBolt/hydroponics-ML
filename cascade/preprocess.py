"""Edge pre-processing: validity masks, median filter, stretch splits."""

from __future__ import annotations

import numpy as np
import pandas as pd

from cascade.config import GAP_S


def median_filter(x: np.ndarray, k: int = 3) -> np.ndarray:
    """Odd-length median filter along time (axis 0)."""
    if k < 3 or k % 2 == 0 or len(x) < k:
        return x.astype(np.float32, copy=True)
    pad = k // 2
    out = np.empty_like(x, dtype=np.float32)
    for j in range(x.shape[1]):
        col = x[:, j].astype(np.float64)
        padded = np.pad(col, (pad, pad), mode="edge")
        for i in range(len(col)):
            out[i, j] = np.median(padded[i : i + k])
    return out


def validity_nfads(ec: np.ndarray, water_temp: np.ndarray) -> np.ndarray:
    return (
        (ec >= 0)
        & (ec < 20000)
        & (water_temp > -5)
        & (water_temp < 60)
        & np.isfinite(ec)
        & np.isfinite(water_temp)
    )


def validity_ems(temp: np.ndarray, rh: np.ndarray, pressure: np.ndarray) -> np.ndarray:
    return (
        (temp > 0)
        & (temp < 60)
        & (rh >= 0)
        & (rh <= 100)
        & (pressure > 1000)
        & (pressure < 150000)
        & np.isfinite(temp)
        & np.isfinite(rh)
        & np.isfinite(pressure)
    )


def validity_lms(bh: np.ndarray, ldr: np.ndarray, tsl: np.ndarray) -> np.ndarray:
    # 2147483647 is a stuck full-scale TSL2591 reading.
    return (
        (bh >= 0)
        & (bh < 1_000_000)
        & (ldr >= 0)
        & (ldr < 1_000_000)
        & (tsl >= 0)
        & (tsl < 1_000_000)
        & np.isfinite(bh)
        & np.isfinite(ldr)
        & np.isfinite(tsl)
    )


def split_stretches(times: pd.Series, gap_s: float = GAP_S) -> np.ndarray:
    dt = times.diff().dt.total_seconds().fillna(0)
    return (dt > gap_s).cumsum().to_numpy()


def prepare_frame(
    df: pd.DataFrame,
    channels: list[str],
    time_col: str,
    valid: np.ndarray,
    median_k: int = 3,
) -> pd.DataFrame:
    out = df[[time_col, *channels]].copy()
    out = out.sort_values(time_col).reset_index(drop=True)
    x = out[channels].to_numpy(np.float32)
    x = median_filter(x, k=median_k)
    for i, c in enumerate(channels):
        out[c] = x[:, i]
    out["valid"] = valid.astype(bool)
    out["stretch"] = split_stretches(out[time_col])
    return out
