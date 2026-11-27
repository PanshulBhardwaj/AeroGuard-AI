"""Pure analytics helpers for the dashboard (numpy/pandas only, no Streamlit, no model runtime).

Everything here is deterministic and unit-tested. Nothing is invented: every number is computed
from telemetry or from a model callable supplied by the caller.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

HEALTHY, DEGRADING, ATTENTION = "healthy", "degrading", "attention"
STATUS_LABEL = {HEALTHY: "Healthy", DEGRADING: "Degrading", ATTENTION: "Needs attention"}

# Public C-MAPSS documentation names for the sensor channels.
SENSOR_INFO = {
    "s_1": ("T2", "Fan inlet temperature", "temperature"),
    "s_2": ("T24", "LPC outlet temperature", "temperature"),
    "s_3": ("T30", "HPC outlet temperature", "temperature"),
    "s_4": ("T50", "LPT outlet temperature", "temperature"),
    "s_5": ("P2", "Fan inlet pressure", "pressure"),
    "s_6": ("P15", "Bypass-duct pressure", "pressure"),
    "s_7": ("P30", "HPC outlet pressure", "pressure"),
    "s_8": ("Nf", "Physical fan speed", "speed"),
    "s_9": ("Nc", "Physical core speed", "speed"),
    "s_10": ("epr", "Engine pressure ratio", "other"),
    "s_11": ("Ps30", "HPC outlet static pressure", "pressure"),
    "s_12": ("phi", "Fuel flow / Ps30 ratio", "other"),
    "s_13": ("NRf", "Corrected fan speed", "speed"),
    "s_14": ("NRc", "Corrected core speed", "speed"),
    "s_15": ("BPR", "Bypass ratio", "other"),
    "s_16": ("farB", "Burner fuel-air ratio", "other"),
    "s_17": ("htBleed", "Bleed enthalpy", "other"),
    "s_18": ("Nf_dmd", "Demanded fan speed", "speed"),
    "s_19": ("PCNfR_dmd", "Demanded corrected fan speed", "speed"),
    "s_20": ("W31", "HPT coolant bleed", "other"),
    "s_21": ("W32", "LPT coolant bleed", "other"),
    "op_setting_1": ("Altitude", "Operating setting 1", "operating"),
    "op_setting_2": ("Mach", "Operating setting 2", "operating"),
    "op_setting_3": ("TRA", "Operating setting 3 (throttle)", "operating"),
}
GROUPS = ["temperature", "pressure", "speed", "operating", "other"]


def sensor_short(col: str) -> str:
    return SENSOR_INFO.get(col, (col,))[0]


def sensor_long(col: str) -> str:
    info = SENSOR_INFO.get(col)
    return f"{info[0]} · {info[1]}" if info else col


def sensors_in_group(group: str, available: list[str]) -> list[str]:
    return [c for c in available if SENSOR_INFO.get(c, ("", "", "other"))[2] == group]


# ----------------------------------------------------------------------------- health status
def validate_thresholds(healthy_min: float, attention_max: float) -> None:
    if not attention_max < healthy_min:
        raise ValueError("config health: attention_max_rul must be smaller than healthy_min_rul")


def classify_rul(rul: float, healthy_min: float, attention_max: float) -> str:
    validate_thresholds(healthy_min, attention_max)
    if rul >= healthy_min:
        return HEALTHY
    if rul < attention_max:
        return ATTENTION
    return DEGRADING


def health_index(rul: float, rul_cap: float) -> float:
    """Predicted RUL as a share of the RUL ceiling the model was trained with (0-100)."""
    return float(np.clip(rul / rul_cap, 0.0, 1.0) * 100.0)


def status_counts(statuses) -> dict:
    s = pd.Series(list(statuses), dtype="object")
    return {k: int((s == k).sum()) for k in (HEALTHY, DEGRADING, ATTENTION)}


def overall_status(counts: dict) -> tuple[str, str]:
    """(label, severity). Driven by the counts only."""
    if counts.get(ATTENTION, 0) > 0:
        return "Attention required", ATTENTION
    if counts.get(DEGRADING, 0) > 0:
        return "Degradation observed", DEGRADING
    return "All engines nominal", HEALTHY


# ------------------------------------------------------------------- deviation (anomaly) view
def baseline_stats(norm_train: pd.DataFrame, cols: list[str], n_cycles: int) -> tuple[np.ndarray, np.ndarray]:
    """Per-channel mean/std of the first `n_cycles` of every engine (early life)."""
    early = norm_train[norm_train["cycle"] <= n_cycles]
    if early.empty:
        raise ValueError("no early-life rows to build a baseline from")
    mu = early[cols].to_numpy(float).mean(axis=0)
    sd = early[cols].to_numpy(float).std(axis=0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    return mu, sd


def deviation_z(frame: pd.DataFrame, cols: list[str], mu: np.ndarray, sd: np.ndarray,
                smoothing: int) -> pd.DataFrame:
    """Smoothed z-score of every channel vs the early-life baseline (one engine, oldest first)."""
    z = (frame[cols].to_numpy(float) - mu) / sd
    z = pd.DataFrame(z, columns=cols, index=frame.index)
    if smoothing > 1:
        z = z.rolling(smoothing, min_periods=1).mean()
    return z


def deviation_flags(z: pd.DataFrame, threshold: float, min_channels: int) -> pd.DataFrame:
    """Per cycle: score = max |z|, n_channels deviating, flag. A flag is NOT evidence of failure."""
    a = z.abs()
    n = (a >= threshold).sum(axis=1)
    return pd.DataFrame({"score": a.max(axis=1), "n_channels": n, "flag": n >= min_channels},
                        index=z.index)


def affected_channels(z_row: pd.Series, threshold: float, top: int = 5) -> list[tuple[str, float]]:
    s = z_row[z_row.abs() >= threshold].sort_values(key=lambda v: -v.abs())
    return [(str(k), float(v)) for k, v in s.head(top).items()]


# ------------------------------------------------------------------------ occlusion attribution
def occlusion_attribution(window: np.ndarray, predict_fn: Callable[[np.ndarray], float],
                          replacement: np.ndarray) -> tuple[float, np.ndarray]:
    """Occlusion sensitivity on one (T, F) window.

    Channel j is replaced over the whole window by its early-life value `replacement[j]` and the model
    is re-run: cost_j = pred(replaced) - pred(original) = cycles of RUL that channel currently costs
    (positive) or adds (negative). Needs no gradients, so it works on the INT8 TFLite model.
    Returns (original prediction, cost vector of length F).
    """
    base = float(predict_fn(window))
    cost = np.zeros(window.shape[1], dtype=float)
    for j in range(window.shape[1]):
        w = window.copy()
        w[:, j] = replacement[j]
        cost[j] = float(predict_fn(w)) - base
    return base, cost


def explanation_text(engine_id: int, cycle: int, rul: float, status: str, cost: pd.Series,
                     flagged: list[tuple[str, float]], z_threshold: float) -> list[str]:
    """Plain-language bullets generated ONLY from the numbers passed in."""
    out = [f"Engine {engine_id} at cycle {cycle}: the model estimates {rul:.0f} cycles of remaining "
           f"useful life ({STATUS_LABEL[status].lower()})."]
    pos = cost[cost > 0].sort_values(ascending=False).head(3)
    if len(pos):
        out.append("Channels lowering the estimate most, in cycles of RUL: " +
                   ", ".join(f"{sensor_short(k)} (−{v:.1f})" for k, v in pos.items()) + ".")
    else:
        out.append("No channel lowers the estimate relative to its early-life value.")
    neg = cost[cost < 0].sort_values().head(2)
    if len(neg):
        out.append("Channels raising the estimate: " +
                   ", ".join(f"{sensor_short(k)} (+{-v:.1f})" for k, v in neg.items()) + ".")
    if flagged:
        out.append("Largest deviations from early-life behaviour: " +
                   ", ".join(f"{sensor_short(k)} ({z:+.1f}σ)" for k, z in flagged) +
                   ". A deviation is not proof of a fault.")
    else:
        out.append(f"No channel deviates by {z_threshold:g}σ or more from early-life behaviour.")
    return out
