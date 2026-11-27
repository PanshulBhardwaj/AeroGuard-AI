"""Data access for the dashboard: config, cached models/telemetry, measured-result JSON files.

Reuses the existing project modules (loader, Preprocessor, EdgePredictor). Nothing is hard-coded
that should be measured; benchmark numbers are read from reports/benchmarks/*.json.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dashboard import analytics as an  # noqa: E402
from src.data.loader import OP_COLS, SENSOR_COLS, load_subset  # noqa: E402
from src.data.preprocessing import Preprocessor, make_windows  # noqa: E402
from src.edge.inference import EdgePredictor  # noqa: E402

PROFILES = {"int8": ("Edge · INT8 TFLite", "student_int8.tflite"),
            "fp32": ("Reference · FP32 TFLite", "student_fp32.tflite")}


# ----------------------------------------------------------------------------------- config
@st.cache_data(show_spinner=False)
def cfg() -> dict:
    return yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))


def subset_name() -> str:
    return cfg()["data"]["subset"].upper()


def thresholds() -> tuple[float, float]:
    h = cfg()["health"]
    an.validate_thresholds(h["healthy_min_rul"], h["attention_max_rul"])
    return float(h["healthy_min_rul"]), float(h["attention_max_rul"])


def classify(rul: float) -> str:
    return an.classify_rul(rul, *thresholds())


def rul_cap() -> float:
    return float(cfg()["data"]["rul_cap"] or 125)


def window_len() -> int:
    return int(cfg()["window"]["length"])


# ------------------------------------------------------------------------------- artifacts
def _paths(profile: str = "int8") -> dict:
    c, s = cfg(), subset_name()
    raw = ROOT / c["data"]["raw_dir"]
    return {
        "preprocessor": ROOT / c["data"]["processed_dir"] / s / "preprocessor.joblib",
        "model": ROOT / "models" / "optimized" / s / PROFILES[profile][1],
        "raw_dir": raw,
    }


def missing_artifacts() -> list[str]:
    """Human-readable list of what is missing, so pages can explain instead of crashing."""
    p, s, out = _paths("int8"), subset_name(), []
    if not list(p["raw_dir"].rglob(f"test_{s}.txt")):
        out.append(f"Raw C-MAPSS files under {p['raw_dir'].relative_to(ROOT)} (python scripts/download_data.py)")
    if not p["preprocessor"].exists():
        out.append(f"{p['preprocessor'].relative_to(ROOT)} (python scripts/phase2_prepare.py)")
    for k in ("int8", "fp32"):
        m = _paths(k)["model"]
        if not m.exists():
            out.append(f"{m.relative_to(ROOT)} (python -m src.optimization.quantization)")
    return out


@st.cache_resource(show_spinner="Loading edge model…")
def predictor(profile: str = "int8") -> EdgePredictor:
    p = _paths(profile)
    return EdgePredictor(p["model"], p["preprocessor"], window_len())


@st.cache_resource(show_spinner="Loading C-MAPSS telemetry…")
def context() -> dict:
    """Test trajectories (raw + normalized with the SAME Preprocessor), reference RUL, baseline."""
    c, s = cfg(), subset_name()
    sub = load_subset(s, _paths()["raw_dir"], c["data"]["rul_cap"])
    pre = Preprocessor.load(_paths()["preprocessor"])
    feats = list(pre.feature_cols_)
    av = c["anomaly_view"]
    mu, sd = an.baseline_stats(pre.transform(sub.train), feats, int(av["baseline_cycles"]))
    return {"test": sub.test, "rul_test": sub.rul_test, "pre": pre, "features": feats,
            "norm_test": pre.transform(sub.test), "mu": mu, "sd": sd, "subset": s}


def engine_ids() -> list[int]:
    return [int(i) for i in sorted(context()["test"]["engine_id"].unique())]


def raw_engine(eid: int) -> pd.DataFrame:
    t = context()["test"]
    return t[t["engine_id"] == eid].reset_index(drop=True)


def norm_engine(eid: int) -> pd.DataFrame:
    t = context()["norm_test"]
    return t[t["engine_id"] == eid].reset_index(drop=True)


def reference_rul(eid: int, cycles) -> np.ndarray:
    """Dataset label: true RUL at the last test cycle + cycles remaining until then, capped like training."""
    df = raw_engine(eid)
    last = int(df["cycle"].iloc[-1])
    ref = float(context()["rul_test"].loc[eid]) + (last - np.asarray(cycles))
    return np.minimum(ref, rul_cap())


# ------------------------------------------------------------------------------- deviation
def deviation(norm_frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    c, av = context(), cfg()["anomaly_view"]
    z = an.deviation_z(norm_frame, c["features"], c["mu"], c["sd"], int(av["smoothing_cycles"]))
    return z, an.deviation_flags(z, float(av["z_threshold"]), int(av["min_channels"]))


# ------------------------------------------------------------------------------ predictions
@st.cache_data(show_spinner="Scoring the fleet…")
def fleet_table(profile: str = "int8") -> pd.DataFrame:
    """One row per engine: latest cycle, predicted RUL, status, deviation flag (real model run)."""
    ep, rows = predictor(profile), []
    for eid in engine_ids():
        raw = raw_engine(eid)
        r = ep.predict_engine(raw)
        z, fl = deviation(norm_engine(eid))
        rows.append({"engine_id": eid, "cycle": r["cycle"], "rul_pred": r["rul_cycles"],
                     "rul_ref": float(context()["rul_test"].loc[eid]),
                     "inference_ms": r["inference_ms"] + r["preprocess_ms"],
                     "dev_flag": bool(fl["flag"].iloc[-1]), "dev_channels": int(fl["n_channels"].iloc[-1]),
                     "dev_score": float(fl["score"].iloc[-1])})
    df = pd.DataFrame(rows)
    df["status"] = df["rul_pred"].map(classify)
    df["health"] = df["rul_pred"].map(lambda v: an.health_index(v, rul_cap()))
    return df


@st.cache_data(show_spinner="Running the model over the trajectory…")
def engine_trace(eid: int, profile: str = "int8") -> pd.DataFrame:
    """Predicted RUL at every cycle that has a full window, plus dataset reference and deviation."""
    ep, c, W = predictor(profile), context(), window_len()
    norm = norm_engine(eid)
    wins = make_windows(norm, c["features"], W, None, last_only=False)
    rul = ep.regressor.predict(wins["X"]) if len(wins["X"]) else np.array([])
    out = pd.DataFrame({"cycle": wins["cycle"], "rul_pred": np.maximum(rul, 0.0)})
    z, fl = deviation(norm)
    out = out.merge(pd.DataFrame({"cycle": norm["cycle"], "dev_score": fl["score"].to_numpy(),
                                  "dev_flag": fl["flag"].to_numpy()}), on="cycle", how="left")
    out["rul_ref"] = reference_rul(eid, out["cycle"].to_numpy())
    return out


@st.cache_data(show_spinner="Computing channel attribution…")
def attribution(eid: int, profile: str = "int8") -> tuple[float, pd.Series]:
    """Occlusion attribution at the engine's latest cycle (works on the deployed INT8 model)."""
    ep, c = predictor(profile), context()
    w = ep.window_from_raw(raw_engine(eid))
    # replacement = early-life mean in normalized space (what the model actually sees)
    base, cost = an.occlusion_attribution(w, ep.regressor.predict_one, c["mu"])
    return base, pd.Series(cost, index=c["features"])


@st.cache_data(show_spinner="Computing fleet-wide channel importance…")
def fleet_importance(profile: str = "int8") -> pd.Series:
    """Mean |occlusion cost| over every engine's latest window (cycles of RUL)."""
    acc = [attribution(e, profile)[1].abs() for e in engine_ids()]
    return pd.concat(acc, axis=1).mean(axis=1).sort_values(ascending=False)


# ---------------------------------------------------------------------------- result files
def load_json(name: str) -> dict | None:
    p = ROOT / "reports" / "benchmarks" / name.format(s=subset_name())
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


# --------------------------------------------------------------------------- session history
def log_prediction(entry: dict) -> None:
    """Append to the per-session history (deduplicated on engine, cycle, profile, source)."""
    h = st.session_state.setdefault("history", [])
    key = (entry["engine_id"], entry["cycle"], entry["profile"], entry["source"])
    if h and (h[-1]["engine_id"], h[-1]["cycle"], h[-1]["profile"], h[-1]["source"]) == key:
        return
    entry = {"timestamp": datetime.now().astimezone().isoformat(timespec="seconds"), **entry}
    h.append(entry)
    del h[:-int(cfg()["dashboard"]["history_max"])]


def history_frame() -> pd.DataFrame:
    cols = ["timestamp", "engine_id", "cycle", "rul_pred", "status", "inference_ms", "profile", "source"]
    return pd.DataFrame(st.session_state.get("history", []), columns=cols)
