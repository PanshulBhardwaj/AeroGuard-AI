"""Preprocessing pipeline: train-only normalization, engine-level split, sliding windows.

The same `Preprocessor` object that is fitted here is saved to disk and reused unchanged
at inference time, so training and edge inference see identical inputs.
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from src.data.loader import OP_COLS, SENSOR_COLS, find_constant_columns, load_subset

MULTI_CONDITION_SUBSETS = ("FD002", "FD004")


class Preprocessor:
    """Drops constant columns and z-scores sensors using TRAIN statistics only.

    per_condition=True (FD002/FD004): operating settings are clustered into
    `n_conditions` regimes with KMeans and each sensor is normalized within its regime.
    """

    def __init__(self, per_condition: bool = False, n_conditions: int = 6,
                 include_op_settings: bool = False, constant_tol: float = 1e-8, seed: int = 42):
        self.per_condition = per_condition
        self.n_conditions = n_conditions
        self.include_op_settings = include_op_settings
        self.constant_tol = constant_tol
        self.seed = seed
        self.fitted_ = False

    def _labels(self, df: pd.DataFrame) -> np.ndarray:
        if not self.per_condition:
            return np.zeros(len(df), dtype=int)
        return self.kmeans_.predict(df[OP_COLS].to_numpy(float))

    def fit(self, train_df: pd.DataFrame) -> "Preprocessor":
        self.constant_cols_ = find_constant_columns(train_df, self.constant_tol)
        candidates = list(SENSOR_COLS)
        if self.include_op_settings and not self.per_condition:
            candidates = OP_COLS + candidates
        self.feature_cols_ = [c for c in candidates if c not in self.constant_cols_]

        if self.per_condition:
            self.kmeans_ = KMeans(n_clusters=self.n_conditions, n_init=10,
                                  random_state=self.seed).fit(train_df[OP_COLS].to_numpy(float))
        labels = self._labels(train_df)
        k = self.n_conditions if self.per_condition else 1
        X = train_df[self.feature_cols_].to_numpy(float)
        mean = np.zeros((k, X.shape[1]))
        std = np.ones((k, X.shape[1]))
        for c in range(k):
            m = labels == c
            if m.sum() < 2:
                continue
            mean[c] = X[m].mean(axis=0)
            s = X[m].std(axis=0)
            std[c] = np.where(s < self.constant_tol, 1.0, s)
        self.mean_, self.std_ = mean, std
        self.fitted_ = True
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self.fitted_:
            raise RuntimeError("Preprocessor is not fitted")
        labels = self._labels(df)
        X = df[self.feature_cols_].to_numpy(float)
        out = df.copy()
        out[self.feature_cols_] = ((X - self.mean_[labels]) / self.std_[labels]).astype(np.float32)
        return out

    def save(self, path: str | Path) -> None:
        joblib.dump(self, path)

    @staticmethod
    def load(path: str | Path) -> "Preprocessor":
        return joblib.load(path)


def split_engines(engine_ids, val_fraction: float = 0.2, seed: int = 42):
    """Split by ENGINE id (never by row) so no trajectory is shared between train and val."""
    if not 0 < val_fraction < 1:
        raise ValueError("val_fraction must be in (0, 1)")
    ids = np.array(sorted(int(i) for i in engine_ids))
    perm = np.random.default_rng(seed).permutation(len(ids))
    n_val = max(1, int(round(len(ids) * val_fraction)))
    return np.sort(ids[perm[n_val:]]).tolist(), np.sort(ids[perm[:n_val]]).tolist()


def make_windows(df: pd.DataFrame, feature_cols: list[str], length: int,
                 target_col: str | None = "rul", stride: int = 1, last_only: bool = False) -> dict:
    """Sliding windows per engine; a window never crosses engines.

    last_only=False: windows ending at every cycle >= length (full windows only; engines
        shorter than `length` yield none).
    last_only=True: one window per engine ending at its last cycle; engines shorter than
        `length` are left-padded by repeating their first row (needed for test engines).
    The target of a window is the target value at its LAST cycle.
    """
    if length < 1 or stride < 1:
        raise ValueError("length and stride must be >= 1")
    Xs, ys, eids, cycles = [], [], [], []
    for eid, g in df.sort_values(["engine_id", "cycle"]).groupby("engine_id", sort=True):
        f = g[feature_cols].to_numpy(np.float32)
        cyc = g["cycle"].to_numpy()
        tgt = g[target_col].to_numpy(np.float32) if target_col else None
        n = len(f)
        ends = [n - 1] if last_only else range(length - 1, n, stride)
        for end in ends:
            start = end - length + 1
            if start >= 0:
                w = f[start:end + 1]
            else:
                w = np.concatenate([np.repeat(f[:1], -start, axis=0), f[:end + 1]])
            Xs.append(w)
            eids.append(eid)
            cycles.append(cyc[end])
            if tgt is not None:
                ys.append(tgt[end])
    F = len(feature_cols)
    out = {
        "X": np.stack(Xs).astype(np.float32) if Xs else np.empty((0, length, F), np.float32),
        "engine_id": np.array(eids, dtype=int),
        "cycle": np.array(cycles, dtype=int),
    }
    if target_col:
        out["y"] = np.array(ys, dtype=np.float32)
    return out


def build_dataset(subset: str = "FD001", raw_dir: str | Path = "data/raw", rul_cap: int | None = 125,
                  window: int = 50, stride: int = 1, val_fraction: float = 0.2, seed: int = 42,
                  include_op_settings: bool = False, per_condition="auto", n_conditions: int = 6,
                  constant_tol: float = 1e-8) -> dict:
    subset = subset.upper()
    d = load_subset(subset, raw_dir, rul_cap)
    if per_condition in ("auto", None):
        per_condition = subset in MULTI_CONDITION_SUBSETS
    per_condition = bool(per_condition)

    train_ids, val_ids = split_engines(d.train["engine_id"].unique(), val_fraction, seed)
    tr = d.train[d.train["engine_id"].isin(train_ids)]
    va = d.train[d.train["engine_id"].isin(val_ids)]

    # Scaler / clusters are fitted on the TRAIN-split engines only (no val/test leakage).
    pre = Preprocessor(per_condition, n_conditions, include_op_settings, constant_tol, seed).fit(tr)
    cols = pre.feature_cols_
    train = make_windows(pre.transform(tr), cols, window, "rul", stride)
    val = make_windows(pre.transform(va), cols, window, "rul", stride)
    test = make_windows(pre.transform(d.test), cols, window, None, last_only=True)
    y_raw = d.rul_test.loc[test["engine_id"]].to_numpy(np.float32)   # official true RUL
    test["y"] = y_raw
    test["y_capped"] = np.minimum(y_raw, rul_cap) if rul_cap is not None else y_raw

    n_padded = int((d.test.groupby("engine_id").size() < window).sum())
    meta = {
        "subset": subset, "rul_cap": rul_cap, "window": window, "stride": stride, "seed": seed,
        "val_fraction": val_fraction, "per_condition": per_condition, "n_conditions": n_conditions,
        "include_op_settings": include_op_settings, "feature_cols": cols,
        "constant_cols": pre.constant_cols_, "train_engines": train_ids, "val_engines": val_ids,
        "test_engines_left_padded": n_padded,
        "shapes": {k: list(v["X"].shape) for k, v in
                   (("train", train), ("val", val), ("test", test))},
    }
    return {"train": train, "val": val, "test": test, "preprocessor": pre, "meta": meta}


def save_dataset(bundle: dict, out_dir: str | Path) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val", "test"):
        np.savez_compressed(out / f"{split}.npz", **bundle[split])
    bundle["preprocessor"].save(out / "preprocessor.joblib")
    (out / "meta.json").write_text(json.dumps(bundle["meta"], indent=2))
    return out


def load_dataset(out_dir: str | Path) -> dict:
    out = Path(out_dir)
    bundle = {s: dict(np.load(out / f"{s}.npz")) for s in ("train", "val", "test")}
    bundle["preprocessor"] = Preprocessor.load(out / "preprocessor.joblib")
    bundle["meta"] = json.loads((out / "meta.json").read_text())
    return bundle
