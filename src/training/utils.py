"""Shared helpers for the training scripts."""
from __future__ import annotations

import multiprocessing
import platform
from pathlib import Path


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def hardware_info() -> dict:
    import sys
    import tensorflow as tf
    return {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "logical_cpus": multiprocessing.cpu_count(),
        "python": sys.version.split()[0],
        "tensorflow": tf.__version__,
        "gpus": [d.name for d in tf.config.list_physical_devices("GPU")],
    }


def resolve_student(subset: str, which: str = "best") -> tuple[Path, str]:
    """Return (path, tag) of the FP32 student to deploy.

    'best' picks whichever of {baseline, distilled} has the lower VALIDATION RMSE
    (never the test set), so the choice cannot leak test information.
    """
    import json
    root = project_root()
    d = root / "models" / "student" / subset
    bench = root / "reports" / "benchmarks"
    cands = {}
    for tag in ("baseline", "distilled"):
        mp = bench / f"student_{tag}_{subset}_metrics.json"
        if mp.exists() and (d / f"student_{tag}.keras").exists():
            cands[tag] = json.loads(mp.read_text())["val_capped_rul"]["rmse"]
    if which != "best":
        if which not in cands:
            raise SystemExit(f"student '{which}' not found for {subset}. Train it first.")
        return d / f"student_{which}.keras", which
    if not cands:
        raise SystemExit(f"No trained student found for {subset}. Run train_student first.")
    tag = min(cands, key=cands.get)
    return d / f"student_{tag}.keras", tag
