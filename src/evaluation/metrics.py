"""Regression metrics for RUL prediction, including the NASA asymmetric score."""
from __future__ import annotations

import numpy as np


def _arr(a):
    return np.asarray(a, dtype=np.float64).ravel()


def rmse(y_true, y_pred) -> float:
    d = _arr(y_pred) - _arr(y_true)
    return float(np.sqrt(np.mean(d ** 2)))


def mae(y_true, y_pred) -> float:
    return float(np.mean(np.abs(_arr(y_pred) - _arr(y_true))))


def r2(y_true, y_pred) -> float:
    y, p = _arr(y_true), _arr(y_pred)
    ss_tot = np.sum((y - y.mean()) ** 2)
    return float(1.0 - np.sum((y - p) ** 2) / ss_tot) if ss_tot > 0 else float("nan")


def nasa_score(y_true, y_pred) -> float:
    """C-MAPSS (PHM08) asymmetric score, lower is better.

    d = predicted - true. Late predictions (d >= 0) are penalized more heavily than
    early ones: exp(d/10) - 1 versus exp(-d/13) - 1.
    """
    d = _arr(y_pred) - _arr(y_true)
    return float(np.sum(np.where(d < 0, np.exp(-d / 13.0) - 1.0, np.exp(d / 10.0) - 1.0)))


def regression_report(y_true, y_pred) -> dict:
    return {"n": int(_arr(y_true).size), "rmse": rmse(y_true, y_pred), "mae": mae(y_true, y_pred),
            "r2": r2(y_true, y_pred), "nasa_score": nasa_score(y_true, y_pred)}
