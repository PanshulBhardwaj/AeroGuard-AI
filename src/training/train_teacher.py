"""Phase 3: train the LSTM teacher (cloud/benchmark model).

Run from the project root:  python -m src.training.train_teacher [--subset FD001] [--epochs N]
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import tensorflow as tf
import yaml
from tensorflow import keras
from tensorflow.keras import layers

from src.data.preprocessing import load_dataset
from src.evaluation.metrics import regression_report
from src.training.utils import hardware_info


def build_teacher(window: int, n_features: int, lstm_units=(64, 32), dense_units: int = 32,
                  dropout: float = 0.2, l2: float = 1e-5) -> keras.Model:
    """Stacked LSTM regressor. Output is RUL divided by the target scale (see export_in_cycles)."""
    reg = keras.regularizers.l2(l2) if l2 else None
    inp = keras.Input((window, n_features), name="sensor_window")
    x = inp
    for i, units in enumerate(lstm_units):
        x = layers.LSTM(units, return_sequences=i < len(lstm_units) - 1,
                        kernel_regularizer=reg, name=f"lstm_{i + 1}")(x)
        x = layers.Dropout(dropout, name=f"dropout_{i + 1}")(x)
    x = layers.Dense(dense_units, activation="relu", kernel_regularizer=reg, name="dense")(x)
    out = layers.Dense(1, name="rul_normalized")(x)
    return keras.Model(inp, out, name="teacher_lstm")


def export_in_cycles(model: keras.Model, scale: float) -> keras.Model:
    """Wrap the trained model so it outputs RUL in operating cycles (weights are shared)."""
    out = layers.Rescaling(float(scale), name="rul_cycles")(model.output)
    return keras.Model(model.input, out, name=model.name + "_cycles")


def predict_cycles(model: keras.Model, X: np.ndarray, batch_size: int = 512) -> np.ndarray:
    return model.predict(X, batch_size=batch_size, verbose=0).ravel()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", default=None)
    ap.add_argument("--epochs", type=int, default=None, help="override config (use 2 for a smoke test)")
    args = ap.parse_args()

    cfg = yaml.safe_load(open("config.yaml"))
    d, t = cfg["data"], cfg["teacher"]
    subset = (args.subset or d["subset"]).upper()
    epochs = args.epochs or t["epochs"]
    keras.utils.set_random_seed(cfg["seed"])

    proc = Path(d["processed_dir"]) / subset
    if not (proc / "meta.json").exists():
        raise SystemExit(f"{proc} not found. Run: python scripts/phase2_prepare.py --subset {subset}")
    data = load_dataset(proc)
    tr, va, te, meta = data["train"], data["val"], data["test"], data["meta"]
    scale = float(meta["rul_cap"] or tr["y"].max())   # targets are trained as RUL / scale
    W, F = tr["X"].shape[1], tr["X"].shape[2]

    model = build_teacher(W, F, tuple(t["lstm_units"]), t["dense_units"], t["dropout"], t["l2"])
    model.compile(optimizer=keras.optimizers.Adam(t["learning_rate"]), loss="mse")
    model.summary()

    callbacks = [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=t["patience"],
                                      restore_best_weights=True, verbose=1),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=4,
                                          min_lr=1e-5, verbose=1),
    ]
    t0 = time.perf_counter()
    hist = model.fit(tr["X"], tr["y"] / scale, validation_data=(va["X"], va["y"] / scale),
                     epochs=epochs, batch_size=t["batch_size"], callbacks=callbacks, verbose=2)
    train_seconds = time.perf_counter() - t0

    export = export_in_cycles(model, scale)
    out_dir = Path("models/teacher") / subset
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = out_dir / "teacher_lstm.keras"
    export.save(model_path)

    # Evaluation (RUL in cycles). Validation = held-out ENGINES; test = official test set.
    p_val = predict_cycles(export, va["X"])
    p_test = predict_cycles(export, te["X"])
    report = {
        "model": "teacher_lstm", "subset": subset, "created_utc": datetime.now(timezone.utc).isoformat(),
        "seed": cfg["seed"], "window": W, "n_features": F, "target_scale": scale,
        "params": int(export.count_params()), "model_file_bytes": model_path.stat().st_size,
        "epochs_run": len(hist.history["loss"]), "epochs_max": epochs,
        "best_val_loss": float(min(hist.history["val_loss"])),
        "train_seconds": round(train_seconds, 1),
        "val_capped_rul": regression_report(va["y"], p_val),
        "test_true_rul": regression_report(te["y"], p_test),
        "test_capped_rul": regression_report(te["y_capped"], p_test),
        "hardware": hardware_info(), "config": {"data": d, "window": cfg["window"], "teacher": t},
    }
    bench = Path("reports/benchmarks")
    bench.mkdir(parents=True, exist_ok=True)
    (bench / f"teacher_{subset}_metrics.json").write_text(json.dumps(report, indent=2))
    import csv
    with open(bench / f"teacher_{subset}_history.csv", "w", newline="") as f:
        w = csv.writer(f)
        keys = list(hist.history.keys())
        w.writerow(["epoch"] + keys)
        for i in range(len(hist.history["loss"])):
            w.writerow([i + 1] + [hist.history[k][i] for k in keys])

    print(f"\n=== Teacher LSTM ({subset}) ===")
    print(f"params={report['params']:,}  size={report['model_file_bytes'] / 1024:.1f} KB  "
          f"epochs={report['epochs_run']}/{epochs}  train_time={report['train_seconds']}s")
    for name in ("val_capped_rul", "test_true_rul", "test_capped_rul"):
        r = report[name]
        print(f"{name:16s} RMSE={r['rmse']:.2f}  MAE={r['mae']:.2f}  R2={r['r2']:.3f}  "
              f"NASA={r['nasa_score']:.0f}  (n={r['n']})")
    print(f"saved: {model_path}\n       {bench / f'teacher_{subset}_metrics.json'}")


if __name__ == "__main__":
    main()
