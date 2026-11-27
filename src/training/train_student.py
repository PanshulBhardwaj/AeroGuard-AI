"""Phase 4: lightweight 1D-CNN student trained on the true RUL labels (no teacher).

Run:  python -m src.training.train_student [--subset FD001] [--epochs N]
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import tensorflow as tf
import yaml
from tensorflow import keras
from tensorflow.keras import layers

from src.data.preprocessing import load_dataset
from src.evaluation.metrics import regression_report
from src.training.train_teacher import export_in_cycles, predict_cycles
from src.training.utils import hardware_info


def build_student(window: int, n_features: int, filters=(32, 32), kernel_sizes=(5, 3),
                  dense_units: int = 32, dropout: float = 0.2, l2: float = 1e-5) -> keras.Model:
    """Conv1D -> BatchNorm -> ReLU -> MaxPool blocks, then a small dense head.

    Only TFLite-friendly ops are used (Conv, BatchNorm (folded at conversion), ReLU, MaxPool,
    Reshape (fixed-size flatten), Dense). Output is RUL / target_scale; see export_in_cycles.
    """
    reg = keras.regularizers.l2(l2) if l2 else None
    inp = keras.Input((window, n_features), name="sensor_window")
    x = inp
    for i, (f, k) in enumerate(zip(filters, kernel_sizes), start=1):
        x = layers.Conv1D(f, k, padding="same", use_bias=False, kernel_regularizer=reg,
                          name=f"conv_{i}")(x)
        x = layers.BatchNormalization(name=f"bn_{i}")(x)
        x = layers.ReLU(name=f"relu_{i}")(x)
        x = layers.MaxPooling1D(2, name=f"pool_{i}")(x)
    x = layers.Reshape((int(x.shape[1] * x.shape[2]),), name="flatten")(x)   # static shape: cleaner TFLite graph
    x = layers.Dropout(dropout, name="dropout")(x)
    x = layers.Dense(dense_units, activation="relu", kernel_regularizer=reg, name="dense")(x)
    out = layers.Dense(1, name="rul_normalized")(x)
    return keras.Model(inp, out, name="student_cnn")


def normalized_view(model: keras.Model) -> keras.Model:
    """The same layers/weights as an exported model, but ending before the cycle rescaling."""
    return keras.Model(model.input, model.get_layer("rul_normalized").output, name=model.name + "_norm")


def load_context(subset_arg: str | None):
    cfg = yaml.safe_load(open("config.yaml"))
    subset = (subset_arg or cfg["data"]["subset"]).upper()
    proc = Path(cfg["data"]["processed_dir"]) / subset
    if not (proc / "meta.json").exists():
        raise SystemExit(f"{proc} not found. Run: python scripts/phase2_prepare.py --subset {subset}")
    data = load_dataset(proc)
    scale = float(data["meta"]["rul_cap"] or data["train"]["y"].max())
    return cfg, subset, data, scale


def fit_student(model, X, y_norm, Xv, yv_norm, s_cfg, epochs=None, lr=None, extra_callbacks=()):
    model.compile(optimizer=keras.optimizers.Adam(lr or s_cfg["learning_rate"]), loss="mse")
    cbs = [keras.callbacks.EarlyStopping(monitor="val_loss", patience=s_cfg["patience"],
                                         restore_best_weights=True, verbose=1),
           keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=4,
                                             min_lr=1e-5, verbose=1), *extra_callbacks]
    t0 = time.perf_counter()
    hist = model.fit(X, y_norm, validation_data=(Xv, yv_norm), epochs=epochs or s_cfg["epochs"],
                     batch_size=s_cfg["batch_size"], callbacks=cbs, verbose=2)
    return hist, time.perf_counter() - t0


def finalize(norm_model, hist, train_seconds, tag, subset, scale, data, cfg, extra=None):
    """Export in cycles, save, evaluate (val + official test), write metrics/history, print."""
    va, te = data["val"], data["test"]
    export = export_in_cycles(norm_model, scale)
    out_dir = Path("models/student") / subset
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = out_dir / f"student_{tag}.keras"
    export.save(model_path)

    p_val, p_test = predict_cycles(export, va["X"]), predict_cycles(export, te["X"])
    report = {
        "model": f"student_cnn_{tag}", "subset": subset, "created_utc": datetime.now(timezone.utc).isoformat(),
        "seed": cfg["seed"], "window": int(va["X"].shape[1]), "n_features": int(va["X"].shape[2]),
        "target_scale": scale, "params": int(export.count_params()),
        "model_file_bytes": model_path.stat().st_size, "epochs_run": len(hist.history["loss"]),
        "best_val_loss": float(min(hist.history["val_loss"])), "train_seconds": round(train_seconds, 1),
        "val_capped_rul": regression_report(va["y"], p_val),
        "test_true_rul": regression_report(te["y"], p_test),
        "test_capped_rul": regression_report(te["y_capped"], p_test),
        "hardware": hardware_info(), "config": {"student": cfg["student"], **(extra or {})},
    }
    bench = Path("reports/benchmarks")
    bench.mkdir(parents=True, exist_ok=True)
    (bench / f"student_{tag}_{subset}_metrics.json").write_text(json.dumps(report, indent=2))
    with open(bench / f"student_{tag}_{subset}_history.csv", "w", newline="") as f:
        w = csv.writer(f)
        keys = list(hist.history.keys())
        w.writerow(["epoch"] + keys)
        for i in range(len(hist.history["loss"])):
            w.writerow([i + 1] + [hist.history[k][i] for k in keys])

    print(f"\n=== Student CNN [{tag}] ({subset}) ===")
    print(f"params={report['params']:,}  size={report['model_file_bytes'] / 1024:.1f} KB  "
          f"epochs={report['epochs_run']}  train_time={report['train_seconds']}s")
    for name in ("val_capped_rul", "test_true_rul", "test_capped_rul"):
        r = report[name]
        print(f"{name:16s} RMSE={r['rmse']:.2f}  MAE={r['mae']:.2f}  R2={r['r2']:.3f}  "
              f"NASA={r['nasa_score']:.0f}  (n={r['n']})")
    tm = bench / f"teacher_{subset}_metrics.json"
    if tm.exists():
        t = json.loads(tm.read_text())["test_true_rul"]
        print(f"teacher (for reference): test RMSE={t['rmse']:.2f} MAE={t['mae']:.2f} R2={t['r2']:.3f}")
    print(f"saved: {model_path}")
    return report, export


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", default=None)
    ap.add_argument("--epochs", type=int, default=None)
    args = ap.parse_args()
    cfg, subset, data, scale = load_context(args.subset)
    keras.utils.set_random_seed(cfg["seed"])
    tr, va = data["train"], data["val"]
    s = cfg["student"]
    model = build_student(tr["X"].shape[1], tr["X"].shape[2], tuple(s["filters"]),
                          tuple(s["kernel_sizes"]), s["dense_units"], s["dropout"], s["l2"])
    model.summary()
    hist, secs = fit_student(model, tr["X"], tr["y"] / scale, va["X"], va["y"] / scale, s, args.epochs)
    finalize(model, hist, secs, "baseline", subset, scale, data, cfg)


if __name__ == "__main__":
    main()
