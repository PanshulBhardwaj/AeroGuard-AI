"""Phase 6b: unstructured magnitude pruning, fine-tuning, and honest size accounting.

Unstructured pruning zeroes individual weights. That creates SPARSITY, but dense formats (.keras,
.tflite) still store every zero, so file size does not shrink; only a generic compressor (gzip)
exploits the zeros, and latency on CPU is typically unchanged. All three are measured here.

Run:  python -m src.optimization.pruning [--subset FD001] [--student best|...] [--finetune-epochs N]
"""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
from tensorflow import keras
from tensorflow.keras import layers

from src.optimization.quantization import export_and_validate
from src.training.train_student import fit_student, load_context, normalized_view
from src.training.train_teacher import export_in_cycles, predict_cycles
from src.evaluation.metrics import regression_report
from src.training.utils import resolve_student


def prunable_layers(model: keras.Model) -> list:
    """Conv1D and hidden Dense kernels (the output layer is never pruned)."""
    return [l for l in model.layers
            if isinstance(l, (layers.Conv1D, layers.Dense)) and l.name != "rul_normalized"]


def compute_masks(model: keras.Model, sparsity: float) -> list[tuple]:
    """Layer-wise magnitude masks: in every prunable layer, drop the `sparsity` smallest weights."""
    masks = []
    for l in prunable_layers(model):
        w = np.abs(l.kernel.numpy())
        k = int(sparsity * w.size)
        thr = np.partition(w.ravel(), k - 1)[k - 1] if k > 0 else -1.0
        masks.append((l, (w > thr).astype(np.float32)))
    return masks


def apply_masks(masks) -> None:
    for l, m in masks:
        l.kernel.assign(l.kernel.numpy() * m)


class KeepMasked(keras.callbacks.Callback):
    """Re-applies the masks after every batch so pruned weights stay exactly zero."""

    def __init__(self, masks):
        super().__init__()
        self.masks = masks

    def on_train_batch_end(self, batch, logs=None):
        apply_masks(self.masks)


def sparsity_report(model: keras.Model) -> dict:
    zeros = total = 0
    for l in prunable_layers(model):
        k = l.kernel.numpy()
        zeros += int((k == 0).sum())
        total += k.size
    return {"prunable_weights": total, "zero_weights": zeros,
            "sparsity": zeros / total if total else 0.0,
            "total_params": int(model.count_params()),
            "nonzero_params_estimate": int(model.count_params() - zeros)}


def gz_bytes(path: str | Path) -> int:
    return len(gzip.compress(Path(path).read_bytes(), compresslevel=9))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", default=None)
    ap.add_argument("--student", default="best", choices=["best", "baseline", "distilled"])
    ap.add_argument("--finetune-epochs", type=int, default=None)
    args = ap.parse_args()
    cfg, subset, data, scale = load_context(args.subset)
    p_cfg, s_cfg = cfg["pruning"], cfg["student"]
    epochs = args.finetune_epochs or p_cfg["finetune_epochs"]
    keras_path, tag = resolve_student(subset, args.student)
    tr, va, te = data["train"], data["val"], data["test"]

    base = keras.models.load_model(keras_path)
    results = {"student": tag, "subset": subset, "runs": []}
    # reference: the unpruned student, quantized the same way
    ref_dir = Path("models/optimized") / subset
    ref = export_and_validate(keras_path, ref_dir, "student_unpruned_ref", data,
                              cfg["quantization"]["calibration_samples"], cfg["seed"])
    results["unpruned_int8_reference"] = {
        "int8_bytes": ref["int8_tflite_bytes"], "int8_gzip_bytes": gz_bytes(ref["int8_tflite"]),
        "test_true_rul": ref["int8"]["test_true_rul"]}

    for sp in p_cfg["sparsities"]:
        keras.utils.set_random_seed(cfg["seed"])
        model = keras.models.load_model(keras_path)
        view = normalized_view(model)
        masks = compute_masks(view, sp)
        apply_masks(masks)
        before = regression_report(va["y"], predict_cycles(export_in_cycles(view, scale), va["X"]))
        fit_student(view, tr["X"], tr["y"] / scale, va["X"], va["y"] / scale, s_cfg,
                    epochs=epochs, lr=p_cfg["finetune_lr"], extra_callbacks=[KeepMasked(masks)])
        apply_masks(masks)
        export = export_in_cycles(view, scale)
        pct = int(round(sp * 100))
        kp = Path("models/student") / subset / f"student_pruned{pct}.keras"
        export.save(kp)
        rep = sparsity_report(export)
        q = export_and_validate(kp, ref_dir, f"student_pruned{pct}", data,
                                cfg["quantization"]["calibration_samples"], cfg["seed"])
        run = {
            "target_sparsity": sp, **rep,
            "val_rmse_right_after_pruning_before_finetune": before["rmse"],
            "keras_file_bytes": kp.stat().st_size, "keras_file_gzip_bytes": gz_bytes(kp),
            "int8_tflite_bytes": q["int8_tflite_bytes"], "int8_tflite_gzip_bytes": gz_bytes(q["int8_tflite"]),
            "int8_test_true_rul": q["int8"]["test_true_rul"], "fp32_test_true_rul": q["fp32"]["test_true_rul"],
            "val_capped_rul_fp32": q["fp32"]["val_capped_rul"],
        }
        results["runs"].append(run)
        print(f"sparsity {pct}%: actual={rep['sparsity'] * 100:.1f}%  INT8 file={run['int8_tflite_bytes'] / 1024:.1f} KB "
              f"(gzip {run['int8_tflite_gzip_bytes'] / 1024:.1f} KB)  INT8 test RMSE={run['int8_test_true_rul']['rmse']:.2f}")

    out = Path("reports/benchmarks") / f"pruning_{subset}.json"
    out.write_text(json.dumps(results, indent=2))
    u = results["unpruned_int8_reference"]
    print(f"\nunpruned INT8: file={u['int8_bytes'] / 1024:.1f} KB (gzip {u['int8_gzip_bytes'] / 1024:.1f} KB) "
          f"test RMSE={u['test_true_rul']['rmse']:.2f}")
    print("NOTE: raw file size does not shrink with unstructured pruning; only the gzip size can.")
    print(f"saved: {out}")


if __name__ == "__main__":
    main()
