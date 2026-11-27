"""Phase 6a: convert the student to FP32 and full-integer INT8 TFLite and validate the result.

Run:  python -m src.optimization.quantization [--subset FD001] [--student best|baseline|distilled]
"""
from __future__ import annotations

import argparse
import json
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow import keras

from src.edge.inference import TFLiteRegressor
from src.evaluation.metrics import regression_report
from src.training.train_student import load_context
from src.training.train_teacher import predict_cycles
from src.training.utils import resolve_student

WEIGHT_OPS = ("CONV_2D", "DEPTHWISE_CONV_2D", "FULLY_CONNECTED")


def _converter(model: keras.Model) -> tf.lite.TFLiteConverter:
    """Always go through a SavedModel export (the supported path for Keras 3).

    `TFLiteConverter.from_keras_model` can hard-crash the interpreter (LLVM abort, not a Python
    exception) with some TF 2.16 / Keras 3 combinations, so it is deliberately not used.
    """
    tmp = tempfile.mkdtemp(prefix="aeroguard_savedmodel_")
    model.export(tmp)
    return tf.lite.TFLiteConverter.from_saved_model(tmp)


def convert_fp32(model: keras.Model) -> bytes:
    return _converter(model).convert()


def convert_int8(model: keras.Model, X_calib: np.ndarray, n: int = 500, seed: int = 42) -> bytes:
    """Full-integer post-training quantization with representative calibration windows."""
    idx = np.random.default_rng(seed).choice(len(X_calib), min(n, len(X_calib)), replace=False)

    def rep():
        for i in idx:
            yield [X_calib[i:i + 1].astype(np.float32)]

    c = _converter(model)
    c.optimizations = [tf.lite.Optimize.DEFAULT]
    c.representative_dataset = rep
    c.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    c.inference_input_type = tf.int8
    c.inference_output_type = tf.int8
    return c.convert()


def inspect_tflite(path: str | Path) -> dict:
    """Verify what is actually inside the exported file (I/O dtypes, op types, weight dtypes)."""
    interp = tf.lite.Interpreter(model_path=str(path))
    interp.allocate_tensors()
    tensors = {t["index"]: t for t in interp.get_tensor_details()}
    ops = interp._get_ops_details()
    weight_dtypes = Counter()
    for op in ops:
        if op["op_name"] in WEIGHT_OPS and len(op["inputs"]) > 1:
            weight_dtypes[np.dtype(tensors[op["inputs"][1]]["dtype"]).name] += 1
    i, o = interp.get_input_details()[0], interp.get_output_details()[0]
    return {
        "input_dtype": np.dtype(i["dtype"]).name, "output_dtype": np.dtype(o["dtype"]).name,
        "input_quant": [float(i["quantization"][0]), int(i["quantization"][1])],
        "output_quant": [float(o["quantization"][0]), int(o["quantization"][1])],
        "ops": dict(Counter(op["op_name"] for op in ops)),
        "weight_dtypes_of_conv_dense_ops": dict(weight_dtypes),
        "tensor_dtypes": dict(Counter(np.dtype(t["dtype"]).name for t in tensors.values())),
        "all_conv_dense_weights_int8": bool(weight_dtypes) and set(weight_dtypes) == {"int8"},
    }


def compare_predictions(p_ref: np.ndarray, p_new: np.ndarray) -> dict:
    d = p_new - p_ref
    return {"mean_abs_diff_cycles": float(np.mean(np.abs(d))), "max_abs_diff_cycles": float(np.max(np.abs(d))),
            "rmse_diff_cycles": float(np.sqrt(np.mean(d ** 2))),
            "correlation": float(np.corrcoef(p_ref, p_new)[0, 1])}


def evaluate_tflite(path: str | Path, data: dict) -> dict:
    reg = TFLiteRegressor(path)
    pv, pt = reg.predict(data["val"]["X"]), reg.predict(data["test"]["X"])
    return {"val_capped_rul": regression_report(data["val"]["y"], pv),
            "test_true_rul": regression_report(data["test"]["y"], pt),
            "test_capped_rul": regression_report(data["test"]["y_capped"], pt),
            "_pred_val": pv, "_pred_test": pt}


def export_and_validate(keras_path: Path, out_dir: Path, stem: str, data: dict, n_calib: int, seed: int) -> dict:
    """Convert one Keras model to FP32 + INT8 TFLite, inspect and evaluate both."""
    model = keras.models.load_model(keras_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    fp32_p, int8_p = out_dir / f"{stem}_fp32.tflite", out_dir / f"{stem}_int8.tflite"
    fp32_p.write_bytes(convert_fp32(model))
    int8_p.write_bytes(convert_int8(model, data["train"]["X"], n_calib, seed))

    keras_val = predict_cycles(model, data["val"]["X"])
    ev32, ev8 = evaluate_tflite(fp32_p, data), evaluate_tflite(int8_p, data)
    res = {
        "keras_model": str(keras_path), "fp32_tflite": str(fp32_p), "int8_tflite": str(int8_p),
        "fp32_tflite_bytes": fp32_p.stat().st_size, "int8_tflite_bytes": int8_p.stat().st_size,
        "keras_file_bytes": keras_path.stat().st_size, "calibration_samples": n_calib,
        "inspect_fp32": inspect_tflite(fp32_p), "inspect_int8": inspect_tflite(int8_p),
        "keras_vs_fp32_tflite_val": compare_predictions(keras_val, ev32["_pred_val"]),
        "fp32_vs_int8_val": compare_predictions(ev32["_pred_val"], ev8["_pred_val"]),
        "fp32_vs_int8_test": compare_predictions(ev32["_pred_test"], ev8["_pred_test"]),
        "fp32": {k: v for k, v in ev32.items() if not k.startswith("_")},
        "int8": {k: v for k, v in ev8.items() if not k.startswith("_")},
    }
    res["size_reduction_pct"] = 100.0 * (1 - res["int8_tflite_bytes"] / res["fp32_tflite_bytes"])
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", default=None)
    ap.add_argument("--student", default="best", choices=["best", "baseline", "distilled"])
    args = ap.parse_args()
    cfg, subset, data, _ = load_context(args.subset)
    keras_path, tag = resolve_student(subset, args.student)
    n = cfg["quantization"]["calibration_samples"]
    res = export_and_validate(keras_path, Path("models/optimized") / subset, "student", data, n, cfg["seed"])
    res["student_tag"] = tag
    (Path("models/student") / subset / "selected.json").write_text(json.dumps({"student": tag}))
    Path("reports/benchmarks").mkdir(parents=True, exist_ok=True)
    out = Path("reports/benchmarks") / f"quantization_{subset}.json"
    out.write_text(json.dumps(res, indent=2))

    i8 = res["inspect_int8"]
    print(f"=== INT8 quantization ({subset}, student={tag}) ===")
    print(f"FP32 tflite: {res['fp32_tflite_bytes'] / 1024:.1f} KB | INT8 tflite: "
          f"{res['int8_tflite_bytes'] / 1024:.1f} KB | reduction: {res['size_reduction_pct']:.1f}%")
    print(f"INT8 file I/O dtypes: {i8['input_dtype']} -> {i8['output_dtype']} | "
          f"conv/dense weights: {i8['weight_dtypes_of_conv_dense_ops']} | ops: {i8['ops']}")
    for k in ("fp32", "int8"):
        r = res[k]["test_true_rul"]
        print(f"{k.upper():5s} test RMSE={r['rmse']:.2f} MAE={r['mae']:.2f} R2={r['r2']:.3f} NASA={r['nasa_score']:.0f}")
    c = res["fp32_vs_int8_test"]
    print(f"FP32 vs INT8 test predictions: mean|diff|={c['mean_abs_diff_cycles']:.2f} cycles, "
          f"max|diff|={c['max_abs_diff_cycles']:.2f}, corr={c['correlation']:.4f}")
    print(f"Keras vs FP32-TFLite (val) mean|diff|={res['keras_vs_fp32_tflite_val']['mean_abs_diff_cycles']:.4f}")
    print(f"saved: {res['int8_tflite']}\n       {out}")


if __name__ == "__main__":
    main()
