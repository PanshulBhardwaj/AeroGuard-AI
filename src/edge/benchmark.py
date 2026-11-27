"""Phase 7: edge inference benchmark (latency, memory, size) with honest measurement rules.

- Warm-up runs are discarded; then N single-window inferences are timed with perf_counter.
- Latency is reported as mean / median / p95 (ms). Preprocessing is timed separately.
- Memory is the process RSS measured in a FRESH subprocess per model (after the runtime is
  imported, after loading the model, and after the inference loop). It is approximate.
- Everything is measured on THIS machine; results say nothing about other hardware.

Run:  python -m src.edge.benchmark [--subset FD001] [--runs 500] [--warmup 50]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

MEM_MARK = "MEMJSON:"


def latency_stats(fn, warmup: int, runs: int) -> dict:
    for i in range(warmup):
        fn(i)
    t = np.empty(runs)
    for i in range(runs):
        t0 = time.perf_counter()
        fn(i)
        t[i] = (time.perf_counter() - t0) * 1e3
    return {"runs": runs, "warmup": warmup, "mean_ms": float(t.mean()), "median_ms": float(np.median(t)),
            "p95_ms": float(np.percentile(t, 95)), "min_ms": float(t.min()), "max_ms": float(t.max()),
            "std_ms": float(t.std())}


def _rss_mb() -> float:
    import psutil
    return psutil.Process().memory_info().rss / 1e6


def _child_memory(kind: str, path: str) -> None:
    """Runs in a fresh process; prints one JSON line with RSS readings (MB)."""
    if kind == "tflite":
        from src.edge.inference import TFLiteRegressor, load_interpreter_class
        _, runtime = load_interpreter_class()
        base = _rss_mb()
        reg = TFLiteRegressor(path)
        loaded = _rss_mb()
        x = np.zeros(reg.input_shape, np.float32)
        for _ in range(50):
            reg.predict_one(x)
    else:
        import tensorflow as tf
        from tensorflow import keras
        runtime = "tensorflow-keras"
        base = _rss_mb()
        m = keras.models.load_model(path)
        loaded = _rss_mb()
        x = tf.zeros((1, *m.input_shape[1:]))
        for _ in range(50):
            m(x, training=False).numpy()
    after = _rss_mb()
    print(MEM_MARK + json.dumps({"runtime": runtime, "rss_after_runtime_import_mb": round(base, 1),
                                 "rss_after_model_load_mb": round(loaded, 1),
                                 "rss_after_inference_mb": round(after, 1),
                                 "model_delta_mb": round(after - base, 1)}))


def measure_memory(kind: str, path: str) -> dict:
    root = Path(__file__).resolve().parents[2]
    p = subprocess.run([sys.executable, "-m", "src.edge.benchmark", "--child", kind, str(path)],
                       capture_output=True, text=True, cwd=root)
    for line in p.stdout.splitlines():
        if line.startswith(MEM_MARK):
            return json.loads(line[len(MEM_MARK):])
    return {"error": (p.stderr or p.stdout)[-300:]}


def machine_info() -> dict:
    import platform

    import psutil
    from src.training.utils import hardware_info
    h = hardware_info()
    h.update({"physical_cpus": psutil.cpu_count(logical=False), "ram_gb": round(psutil.virtual_memory().total / 1e9, 1),
              "inference_threads": 1})
    return h


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", default=None)
    ap.add_argument("--runs", type=int, default=None)
    ap.add_argument("--warmup", type=int, default=None)
    ap.add_argument("--child", nargs=2, metavar=("KIND", "PATH"), help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.child:
        _child_memory(*args.child)
        return

    import tensorflow as tf
    import yaml
    from tensorflow import keras

    from src.data.loader import load_subset
    from src.data.preprocessing import Preprocessor, load_dataset, make_windows
    from src.edge.inference import TFLiteRegressor

    cfg = yaml.safe_load(open("config.yaml"))
    subset = (args.subset or cfg["data"]["subset"]).upper()
    warmup, runs = args.warmup or cfg["benchmark"]["warmup"], args.runs or cfg["benchmark"]["runs"]
    proc = Path(cfg["data"]["processed_dir"]) / subset
    data = load_dataset(proc)
    X = data["test"]["X"]
    window = X.shape[1]
    tag = json.loads((Path("models/student") / subset / "selected.json").read_text())["student"] \
        if (Path("models/student") / subset / "selected.json").exists() else "baseline"
    opt = Path("models/optimized") / subset

    candidates = [("teacher_lstm_keras_fp32", "keras", Path("models/teacher") / subset / "teacher_lstm.keras"),
                  (f"student_{tag}_keras_fp32", "keras", Path("models/student") / subset / f"student_{tag}.keras"),
                  ("student_tflite_fp32", "tflite", opt / "student_fp32.tflite"),
                  ("student_tflite_int8", "tflite", opt / "student_int8.tflite")]
    candidates += [(f"{p.stem}", "tflite", p) for p in sorted(opt.glob("student_pruned*_int8.tflite"))]

    result = {"subset": subset, "machine": machine_info(), "models": {}}
    print(f"Benchmarking on: {result['machine']['platform']} | {result['machine']['logical_cpus']} logical CPUs | "
          f"TF {result['machine']['tensorflow']} | 1 thread | warmup={warmup} runs={runs}")

    for name, kind, path in candidates:
        if not path.exists():
            print(f"  skip {name}: {path} not found")
            continue
        if kind == "tflite":
            reg = TFLiteRegressor(path, num_threads=1)
            stats = latency_stats(lambda i: reg.predict_one(X[i % len(X)]), warmup, runs)
            runtime, params = reg.runtime, None
        else:
            m = keras.models.load_model(path)
            xs = [tf.constant(X[i:i + 1]) for i in range(len(X))]
            stats = latency_stats(lambda i: m(xs[i % len(xs)], training=False).numpy(), warmup, runs)
            runtime, params = "tensorflow-keras", int(m.count_params())
        mem = measure_memory(kind, str(path))
        result["models"][name] = {"file": str(path), "file_bytes": path.stat().st_size, "runtime": runtime,
                                  "params": params, "latency": stats, "memory": mem}
        print(f"  {name:32s} {path.stat().st_size / 1024:8.1f} KB  mean={stats['mean_ms']:.3f} ms  "
              f"median={stats['median_ms']:.3f}  p95={stats['p95_ms']:.3f}  "
              f"RSS delta={mem.get('model_delta_mb', 'n/a')} MB  [{runtime}]")

    # preprocessing latency (raw rows of the last `window` cycles -> normalized window), measured separately
    raw_dir = cfg["data"]["raw_dir"]
    test_df = load_subset(subset, raw_dir, cfg["data"]["rul_cap"]).test
    pre = Preprocessor.load(proc / "preprocessor.joblib")
    eng = test_df[test_df["engine_id"] == test_df["engine_id"].iloc[0]].tail(window)

    def prep(_):
        make_windows(pre.transform(eng), pre.feature_cols_, window, None, last_only=True)

    result["preprocessing"] = latency_stats(prep, warmup, runs)
    result["preprocessing"]["note"] = f"transform + window of the last {window} raw rows of one engine"
    p = result["preprocessing"]
    print(f"  preprocessing (separate): mean={p['mean_ms']:.3f} ms median={p['median_ms']:.3f} p95={p['p95_ms']:.3f}")

    out = Path("reports/benchmarks") / f"edge_benchmark_{subset}.json"
    out.write_text(json.dumps(result, indent=2))
    print(f"saved: {out}")


if __name__ == "__main__":
    main()
