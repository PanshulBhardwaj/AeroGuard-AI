"""Phase 6/7: build the optimization report (Markdown + JSON) from MEASURED result files only.

Run:  python -m src.optimization.report [--subset FD001]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

B = Path("reports/benchmarks")


def _load(name):
    p = B / name
    return json.loads(p.read_text()) if p.exists() else None


def _chg(new, old):
    return f"{100.0 * (new - old) / old:+.1f}%" if old else "n/a"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", default="FD001")
    s = ap.parse_args().subset.upper()
    q, bench, pr = _load(f"quantization_{s}.json"), _load(f"edge_benchmark_{s}.json"), _load(f"pruning_{s}.json")
    teacher = _load(f"teacher_{s}_metrics.json")
    if not q:
        raise SystemExit("Run python -m src.optimization.quantization first.")
    tag = q["student_tag"]
    student = _load(f"student_{tag}_{s}_metrics.json")
    base, dist = _load(f"student_baseline_{s}_metrics.json"), _load(f"student_distilled_{s}_metrics.json")
    L = [f"# AeroGuard AI - optimization report ({s})", "",
         "All numbers below are measured by the project's own scripts; nothing is hand-entered.", ""]

    f32, i8 = q["fp32"]["test_true_rul"], q["int8"]["test_true_rul"]
    f32v, i8v = q["fp32"]["val_capped_rul"], q["int8"]["val_capped_rul"]
    L += [f"## FP32 vs INT8 (student = `{tag}`, TFLite)", "", "| Metric | FP32 | INT8 | Change |", "|---|---|---|---|",
          f"| Model size (KB) | {q['fp32_tflite_bytes'] / 1024:.1f} | {q['int8_tflite_bytes'] / 1024:.1f} | {_chg(q['int8_tflite_bytes'], q['fp32_tflite_bytes'])} |"]
    for label, a, b in (("Test RMSE (true RUL)", f32["rmse"], i8["rmse"]), ("Test MAE", f32["mae"], i8["mae"]),
                        ("Test R2", f32["r2"], i8["r2"]), ("Test NASA score", f32["nasa_score"], i8["nasa_score"]),
                        ("Val RMSE (capped RUL)", f32v["rmse"], i8v["rmse"])):
        L.append(f"| {label} | {a:.3f} | {b:.3f} | {_chg(b, a)} |")
    if bench:
        m32, m8 = bench["models"].get("student_tflite_fp32"), bench["models"].get("student_tflite_int8")
        if m32 and m8:
            for k, lab in (("mean_ms", "Latency mean (ms)"), ("median_ms", "Latency median (ms)"), ("p95_ms", "Latency p95 (ms)")):
                L.append(f"| {lab} | {m32['latency'][k]:.3f} | {m8['latency'][k]:.3f} | {_chg(m8['latency'][k], m32['latency'][k])} |")
            a, b = m32["memory"].get("model_delta_mb"), m8["memory"].get("model_delta_mb")
            if a is not None and b is not None:
                L.append(f"| Memory: RSS delta from model (MB) | {a} | {b} | {_chg(b, a)} |")
    c = q["fp32_vs_int8_test"]
    i = q["inspect_int8"]
    L += ["", f"INT8 vs FP32 predictions on the test set: mean |diff| = {c['mean_abs_diff_cycles']:.2f} cycles, "
          f"max |diff| = {c['max_abs_diff_cycles']:.2f}, correlation = {c['correlation']:.4f}.", "",
          f"Exported INT8 file: input `{i['input_dtype']}`, output `{i['output_dtype']}`, conv/dense weight tensors "
          f"`{i['weight_dtypes_of_conv_dense_ops']}`, ops `{i['ops']}`. All conv/dense weights INT8: "
          f"**{i['all_conv_dense_weights_int8']}**.", ""]

    if teacher and student:
        L += ["## Teacher vs student", "", "| Model | Test RMSE | Test MAE | Test R2 | NASA | Params | Train time (s) | File (KB, Keras) |",
              "|---|---|---|---|---|---|---|---|"]
        rows = [("Teacher LSTM", teacher)] + [(n, d) for n, d in (("Student baseline", base), ("Student distilled", dist)) if d]
        for n, d in rows:
            r = d["test_true_rul"]
            L.append(f"| {n} | {r['rmse']:.2f} | {r['mae']:.2f} | {r['r2']:.3f} | {r['nasa_score']:.0f} | {d['params']:,} | "
                     f"{d['train_seconds']} | {d['model_file_bytes'] / 1024:.1f} |")
        L.append("")

    if bench:
        L += ["## Edge latency and memory", "", f"Machine: {bench['machine']['platform']}, {bench['machine']['logical_cpus']} logical CPUs, "
              f"{bench['machine'].get('ram_gb', '?')} GB RAM, TensorFlow {bench['machine']['tensorflow']}, 1 inference thread. "
              "Single-window inference, warm-up discarded.", "",
              "| Model | Runtime | Size (KB) | Mean (ms) | Median (ms) | p95 (ms) | RSS delta (MB) |", "|---|---|---|---|---|---|---|"]
        for n, m in bench["models"].items():
            l = m["latency"]
            L.append(f"| {n} | {m['runtime']} | {m['file_bytes'] / 1024:.1f} | {l['mean_ms']:.3f} | {l['median_ms']:.3f} | "
                     f"{l['p95_ms']:.3f} | {m['memory'].get('model_delta_mb', 'n/a')} |")
        p = bench["preprocessing"]
        L += ["", f"Preprocessing (timed separately): mean {p['mean_ms']:.3f} ms, median {p['median_ms']:.3f}, p95 {p['p95_ms']:.3f}.",
              "These latencies were measured on the machine above only; they are not claims about Raspberry Pi or any other device.", ""]

    if pr:
        u = pr["unpruned_int8_reference"]
        L += ["## Pruning (unstructured magnitude pruning + fine-tuning, then INT8)", "",
              "Sparsity is not storage reduction: dense `.tflite` files store every zero, so only the gzip column can shrink.", "",
              "| Sparsity | Zero weights | INT8 file (KB) | INT8 gzip (KB) | INT8 test RMSE | vs unpruned RMSE |", "|---|---|---|---|---|---|",
              f"| 0% (reference) | 0 | {u['int8_bytes'] / 1024:.1f} | {u['int8_gzip_bytes'] / 1024:.1f} | {u['test_true_rul']['rmse']:.2f} | - |"]
        for r in pr["runs"]:
            L.append(f"| {r['target_sparsity'] * 100:.0f}% (actual {r['sparsity'] * 100:.1f}%) | {r['zero_weights']:,} | "
                     f"{r['int8_tflite_bytes'] / 1024:.1f} | {r['int8_tflite_gzip_bytes'] / 1024:.1f} | "
                     f"{r['int8_test_true_rul']['rmse']:.2f} | {_chg(r['int8_test_true_rul']['rmse'], u['test_true_rul']['rmse'])} |")
        L.append("")

    out = B / f"optimization_report_{s}.md"
    out.write_text("\n".join(L))
    (B / f"optimization_report_{s}.json").write_text(json.dumps(
        {"quantization": q, "benchmark": bench, "pruning": pr, "teacher": teacher, "student": student}, indent=2))
    print("\n".join(L))
    print(f"\nsaved: {out}")


if __name__ == "__main__":
    main()
