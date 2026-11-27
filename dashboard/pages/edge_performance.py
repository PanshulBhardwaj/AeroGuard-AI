"""Edge AI Performance: every number on this page is read from reports/benchmarks/*.json."""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard import data, theme

C = theme.C
theme.page_header("Edge AI Performance", "Measured results for the compressed student model. Nothing here is typed "
                  "in by hand; it is loaded from the benchmark files your pipeline wrote.")

quant = data.load_json("quantization_{s}.json")
bench = data.load_json("edge_benchmark_{s}.json")
teacher = data.load_json("teacher_{s}_metrics.json")
sb = data.load_json("student_baseline_{s}_metrics.json")
sd = data.load_json("student_distilled_{s}_metrics.json")
prune = data.load_json("pruning_{s}.json")

need = {"quantization_{s}.json": (quant, "python -m src.optimization.quantization"),
        "edge_benchmark_{s}.json": (bench, "python -m src.edge.benchmark"),
        "teacher_{s}_metrics.json": (teacher, "python -m src.training.train_teacher"),
        "pruning_{s}.json": (prune, "python -m src.optimization.pruning")}
gaps = [f"reports/benchmarks/{k.format(s=data.subset_name())}  →  {cmd}" for k, (v, cmd) in need.items() if v is None]
if gaps:
    theme.setup_needed(gaps)


def kb(b):
    return f"{b / 1024:.1f}"


def pretty(name: str) -> str:
    if name == "teacher_lstm_keras_fp32":
        return "Teacher LSTM · Keras FP32"
    if name == "student_tflite_fp32":
        return "Student · TFLite FP32"
    if name == "student_tflite_int8":
        return "Student · TFLite INT8"
    if m := re.fullmatch(r"student_pruned(\d+)_int8", name):
        return f"Student pruned {m.group(1)}% · TFLite INT8"
    if m := re.fullmatch(r"student_(\w+)_keras_fp32", name):
        return f"Student ({m.group(1)}) · Keras FP32"
    return name


# ------------------------------------------------------------------------- machine + verdict
if bench:
    m = bench["machine"]
    gpu = ", ".join(m.get("gpus") or []) or "none used"
    st.markdown(
        f"<div class='ag-card'><h4>Measured on</h4><dl class='ag-kv'>"
        f"<dt>System</dt><dd>{theme.esc(m.get('platform', '?'))}</dd>"
        f"<dt>Processor</dt><dd>{theme.esc(m.get('processor', '?'))} · {m.get('physical_cpus', '?')} physical / "
        f"{m.get('logical_cpus', '?')} logical cores · {m.get('ram_gb', '?')} GB RAM</dd>"
        f"<dt>Runtime</dt><dd>Python {m.get('python', '?')} · TensorFlow {m.get('tensorflow', '?')} · "
        f"{m.get('inference_threads', 1)} inference thread · GPU: {theme.esc(gpu)}</dd>"
        f"<dt>Protocol</dt><dd>{bench['models'][next(iter(bench['models']))]['latency']['warmup']} warm-up runs "
        f"discarded, then {bench['models'][next(iter(bench['models']))]['latency']['runs']} timed single-window "
        f"inferences per model</dd></dl></div>", unsafe_allow_html=True)
    st.caption("These numbers describe this machine only. They say nothing about a Raspberry Pi, phone or "
               "microcontroller.")

    mi, mf = bench["models"].get("student_tflite_int8"), bench["models"].get("student_tflite_fp32")
    if mi and mf:
        a, b = mi["latency"], mf["latency"]
        ratio = b["median_ms"] / a["median_ms"]
        if a["median_ms"] < b["median_ms"] and a["mean_ms"] < b["mean_ms"]:
            theme.note(f"On this machine INT8 is <b>faster</b> than FP32: median {a['median_ms']:.3f} ms vs "
                       f"{b['median_ms']:.3f} ms ({ratio:.2f}×).", "ok")
        else:
            theme.note(f"On this machine INT8 is <b>not faster</b> than FP32: median {a['median_ms']:.3f} ms vs "
                       f"{b['median_ms']:.3f} ms (mean {a['mean_ms']:.3f} vs {b['mean_ms']:.3f} ms). Desktop CPUs "
                       "often run FP32 kernels as fast as INT8; the benefit of INT8 here is size, and speed may "
                       "differ on edge hardware.", "warn")

# ------------------------------------------------------------------------------------- size
if quant:
    theme.section("Model size", "TFLite files exported from the same trained student")
    c = st.columns(4)
    c[0].markdown(theme.kpi("FP32 model", kb(quant["fp32_tflite_bytes"]), "KB"), unsafe_allow_html=True)
    c[1].markdown(theme.kpi("INT8 model", kb(quant["int8_tflite_bytes"]), "KB", color=C["cyan"]), unsafe_allow_html=True)
    c[2].markdown(theme.kpi("Compression", f"{quant['size_reduction_pct']:.1f}", "%", "INT8 vs FP32 file size",
                            C["green"]), unsafe_allow_html=True)
    tb = (teacher or {}).get("model_file_bytes")
    c[3].markdown(theme.kpi("Teacher (Keras)", kb(tb) if tb else "n/a", "KB" if tb else "", "for reference"),
                  unsafe_allow_html=True)

# ---------------------------------------------------------------------------------- latency
if bench:
    theme.section("Latency and memory", "single-window inference, one thread")
    rows = []
    for name, v in bench["models"].items():
        L, M = v["latency"], v.get("memory", {})
        rows.append({"Model": pretty(name), "Runtime": v["runtime"], "File (KB)": v["file_bytes"] / 1024,
                     "Mean (ms)": L["mean_ms"], "Median (ms)": L["median_ms"], "p95 (ms)": L["p95_ms"],
                     "Memory Δ (MB)": M.get("model_delta_mb"), "Params": v.get("params")})
    lat = pd.DataFrame(rows)
    left, right = st.columns([3, 2])
    with left:
        f = go.Figure()
        for col, colr in (("Mean (ms)", C["cyan"]), ("Median (ms)", "#A78BFA"), ("p95 (ms)", C["amber"])):
            f.add_bar(x=lat["Model"], y=lat[col], name=col, marker_color=colr)
        f.update_layout(barmode="group", bargap=.25)
        theme.style_fig(f, 340)
        f.update_yaxes(title="Latency (ms)")
        st.plotly_chart(f, use_container_width=True, config={"displayModeBar": False})
    with right:
        mm = lat.dropna(subset=["Memory Δ (MB)"])
        f2 = go.Figure(go.Bar(y=mm["Model"], x=mm["Memory Δ (MB)"], orientation="h", marker_color=C["cyan"]))
        theme.style_fig(f2, 340, legend=False)
        f2.update_xaxes(title="Process memory added by model (MB)")
        f2.update_yaxes(autorange="reversed")
        f2.update_layout(hovermode="closest")
        st.plotly_chart(f2, use_container_width=True, config={"displayModeBar": False})
    st.dataframe(lat, hide_index=True, use_container_width=True, column_config={
        "File (KB)": st.column_config.NumberColumn(format="%.1f"),
        "Mean (ms)": st.column_config.NumberColumn(format="%.3f"),
        "Median (ms)": st.column_config.NumberColumn(format="%.3f"),
        "p95 (ms)": st.column_config.NumberColumn(format="%.3f"),
        "Memory Δ (MB)": st.column_config.NumberColumn(format="%.1f"),
        "Params": st.column_config.NumberColumn(format="%d")})
    pp = bench.get("preprocessing")
    if pp:
        st.caption(f"Preprocessing is timed separately: mean {pp['mean_ms']:.3f} ms, median {pp['median_ms']:.3f} ms, "
                   f"p95 {pp['p95_ms']:.3f} ms ({pp.get('note', '')}).")

# -------------------------------------------------------------------- params + accuracy
theme.section("Teacher vs student", "accuracy on the NASA test engines (true RUL), lower RMSE / MAE / score is better")
acc = []


def add(label, rep, params=None, size=None):
    if rep:
        acc.append({"Model": label, "Params": params, "File (KB)": size / 1024 if size else None,
                    "RMSE": rep["rmse"], "MAE": rep["mae"], "R²": rep["r2"], "NASA score": rep["nasa_score"]})


if teacher:
    add("Teacher LSTM · Keras", teacher["test_true_rul"], teacher.get("params"), teacher.get("model_file_bytes"))
for lbl, j in (("Student baseline · Keras", sb), ("Student distilled · Keras", sd)):
    if j:
        add(lbl, j["test_true_rul"], j.get("params"), j.get("model_file_bytes"))
if quant:
    add("Student · TFLite FP32", quant["fp32"]["test_true_rul"], None, quant["fp32_tflite_bytes"])
    add("Student · TFLite INT8", quant["int8"]["test_true_rul"], None, quant["int8_tflite_bytes"])
if acc:
    a = pd.DataFrame(acc)
    st.dataframe(a, hide_index=True, use_container_width=True, column_config={
        "Params": st.column_config.NumberColumn(format="%d"), "File (KB)": st.column_config.NumberColumn(format="%.1f"),
        "RMSE": st.column_config.NumberColumn(format="%.2f"), "MAE": st.column_config.NumberColumn(format="%.2f"),
        "R²": st.column_config.NumberColumn(format="%.3f"), "NASA score": st.column_config.NumberColumn(format="%.0f")})
    if teacher and quant:
        pt = teacher.get("params")
        if pt and sb and sb.get("params"):
            st.caption(f"The student has {sb['params']:,} parameters versus {pt:,} for the teacher "
                       f"({100 * (1 - sb['params'] / pt):.1f}% fewer).")

if quant:
    theme.section("What INT8 quantization changed", "FP32 vs INT8 predictions on the test windows")
    q, d = quant["fp32_vs_int8_test"], None
    r32, r8 = quant["fp32"]["test_true_rul"], quant["int8"]["test_true_rul"]
    c = st.columns(4)
    c[0].markdown(theme.kpi("RMSE change", f"{r8['rmse'] - r32['rmse']:+.2f}", "cycles",
                            f"{r32['rmse']:.2f} → {r8['rmse']:.2f}"), unsafe_allow_html=True)
    c[1].markdown(theme.kpi("Mean |difference|", f"{q['mean_abs_diff_cycles']:.2f}", "cycles",
                            "between FP32 and INT8 predictions"), unsafe_allow_html=True)
    c[2].markdown(theme.kpi("Max |difference|", f"{q['max_abs_diff_cycles']:.1f}", "cycles", "worst single window"),
                  unsafe_allow_html=True)
    c[3].markdown(theme.kpi("Correlation", f"{q['correlation']:.4f}", "", "FP32 vs INT8"), unsafe_allow_html=True)

if prune:
    theme.section("Pruning", "unstructured weight pruning, fine-tuned, then INT8-quantized")
    u = prune["unpruned_int8_reference"]
    rows = [{"Variant": "Unpruned INT8 (reference)", "Sparsity (%)": 0.0, "INT8 file (KB)": u["int8_bytes"] / 1024,
             "INT8 gzip (KB)": u["int8_gzip_bytes"] / 1024, "Test RMSE": u["test_true_rul"]["rmse"],
             "Test MAE": u["test_true_rul"]["mae"], "NASA score": u["test_true_rul"]["nasa_score"]}]
    for r in prune["runs"]:
        t = r["int8_test_true_rul"]
        rows.append({"Variant": f"Pruned {int(round(r['target_sparsity'] * 100))}%", "Sparsity (%)": r["sparsity"] * 100,
                     "INT8 file (KB)": r["int8_tflite_bytes"] / 1024, "INT8 gzip (KB)": r["int8_tflite_gzip_bytes"] / 1024,
                     "Test RMSE": t["rmse"], "Test MAE": t["mae"], "NASA score": t["nasa_score"]})
    pr = pd.DataFrame(rows)
    left, right = st.columns([2, 3])
    with left:
        f = go.Figure()
        f.add_scatter(x=pr["Sparsity (%)"], y=pr["Test RMSE"], mode="lines+markers", name="Test RMSE",
                      line=dict(color=C["cyan"], width=3), marker=dict(size=9))
        theme.style_fig(f, 300, legend=False)
        f.update_xaxes(title="Sparsity (%)")
        f.update_yaxes(title="Test RMSE (cycles)")
        st.plotly_chart(f, use_container_width=True, config={"displayModeBar": False})
    with right:
        st.dataframe(pr, hide_index=True, use_container_width=True, column_config={
            c: st.column_config.NumberColumn(format="%.1f" if "KB" in c or "Sparsity" in c else "%.2f")
            for c in pr.columns if c != "Variant"})
    st.caption("Unstructured pruning zeroes weights but does not shrink the raw .tflite file; only the compressed "
               "(gzip) size can fall. Compare the two size columns before claiming a saving.")
theme.footer()
