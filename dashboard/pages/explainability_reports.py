"""Explainability & Reports: why the model says what it says, plus downloadable diagnostics."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard import analytics as an
from dashboard import data, report, theme

C = theme.C
profile = st.session_state.get("profile", "int8")
theme.page_header("Explainability & Reports", "See which channels move the estimate, read a plain-language "
                  "explanation built from those numbers, and export a diagnostic report.")

missing = data.missing_artifacts()
if missing:
    theme.setup_needed(missing)
    st.stop()

ctx, av = data.context(), data.cfg()["anomaly_view"]
eid = st.selectbox("Engine", data.engine_ids(), format_func=lambda i: f"Engine {i}", key="exp_engine")
raw, norm = data.raw_engine(eid), data.norm_engine(eid)
res = data.predictor(profile).predict_engine(raw)
rul, cycle = res["rul_cycles"], res["cycle"]
status = data.classify(rul)
base, cost = data.attribution(eid, profile)
z, fl = data.deviation(norm)
chans = an.affected_channels(z.iloc[-1], float(av["z_threshold"]))
text = an.explanation_text(eid, cycle, rul, status, cost, chans, float(av["z_threshold"]))
data.log_prediction({"engine_id": eid, "cycle": cycle, "rul_pred": round(rul, 2), "status": status,
                     "inference_ms": round(res["inference_ms"] + res["preprocess_ms"], 3),
                     "profile": data.PROFILES[profile][0], "source": "report"})

tab1, tab2 = st.tabs(["Explainability", "History and downloads"])

with tab1:
    theme.note("<b>How these attributions are made.</b> Each channel in the last 50 cycles is replaced by its "
               "early-life value and the deployed model is re-run; the change in predicted RUL is that channel's "
               "contribution. This occlusion method works directly on the model that is scoring the engines "
               f"(currently <b>{data.PROFILES[profile][0]}</b>). It is not SHAP, and it describes the model's "
               "behaviour, not the physical cause of wear.")
    l, r = st.columns([3, 2])
    with l:
        theme.section("Sensor contribution", f"engine {eid}, cycle {cycle}")
        s = cost.sort_values()
        f = go.Figure(go.Bar(
            y=[an.sensor_short(c) for c in s.index], x=s.values, orientation="h",
            marker_color=[C["red"] if v > 0 else C["cyan"] for v in s.values],
            hovertemplate="%{y}: %{x:+.2f} cycles<extra></extra>"))
        theme.style_fig(f, 420, legend=False)
        f.update_layout(hovermode="closest")
        f.update_xaxes(title="Cycles of RUL this channel costs (+) or adds (−) vs its early-life value")
        st.plotly_chart(f, use_container_width=True, config={"displayModeBar": False})
    with r:
        theme.section("Explanation")
        st.markdown("<div class='ag-card'>" + "".join(f"<p style='margin:.2rem 0 .7rem'>{theme.esc(t)}</p>" for t in text)
                    + "</div>", unsafe_allow_html=True)
    theme.section("Feature importance across the fleet", "mean absolute contribution at each engine's latest cycle")
    imp = data.fleet_importance(profile)
    f2 = go.Figure(go.Bar(x=[an.sensor_short(c) for c in imp.index], y=imp.values, marker_color=C["cyan"],
                          hovertemplate="%{x}: %{y:.2f} cycles<extra></extra>"))
    theme.style_fig(f2, 300, legend=False)
    f2.update_layout(hovermode="closest")
    f2.update_yaxes(title="Mean |contribution| (cycles)")
    st.plotly_chart(f2, use_container_width=True, config={"displayModeBar": False})

    theme.section("Anomaly explanation", "deviation from early-life behaviour at the latest cycle")
    zl = z.iloc[-1].sort_values(key=lambda v: -v.abs()).head(10)
    f3 = go.Figure(go.Bar(y=[an.sensor_short(c) for c in zl.index], x=zl.values, orientation="h",
                          marker_color=[C["amber"] if abs(v) >= float(av["z_threshold"]) else C["line"] for v in zl.values]))
    f3.add_vline(x=float(av["z_threshold"]), line=dict(color=C["muted"], dash="dot"))
    f3.add_vline(x=-float(av["z_threshold"]), line=dict(color=C["muted"], dash="dot"))
    theme.style_fig(f3, 330, legend=False)
    f3.update_layout(hovermode="closest")
    f3.update_yaxes(autorange="reversed")
    f3.update_xaxes(title="Smoothed deviation (σ of early-life behaviour)")
    st.plotly_chart(f3, use_container_width=True, config={"displayModeBar": False})
    st.caption("A deviation is not proof of failure: wear moves many channels together over an engine's life.")

with tab2:
    theme.section("Health history", f"engine {eid}")
    tr = data.engine_trace(eid, profile)
    if len(tr):
        f = go.Figure()
        f.add_scatter(x=tr["cycle"], y=tr["rul_ref"], name="Dataset reference (capped)", mode="lines",
                      line=dict(color=C["muted"], dash="dot", width=1.5))
        f.add_scatter(x=tr["cycle"], y=tr["rul_pred"], name="Predicted RUL", mode="lines",
                      line=dict(color=C["cyan"], width=3))
        theme.style_fig(f, 300)
        f.update_xaxes(title="Cycle")
        f.update_yaxes(title="RUL (cycles)", rangemode="tozero")
        st.plotly_chart(f, use_container_width=True, config={"displayModeBar": False})
    theme.section("Prediction history", "predictions made in this browser session")
    hist = data.history_frame()
    only = st.toggle("Only this engine", value=True)
    show = hist[hist["engine_id"] == eid] if only else hist
    st.dataframe(show.iloc[::-1], hide_index=True, use_container_width=True, height=280)

    theme.section("Downloads")
    ref = float(ctx["rul_test"].loc[eid])
    info = {"engine_id": eid, "cycle": cycle, "rul": rul, "status_label": theme.STATUS_TEXT[status],
            "thresholds": data.thresholds(), "rul_cap": data.rul_cap(), "profile": data.PROFILES[profile][0],
            "runtime": res["runtime"], "inference_ms": res["inference_ms"] + res["preprocess_ms"],
            "timestamp": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"), "subset": data.subset_name(),
            "ref_rul": ref, "deviation": {"flag": bool(fl["flag"].iloc[-1]), "n_channels": int(fl["n_channels"].iloc[-1]),
                                          "channels": [(an.sensor_short(c), v) for c, v in chans]},
            "attribution": cost.rename(index=an.sensor_short), "explanation": text, "trace": tr,
            "history": hist[hist["engine_id"] == eid]}
    d1, d2, d3 = st.columns(3)
    d1.download_button("Diagnostic report (PDF)", report.build_pdf(info), file_name=f"aeroguard_engine_{eid}_report.pdf",
                       mime="application/pdf", use_container_width=True)
    d2.download_button("Prediction history (CSV)", report.history_csv(hist), file_name="aeroguard_prediction_history.csv",
                       mime="text/csv", use_container_width=True, disabled=hist.empty)
    d3.download_button("Engine trend (CSV)", report.history_csv(tr), file_name=f"aeroguard_engine_{eid}_trend.csv",
                       mime="text/csv", use_container_width=True, disabled=tr.empty)
theme.footer()
