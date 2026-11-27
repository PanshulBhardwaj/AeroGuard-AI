"""Engine Monitoring: one engine in detail."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard import analytics as an
from dashboard import data, theme

C, SC = theme.C, theme.STATUS_COLOR
profile = st.session_state.get("profile", "int8")
theme.page_header("Engine Monitoring", "Latest recorded state of one engine, scored by the on-device model.")

missing = data.missing_artifacts()
if missing:
    theme.setup_needed(missing)
    st.stop()

ids = data.engine_ids()
eid = st.selectbox("Engine", ids, format_func=lambda i: f"Engine {i}", key="mon_engine")

raw, norm = data.raw_engine(eid), data.norm_engine(eid)
res = data.predictor(profile).predict_engine(raw)
rul, cycle = res["rul_cycles"], res["cycle"]
status = data.classify(rul)
hmin, amax = data.thresholds()
z, flags = data.deviation(norm)
av = data.cfg()["anomaly_view"]
dev = bool(flags["flag"].iloc[-1])
chans = an.affected_channels(z.iloc[-1], float(av["z_threshold"]))
now = pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")
data.log_prediction({"engine_id": eid, "cycle": cycle, "rul_pred": round(rul, 2), "status": status,
                     "inference_ms": round(res["inference_ms"] + res["preprocess_ms"], 3),
                     "profile": data.PROFILES[profile][0], "source": "monitoring"})

if cycle < data.window_len():
    theme.note(f"This engine has only {cycle} recorded cycles; the model expects {data.window_len()}, so the "
               "window is padded with its first reading. Treat this estimate with extra caution.", "warn")

g, k = st.columns([2, 3])
with g:
    st.markdown(f"<div class='ag-card'><h4>Predicted remaining life {theme.pill(status)}</h4>", unsafe_allow_html=True)
    st.plotly_chart(theme.rul_gauge(rul, hmin, amax, data.rul_cap()), use_container_width=True,
                    config={"displayModeBar": False})
    st.markdown("</div>", unsafe_allow_html=True)
with k:
    r1 = st.columns(2)
    r1[0].markdown(theme.kpi("Current cycle", cycle, sub="latest recorded cycle"), unsafe_allow_html=True)
    hi = an.health_index(rul, data.rul_cap())
    r1[1].markdown(theme.kpi("Health indicator", f"{hi:.0f}", "%", f"predicted RUL ÷ {data.rul_cap():g}-cycle ceiling",
                             SC[status]), unsafe_allow_html=True)
    st.write("")
    r2 = st.columns(2)
    dev_txt = "Deviation flagged" if dev else "Within early-life range"
    r2[0].markdown(theme.kpi("Anomaly status", dev_txt, sub=f"{int(flags['n_channels'].iloc[-1])} channel(s) beyond "
                             f"{av['z_threshold']:g}σ", color=C["amber"] if dev else C["green"]),
                   unsafe_allow_html=True)
    r2[1].markdown(theme.kpi("Last prediction", now.split()[1], sub=f"{now.split()[0]} · "
                             f"{res['inference_ms'] + res['preprocess_ms']:.2f} ms on this machine"),
                   unsafe_allow_html=True)
    st.write("")
    ref = float(data.context()["rul_test"].loc[eid])
    st.markdown(f"<div class='ag-card'><dl class='ag-kv'><dt>Model</dt><dd>{data.PROFILES[profile][0]} "
                f"({res['runtime']})</dd><dt>Dataset reference RUL</dt><dd>{ref:.0f} cycles "
                f"(NASA-provided label, for comparison only)</dd><dt>Prediction error</dt>"
                f"<dd>{rul - ref:+.1f} cycles</dd></dl></div>", unsafe_allow_html=True)

theme.section("Degradation trend", "model estimate recomputed at every cycle that has a full window")
tr = data.engine_trace(eid, profile)
if tr.empty:
    theme.note("Not enough cycles for a full model window, so no trend can be drawn for this engine.", "warn")
else:
    f = go.Figure()
    f.add_hrect(y0=0, y1=amax, fillcolor=C["red"], opacity=.08, line_width=0)
    f.add_hrect(y0=amax, y1=hmin, fillcolor=C["amber"], opacity=.07, line_width=0)
    f.add_hrect(y0=hmin, y1=max(data.rul_cap(), tr["rul_pred"].max()) + 5, fillcolor=C["green"], opacity=.06, line_width=0)
    f.add_scatter(x=tr["cycle"], y=tr["rul_ref"], name="Dataset reference (capped)", mode="lines",
                  line=dict(color=C["muted"], dash="dot", width=1.5))
    f.add_scatter(x=tr["cycle"], y=tr["rul_pred"], name="Predicted RUL", mode="lines",
                  line=dict(color=C["cyan"], width=3))
    fl = tr[tr["dev_flag"] == True]  # noqa: E712
    if len(fl):
        f.add_scatter(x=fl["cycle"], y=[0] * len(fl), mode="markers", name="Deviation flagged",
                      marker=dict(symbol="triangle-up", color=C["amber"], size=8))
    theme.style_fig(f, 360)
    f.update_xaxes(title="Cycle")
    f.update_yaxes(title="RUL (cycles)", rangemode="tozero")
    st.plotly_chart(f, use_container_width=True, config={"displayModeBar": False})

left, right = st.columns([3, 2])
with left:
    theme.section("Sensor readings", "latest cycle; trend = last 50 cycles")
    cols = [c for c in data.context()["features"]]
    tail = raw.tail(50)
    rows = []
    for j, c in enumerate(cols):
        rows.append({"Channel": an.sensor_short(c), "Description": an.SENSOR_INFO.get(c, ("", c))[1],
                     "Latest": float(raw[c].iloc[-1]), "Δ vs early life (σ)": float(z[c].iloc[-1]),
                     "Trend": tail[c].tolist()})
    df = pd.DataFrame(rows)
    st.dataframe(df, hide_index=True, use_container_width=True, height=420, column_config={
        "Latest": st.column_config.NumberColumn(format="%.3f"),
        "Δ vs early life (σ)": st.column_config.NumberColumn(format="%+.1f"),
        "Trend": st.column_config.LineChartColumn("Trend", width="medium")})
with right:
    theme.section("Anomaly status")
    if dev:
        body = "".join(f"<li>{an.sensor_long(c)}: <b>{v:+.1f}σ</b></li>" for c, v in chans)
        theme.note(f"<b>Deviation flagged.</b> These channels differ most from early-life behaviour:"
                   f"<ul style='margin:.4rem 0 0 1.1rem'>{body}</ul>"
                   "This is a statistical signal, <b>not proof of a fault</b>. Wear over a run-to-failure "
                   "life naturally moves many channels.", "warn")
    else:
        theme.note("No cluster of channels is outside early-life behaviour at the latest cycle.", "ok")
    st.caption(f"Rule: ≥ {av['min_channels']} channels with smoothed |z| ≥ {av['z_threshold']:g} "
               f"(baseline = first {av['baseline_cycles']} cycles of every training engine).")
theme.footer()
