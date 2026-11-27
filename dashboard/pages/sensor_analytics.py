"""Sensor Analytics: compare channels across engines."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from dashboard import analytics as an
from dashboard import data, theme
from src.data.loader import OP_COLS, SENSOR_COLS

C = theme.C
theme.page_header("Sensor Analytics", "Real C-MAPSS telemetry. Pick engines and channels, smooth them, and see "
                  "where a channel departs from early-life behaviour.")

missing = data.missing_artifacts()
if missing:
    theme.setup_needed(missing)
    st.stop()

ctx, av = data.context(), data.cfg()["anomaly_view"]
feats = ctx["features"]
all_cols = [c for c in OP_COLS + SENSOR_COLS]

c1, c2, c3 = st.columns([2, 3, 2])
with c1:
    engines = st.multiselect("Engines (up to 4)", data.engine_ids(), default=data.engine_ids()[:2],
                             max_selections=4, format_func=lambda i: f"Engine {i}")
with c2:
    group = st.radio("Channel type", an.GROUPS, horizontal=True, format_func=str.capitalize, key="sa_group")
    options = an.sensors_in_group(group, all_cols)
    sensors = st.multiselect("Channels (up to 5)", options, default=([c for c in options if c in feats] or options)[:3],
                             max_selections=5, format_func=an.sensor_long, key=f"sa_sens_{group}")
with c3:
    roll = st.slider("Rolling average (cycles)", 1, 30, 10)
    mode = st.radio("Scale", ["Raw units", "σ from early life"], horizontal=True)
    markers = st.toggle("Anomaly markers", value=True,
                        help="Marks cycles where the channel itself is beyond the z threshold while the engine "
                             "is flagged. A marker is a statistical deviation, not proof of a fault.")

if not engines or not sensors:
    theme.note("Choose at least one engine and one channel.")
    st.stop()
use_z = mode.startswith("σ")
if use_z:
    unavailable = [s for s in sensors if s not in feats]
    if unavailable:
        theme.note("Not shown in σ scale because the model does not use them (constant or operating setting): "
                   + ", ".join(an.sensor_short(s) for s in unavailable), "warn")
        sensors = [s for s in sensors if s in feats]
        if not sensors:
            st.stop()

fig = make_subplots(rows=len(sensors), cols=1, shared_xaxes=True, vertical_spacing=.06,
                    subplot_titles=[an.sensor_long(s) for s in sensors])
for ei, eid in enumerate(engines):
    color = theme.SERIES[ei % len(theme.SERIES)]
    raw, norm = data.raw_engine(eid), data.norm_engine(eid)
    z, fl = data.deviation(norm)
    for si, s in enumerate(sensors, start=1):
        y = z[s] if use_z and s in z else raw[s]
        sm = y.rolling(roll, min_periods=1).mean()
        fig.add_scatter(x=raw["cycle"], y=y, mode="lines", line=dict(color=color, width=1), opacity=.28,
                        showlegend=False, hoverinfo="skip", row=si, col=1)
        fig.add_scatter(x=raw["cycle"], y=sm, mode="lines", name=f"Engine {eid}", line=dict(color=color, width=2.4),
                        legendgroup=str(eid), showlegend=(si == 1), row=si, col=1)
        if markers and s in z:
            hit = (z[s].abs() >= float(av["z_threshold"])) & fl["flag"]
            if hit.any():
                fig.add_scatter(x=raw["cycle"][hit], y=sm[hit], mode="markers", legendgroup=str(eid),
                                showlegend=False, marker=dict(symbol="diamond", size=7, color=C["amber"],
                                                              line=dict(color=C["bg"], width=1)),
                                hovertemplate="Deviation at cycle %{x}<extra></extra>", row=si, col=1)
theme.style_fig(fig, 250 * len(sensors) + 40)
for a in fig.layout.annotations:
    a.font = dict(color=C["muted"], size=13)
    a.x = 0
    a.xanchor = "left"
fig.update_xaxes(title_text="Cycle", row=len(sensors), col=1)
st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
if markers:
    st.caption(f"Amber diamonds: channel beyond {av['z_threshold']:g}σ of early-life behaviour "
               f"(smoothed over {av['smoothing_cycles']} cycles) while ≥ {av['min_channels']} channels deviate. "
               "These are deviations from early-life behaviour, not confirmed faults.")
theme.footer()
