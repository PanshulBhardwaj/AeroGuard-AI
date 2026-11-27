"""Overview: fleet health at a glance."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from dashboard import analytics as an
from dashboard import data, theme

C, SC = theme.C, theme.STATUS_COLOR
profile = st.session_state.get("profile", "int8")

missing = data.missing_artifacts()
if missing:
    theme.setup_needed(missing)
    st.stop()

fleet = data.fleet_table(profile)
counts = an.status_counts(fleet["status"])
label, sev = an.overall_status(counts)
hmin, amax = data.thresholds()
ep = data.predictor(profile)

st.markdown(
    f"""<div class="ag-hero"><div>
    <h1>AeroGuard AI</h1>
    <p>Remaining-useful-life monitoring for turbofan engines, running a compressed neural network
    locally instead of in the cloud.</p></div>
    <div style="text-align:right">{theme.pill(sev, label)}
    <div class="ag-muted" style="margin-top:.5rem;font-size:.88rem">{len(fleet)} engines · {data.subset_name()} test fleet</div>
    </div></div>""", unsafe_allow_html=True)

cols = st.columns(5)
cols[0].markdown(theme.kpi("Monitored engines", len(fleet), sub="latest recorded cycle of each", color=C["cyan"]),
                 unsafe_allow_html=True)
cols[1].markdown(theme.kpi("Healthy", counts["healthy"], sub=f"predicted RUL ≥ {hmin:g} cycles",
                           color=C["green"]), unsafe_allow_html=True)
cols[2].markdown(theme.kpi("Degrading", counts["degrading"], sub=f"{amax:g} – {hmin:g} cycles",
                           color=C["amber"]), unsafe_allow_html=True)
cols[3].markdown(theme.kpi("Needs attention", counts["attention"], sub=f"predicted RUL < {amax:g} cycles",
                           color=C["red"]), unsafe_allow_html=True)
cols[4].markdown(theme.kpi("Execution mode", "Edge" if profile == "int8" else "Reference",
                           sub=f"{data.PROFILES[profile][0].split('·')[1].strip()} · {ep.regressor.runtime}, local"),
                 unsafe_allow_html=True)

theme.section("Fleet field", "each tile is one engine, ordered from lowest to highest predicted RUL")
d = fleet.sort_values("rul_pred").reset_index(drop=True)
n = len(d)
ncol = int(np.ceil(np.sqrt(n * 1.8)))
nrow = int(np.ceil(n / ncol))
code = {"attention": 0, "degrading": 1, "healthy": 2}
z = np.full((nrow, ncol), np.nan)
txt = np.full((nrow, ncol), "", dtype=object)
hov = np.full((nrow, ncol), "", dtype=object)
for i, r in d.iterrows():
    y, x = divmod(i, ncol)
    z[y, x] = code[r["status"]]
    txt[y, x] = str(int(r["engine_id"]))
    flag = "<br>Deviation flag: yes" if r["dev_flag"] else ""
    hov[y, x] = (f"<b>Engine {int(r['engine_id'])}</b><br>Cycle {int(r['cycle'])}<br>"
                 f"Predicted RUL {r['rul_pred']:.0f} cycles<br>{theme.STATUS_TEXT[r['status']]}{flag}")
fig = go.Figure(go.Heatmap(
    z=z, text=txt, hovertext=hov, texttemplate="%{text}", hovertemplate="%{hovertext}<extra></extra>",
    zmin=0, zmax=2, showscale=False, xgap=4, ygap=4,
    colorscale=[[0, C["red"]], [.25, C["red"]], [.25, C["amber"]], [.75, C["amber"]],
                [.75, C["green"]], [1, C["green"]]],
    textfont=dict(color="#04101F", size=13, family="Barlow Semi Condensed")))
theme.style_fig(fig, height=max(240, 46 * nrow + 30), legend=False)
fig.update_layout(hovermode="closest", margin=dict(l=0, r=0, t=6, b=0))
fig.update_xaxes(visible=False)
fig.update_yaxes(visible=False, autorange="reversed")
st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

left, right = st.columns([3, 2])
with left:
    theme.section("Predicted RUL distribution")
    h = go.Figure()
    for s in ("attention", "degrading", "healthy"):
        h.add_histogram(x=fleet.loc[fleet["status"] == s, "rul_pred"], name=theme.STATUS_TEXT[s],
                        marker_color=SC[s], xbins=dict(start=0, end=data.rul_cap() + 10, size=5), opacity=.9)
    h.update_layout(barmode="stack", bargap=.06)
    for v in (amax, hmin):
        h.add_vline(x=v, line=dict(color=C["muted"], dash="dot", width=1))
    theme.style_fig(h, 300)
    h.update_xaxes(title="Predicted RUL (cycles)")
    h.update_yaxes(title="Engines")
    st.plotly_chart(h, use_container_width=True, config={"displayModeBar": False})
with right:
    theme.section("Lowest predicted RUL")
    low = fleet.nsmallest(8, "rul_pred")
    rows = "".join(
        f"<tr><td>Engine {int(r.engine_id)}</td><td style='text-align:right'>{r.rul_pred:.0f}</td>"
        f"<td style='text-align:right'>{theme.pill(r.status)}</td></tr>" for r in low.itertuples())
    st.markdown(f"<div class='ag-card'><table style='width:100%;border-collapse:collapse'>{rows}</table></div>",
                unsafe_allow_html=True)

theme.section("All engines", "sortable; the dataset reference is the NASA-provided true RUL, shown only for comparison")
tbl = fleet.sort_values("rul_pred")[["engine_id", "cycle", "rul_pred", "status", "dev_flag", "rul_ref"]].copy()
tbl["status"] = tbl["status"].map(theme.STATUS_TEXT)
st.dataframe(
    tbl, hide_index=True, use_container_width=True, height=380,
    column_config={
        "engine_id": st.column_config.NumberColumn("Engine", format="%d"),
        "cycle": st.column_config.NumberColumn("Latest cycle", format="%d"),
        "rul_pred": st.column_config.ProgressColumn("Predicted RUL (cycles)", min_value=0, max_value=data.rul_cap(),
                                                    format="%.0f"),
        "status": st.column_config.TextColumn("Status"),
        "dev_flag": st.column_config.CheckboxColumn("Deviation flag",
                                                    help="Smoothed sensor deviation from early-life behaviour. Not proof of failure."),
        "rul_ref": st.column_config.NumberColumn("Dataset reference RUL", format="%d"),
    })
theme.footer()
