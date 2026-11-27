"""Live Simulation: replay a REAL C-MAPSS test trajectory cycle by cycle through the on-device model."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from dashboard import analytics as an
from dashboard import data, theme

C, SC = theme.C, theme.STATUS_COLOR
profile = st.session_state.get("profile", "int8")
theme.page_header("Live Simulation", "Replays a recorded NASA test trajectory one cycle at a time. Every point is "
                  "real telemetry scored by the model as it arrives, unless you inject the labelled synthetic anomaly.")

missing = data.missing_artifacts()
if missing:
    theme.setup_needed(missing)
    st.stop()

ep, ctx, W = data.predictor(profile), data.context(), data.window_len()
av = data.cfg()["anomaly_view"]
hmin, amax = data.thresholds()
S = st.session_state


def reset(eid: int) -> None:
    n = len(data.raw_engine(eid))
    S.update(sim_engine=eid, sim_pos=min(W, n), sim_running=False, sim_inject=None, sim_log=[])


def on_engine_change() -> None:
    reset(S["sim_pick"])


# ------------------------------------------------------------------------------------ controls
ids = data.engine_ids()
if "sim_engine" not in S:
    reset(ids[0])
top = st.columns([2, 2, 3, 3])
top[0].selectbox("Engine", ids, key="sim_pick", index=ids.index(S["sim_engine"]),
                 format_func=lambda i: f"Engine {i}", on_change=on_engine_change)
eid = S["sim_engine"]
raw = data.raw_engine(eid)
n_total = len(raw)
speed = top[1].select_slider("Speed", options=[0.5, 1, 2, 4], value=2, format_func=lambda v: f"{v}×")
inject_cols = [c for c in ctx["features"]]
sensor = top[2].selectbox("Anomaly channel", inject_cols, format_func=an.sensor_long, key="sim_sensor",
                          index=inject_cols.index("s_11") if "s_11" in inject_cols else 0)
k_sigma = top[3].slider("Injected shift (× this engine's early-life σ)", 1.0, 10.0, 4.0, 0.5)

b = st.columns(5)
at_end = S["sim_pos"] >= n_total


def start_stop():
    S["sim_running"] = not S["sim_running"] and not at_end


def step_once():
    S["sim_pos"] = min(S["sim_pos"] + 1, n_total)


def do_inject():
    base = raw[sensor].iloc[:min(int(av["baseline_cycles"]), n_total)]
    S["sim_inject"] = {"pos": S["sim_pos"], "sensor": sensor, "k": k_sigma,
                       "delta": float(k_sigma * base.std(ddof=0)), "sigma": float(base.std(ddof=0))}


b[0].button("Stop" if S["sim_running"] else "Start", type="primary", on_click=start_stop, disabled=at_end and not S["sim_running"],
            use_container_width=True)
b[1].button("Step +1 cycle", on_click=step_once, disabled=S["sim_running"] or at_end, use_container_width=True)
b[2].button("Inject synthetic anomaly", on_click=do_inject, disabled=at_end or S["sim_inject"] is not None,
            use_container_width=True, help="Adds a constant shift to one channel from the current cycle onward. "
            "The shift size comes from this engine's own first cycles. Clearly labelled; the data is not real after this point.")
b[3].button("Clear anomaly", on_click=lambda: S.update(sim_inject=None), disabled=S["sim_inject"] is None,
            use_container_width=True)
b[4].button("Reset", on_click=lambda: reset(eid), use_container_width=True)


# ------------------------------------------------------------------------------------ stream
def current_frame() -> pd.DataFrame:
    df = raw.iloc[:S["sim_pos"]].copy()
    inj = S["sim_inject"]
    if inj:
        mask = df["cycle"] >= raw["cycle"].iloc[inj["pos"] - 1]
        df.loc[mask, inj["sensor"]] = df.loc[mask, inj["sensor"]] + inj["delta"]
    return df


def score() -> dict:
    df = current_frame()
    r = ep.predict_engine(df)
    norm = ctx["pre"].transform(df)
    z, fl = data.deviation(norm.reset_index(drop=True))
    rec = {"cycle": r["cycle"], "rul": r["rul_cycles"], "ms": r["inference_ms"] + r["preprocess_ms"],
           "dev": bool(fl["flag"].iloc[-1]), "n_dev": int(fl["n_channels"].iloc[-1]),
           "synthetic": bool(S["sim_inject"] and r["cycle"] >= raw["cycle"].iloc[S["sim_inject"]["pos"] - 1])}
    log = S["sim_log"]
    if not log or log[-1]["cycle"] != rec["cycle"] or log[-1]["synthetic"] != rec["synthetic"]:
        log.append(rec)
        data.log_prediction({"engine_id": eid, "cycle": rec["cycle"], "rul_pred": round(rec["rul"], 2),
                             "status": data.classify(rec["rul"]), "inference_ms": round(rec["ms"], 3),
                             "profile": data.PROFILES[profile][0],
                             "source": "simulation (synthetic anomaly)" if rec["synthetic"] else "simulation"})
    return rec


interval = 1.0 / speed if S["sim_running"] else None


@st.fragment(run_every=interval)
def live():
    if S["sim_running"]:
        if S["sim_pos"] < n_total:
            S["sim_pos"] += 1
        if S["sim_pos"] >= n_total:
            S["sim_running"] = False
            st.rerun()  # full rerun so the buttons update
    rec = score()
    df = current_frame()
    norm = ctx["pre"].transform(df).reset_index(drop=True)
    z, fl = data.deviation(norm)
    status = data.classify(rec["rul"])
    inj = S["sim_inject"]

    # ---- status row
    state = "Streaming" if S["sim_running"] else ("End of recorded trajectory" if S["sim_pos"] >= n_total else "Paused")
    k = st.columns(5)
    k[0].markdown(theme.kpi("Cycle", f"{rec['cycle']} / {n_total}", sub=state), unsafe_allow_html=True)
    k[1].markdown(theme.kpi("Predicted RUL", f"{rec['rul']:.0f}", "cycles", theme.STATUS_TEXT[status], SC[status]),
                  unsafe_allow_html=True)
    k[2].markdown(theme.kpi("Anomaly status", "Deviation flagged" if rec["dev"] else "Within range",
                            sub=f"{rec['n_dev']} channel(s) beyond {av['z_threshold']:g}σ",
                            color=C["amber"] if rec["dev"] else C["green"]), unsafe_allow_html=True)
    k[3].markdown(theme.kpi("Inference", f"{rec['ms']:.2f}", "ms", f"{data.PROFILES[profile][0]} · local"),
                  unsafe_allow_html=True)
    k[4].markdown(theme.kpi("Data source", "Synthetic" if rec["synthetic"] else "Recorded",
                            sub="anomaly injected on one channel" if rec["synthetic"] else "real C-MAPSS telemetry",
                            color=C["amber"] if rec["synthetic"] else C["cyan"]), unsafe_allow_html=True)
    if inj:
        st.markdown(f"<span class='ag-syn'>SYNTHETIC ANOMALY</span> &nbsp; {an.sensor_long(inj['sensor'])} shifted by "
                    f"{inj['delta']:+.4g} ({inj['k']:g} × early-life σ of {inj['sigma']:.4g}) from cycle "
                    f"{int(raw['cycle'].iloc[inj['pos'] - 1])}. Readings after this point are not real telemetry.",
                    unsafe_allow_html=True)
    if rec["cycle"] < W:
        theme.note(f"Fewer than {W} cycles recorded so far: the window is padded, so early estimates are unreliable.", "warn")

    # ---- charts
    show = [inj["sensor"]] if inj else []
    show += [c for c in ("s_2", "s_4", "s_11", "s_12") if c in ctx["features"] and c not in show]
    show = show[:3]
    fig = make_subplots(rows=1 + len(show), cols=1, shared_xaxes=True, vertical_spacing=.07,
                        row_heights=[.4] + [.6 / len(show)] * len(show),
                        subplot_titles=["Predicted RUL (cycles)"] + [an.sensor_long(s) for s in show])
    log = pd.DataFrame(S["sim_log"])
    ref = data.reference_rul(eid, log["cycle"].to_numpy())
    fig.add_hrect(y0=0, y1=amax, fillcolor=C["red"], opacity=.08, line_width=0, row=1, col=1)
    fig.add_hrect(y0=amax, y1=hmin, fillcolor=C["amber"], opacity=.07, line_width=0, row=1, col=1)
    fig.add_scatter(x=log["cycle"], y=ref, mode="lines", name="Dataset reference (unmodified)",
                    line=dict(color=C["muted"], dash="dot", width=1.5), row=1, col=1)
    fig.add_scatter(x=log["cycle"], y=log["rul"], mode="lines", name="Predicted RUL",
                    line=dict(color=C["cyan"], width=3), row=1, col=1)
    for i, s in enumerate(show, start=2):
        fig.add_scatter(x=df["cycle"], y=df[s], mode="lines", showlegend=False,
                        line=dict(color=C["cyan"], width=1.8), row=i, col=1)
        if inj and s == inj["sensor"]:
            x0 = raw["cycle"].iloc[inj["pos"] - 1]
            sub = df[df["cycle"] >= x0]
            fig.add_scatter(x=sub["cycle"], y=sub[s], mode="lines", showlegend=False,
                            line=dict(color=C["amber"], width=2.4, dash="dash"), row=i, col=1)
    if inj:
        x0 = raw["cycle"].iloc[inj["pos"] - 1]
        fig.add_vrect(x0=x0, x1=max(df["cycle"].max(), x0 + 1), fillcolor=C["amber"], opacity=.08, line_width=0)
        fig.add_annotation(x=x0, y=1.0, yref="paper", text="synthetic anomaly injected", showarrow=False,
                           xanchor="left", font=dict(color=C["amber"], size=12))
    theme.style_fig(fig, 640)
    for a in fig.layout.annotations:
        if a.text != "synthetic anomaly injected":
            a.font, a.x, a.xanchor = dict(color=C["muted"], size=13), 0, "left"
    fig.update_xaxes(range=[0, n_total + 1])
    fig.update_xaxes(title_text="Cycle", row=1 + len(show), col=1)
    fig.update_yaxes(rangemode="tozero", row=1, col=1)
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False}, key=f"simfig_{eid}")

    ch = an.affected_channels(z.iloc[-1], float(av["z_threshold"]))
    if rec["dev"]:
        theme.note("<b>Deviation flagged:</b> " + ", ".join(f"{an.sensor_short(c)} ({v:+.1f}σ)" for c, v in ch) +
                   ". A deviation from early-life behaviour is not proof of a fault.", "warn")


live()

theme.note("Execution here is local: each cycle the last 50 readings are normalized with the saved Preprocessor and "
           f"scored by the {data.PROFILES[profile][0]} model on this machine. No cloud service is called.")
theme.footer()
