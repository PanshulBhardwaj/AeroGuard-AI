"""AeroGuard AI dashboard entry point.   Run from the project root:

    streamlit run dashboard/app.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

st.set_page_config(page_title="AeroGuard AI", page_icon="🛩️", layout="wide", initial_sidebar_state="expanded")

from dashboard import data, theme  # noqa: E402

theme.inject()
theme.brand_sidebar()

pages = [
    st.Page("pages/overview.py", title="Overview", icon=":material/dashboard:", default=True),
    st.Page("pages/engine_monitoring.py", title="Engine Monitoring", icon=":material/monitor_heart:"),
    st.Page("pages/sensor_analytics.py", title="Sensor Analytics", icon=":material/show_chart:"),
    st.Page("pages/edge_performance.py", title="Edge AI Performance", icon=":material/memory:"),
    st.Page("pages/live_simulation.py", title="Live Simulation", icon=":material/play_circle:"),
    st.Page("pages/explainability_reports.py", title="Explainability & Reports", icon=":material/description:"),
]
nav = st.navigation(pages)

with st.sidebar:
    st.divider()
    st.radio("Execution mode", ["int8", "fp32"], key="profile",
             format_func=lambda k: data.PROFILES[k][0],
             help="Which exported student model scores the engines. INT8 is the edge deployment; "
                  "FP32 is the unquantized reference. Both run locally on this machine.")
    st.caption(f"Dataset: NASA C-MAPSS {data.subset_name()} test fleet")

nav.run()
