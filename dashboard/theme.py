"""Visual identity: palette, CSS, plotly template, and small HTML components.

Typography borrows from transport signage (Barlow / Barlow Semi Condensed) - readable at a glance,
tabular numerals for readouts. Fonts load from Google Fonts when online and fall back to Segoe UI.
"""
from __future__ import annotations

import html

import plotly.graph_objects as go
import streamlit as st

C = {"bg": "#070D1C", "surface": "#0E1A33", "surface2": "#13244A", "line": "#1D3260",
     "text": "#F2F6FF", "muted": "#8DA2C8", "cyan": "#22D3EE", "cyan_dim": "#0E7490",
     "green": "#34D399", "amber": "#FBBF24", "red": "#F87171"}
STATUS_COLOR = {"healthy": C["green"], "degrading": C["amber"], "attention": C["red"]}
STATUS_TEXT = {"healthy": "Healthy", "degrading": "Degrading", "attention": "Needs attention"}
SERIES = ["#22D3EE", "#A78BFA", "#34D399", "#FBBF24", "#F472B6", "#60A5FA"]

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Barlow:wght@400;500;600&family=Barlow+Semi+Condensed:wght@500;600;700&display=swap');
:root {{ --bg:{C['bg']}; --s1:{C['surface']}; --s2:{C['surface2']}; --line:{C['line']}; --text:{C['text']};
  --muted:{C['muted']}; --cyan:{C['cyan']}; --green:{C['green']}; --amber:{C['amber']}; --red:{C['red']}; }}
html, body, [class*="css"], .stApp {{ font-family:'Barlow','Segoe UI',system-ui,sans-serif; }}
.stApp {{ background:
   radial-gradient(1200px 520px at 85% -10%, rgba(34,211,238,.07), transparent 60%), var(--bg); color:var(--text); }}
#MainMenu, footer {{ visibility:hidden; }}
header[data-testid="stHeader"] {{ background:transparent; }}
.block-container {{ padding-top:1.6rem; padding-bottom:3rem; max-width:1480px; }}
h1,h2,h3,h4 {{ font-family:'Barlow Semi Condensed','Barlow',sans-serif; letter-spacing:.01em; font-weight:600; color:var(--text); }}
[data-testid="stSidebar"] {{ background:var(--s1); border-right:1px solid var(--line); }}
[data-testid="stSidebarNav"] a {{ border-radius:8px; }}
[data-testid="stSidebarNav"] a[aria-current="page"] {{ background:var(--s2); box-shadow: inset 3px 0 0 var(--cyan); }}

.ag-brand {{ display:flex; align-items:center; gap:.65rem; margin:.2rem 0 .4rem; }}
.ag-brand svg {{ flex:none; }}
.ag-brand b {{ font-family:'Barlow Semi Condensed'; font-size:1.35rem; font-weight:700; letter-spacing:.02em; }}
.ag-brand small {{ display:block; color:var(--muted); font-size:.72rem; margin-top:-.15rem; }}

.ag-hero {{ display:flex; justify-content:space-between; align-items:flex-end; gap:1.5rem; flex-wrap:wrap;
   padding:1.4rem 1.6rem; border:1px solid var(--line); border-radius:16px;
   background:linear-gradient(135deg, var(--s2) 0%, var(--s1) 60%); margin-bottom:1.1rem; }}
.ag-hero h1 {{ margin:0; font-size:2.5rem; line-height:1.05; }}
.ag-hero p {{ margin:.45rem 0 0; color:var(--muted); max-width:60ch; font-size:1.02rem; }}
.ag-page-title {{ margin:0 0 .15rem; font-size:1.9rem; }}
.ag-page-sub {{ color:var(--muted); margin:0 0 1.1rem; max-width:80ch; }}

.ag-pill {{ display:inline-flex; align-items:center; gap:.45rem; padding:.3rem .75rem; border-radius:999px;
   border:1px solid currentColor; font-weight:600; font-size:.9rem; white-space:nowrap; }}
.ag-pill i {{ width:.55rem; height:.55rem; border-radius:50%; background:currentColor; display:inline-block; }}
.ag-healthy {{ color:var(--green); }} .ag-degrading {{ color:var(--amber); }}
.ag-attention {{ color:var(--red); }} .ag-info {{ color:var(--cyan); }} .ag-muted {{ color:var(--muted); }}

.ag-kpi {{ background:var(--s1); border:1px solid var(--line); border-radius:14px; padding:1rem 1.15rem; height:100%;
   border-top:3px solid var(--kc, var(--line)); }}
.ag-kpi .l {{ color:var(--muted); font-size:.86rem; font-weight:500; }}
.ag-kpi .v {{ font-family:'Barlow Semi Condensed'; font-size:2.35rem; font-weight:600; line-height:1.1;
   font-variant-numeric:tabular-nums; margin:.15rem 0 .1rem; color:var(--kc, var(--text)); }}
.ag-kpi .v small {{ font-size:1rem; color:var(--muted); font-weight:500; margin-left:.25rem; }}
.ag-kpi .s {{ color:var(--muted); font-size:.82rem; }}

.ag-card {{ background:var(--s1); border:1px solid var(--line); border-radius:14px; padding:1rem 1.2rem; }}
.ag-card h4 {{ margin:0 0 .4rem; font-size:1.1rem; }}
.ag-note {{ border-left:3px solid var(--cyan); background:rgba(34,211,238,.06); padding:.7rem 1rem;
   border-radius:0 10px 10px 0; color:var(--text); font-size:.95rem; margin:.4rem 0 1rem; }}
.ag-note.warn {{ border-color:var(--amber); background:rgba(251,191,36,.07); }}
.ag-note.bad {{ border-color:var(--red); background:rgba(248,113,113,.07); }}
.ag-note.ok {{ border-color:var(--green); background:rgba(52,211,153,.07); }}
.ag-sec {{ margin:1.5rem 0 .5rem; font-size:1.25rem; }}
.ag-sec span {{ color:var(--muted); font-size:.9rem; font-weight:400; margin-left:.6rem; font-family:'Barlow'; }}
.ag-foot {{ color:var(--muted); font-size:.8rem; margin-top:2.2rem; border-top:1px solid var(--line); padding-top:.8rem; }}
.ag-syn {{ background:rgba(251,191,36,.12); color:var(--amber); border:1px dashed var(--amber);
   padding:.15rem .6rem; border-radius:6px; font-weight:600; font-size:.82rem; }}
.ag-kv {{ display:grid; grid-template-columns:auto 1fr; gap:.25rem 1rem; font-size:.92rem; }}
.ag-kv dt {{ color:var(--muted); }} .ag-kv dd {{ margin:0; font-variant-numeric:tabular-nums; }}

div[data-testid="stMetric"] {{ background:var(--s1); border:1px solid var(--line); border-radius:12px; padding:.7rem .9rem; }}
.stButton>button, .stDownloadButton>button {{ border-radius:10px; border:1px solid var(--line); background:var(--s2);
   color:var(--text); font-weight:600; }}
.stButton>button:hover, .stDownloadButton>button:hover {{ border-color:var(--cyan); color:var(--cyan); }}
.stButton>button[kind="primary"] {{ background:var(--cyan); color:#04202A; border-color:var(--cyan); }}
.stButton>button:focus-visible, .stDownloadButton>button:focus-visible {{ outline:2px solid var(--cyan); outline-offset:2px; }}
[data-testid="stDataFrame"] {{ border:1px solid var(--line); border-radius:12px; overflow:hidden; }}
.stTabs [data-baseweb="tab"] {{ font-family:'Barlow Semi Condensed'; font-size:1.02rem; }}
@media (max-width:760px) {{ .ag-hero h1 {{ font-size:1.8rem; }} .ag-kpi .v {{ font-size:1.9rem; }} }}
@media (prefers-reduced-motion:reduce) {{ * {{ transition:none !important; animation:none !important; }} }}
</style>
"""

LOGO = f"""<svg width="34" height="34" viewBox="0 0 40 40" fill="none" aria-hidden="true">
<circle cx="20" cy="20" r="18" stroke="{C['cyan']}" stroke-width="2"/>
<circle cx="20" cy="20" r="4" fill="{C['cyan']}"/>
<g stroke="{C['cyan']}" stroke-width="2.4" stroke-linecap="round">
<path d="M20 16 C20 10 22 7 26 6"/><path d="M24 20 C30 20 33 22 34 26"/>
<path d="M20 24 C20 30 18 33 14 34"/><path d="M16 20 C10 20 7 18 6 14"/></g></svg>"""


def inject() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def brand_sidebar() -> None:
    st.sidebar.markdown(f'<div class="ag-brand">{LOGO}<div><b>AeroGuard AI</b>'
                        f'<small>Engine health at the edge</small></div></div>', unsafe_allow_html=True)


# --------------------------------------------------------------------------------- components
def esc(x) -> str:
    return html.escape(str(x))


def pill(status: str, text: str | None = None) -> str:
    return f'<span class="ag-pill ag-{status}"><i></i>{esc(text or STATUS_TEXT.get(status, status))}</span>'


def kpi(label: str, value, unit: str = "", sub: str = "", color: str | None = None) -> str:
    style = f' style="--kc:{color}"' if color else ""
    u = f"<small>{esc(unit)}</small>" if unit else ""
    s = f'<div class="s">{esc(sub)}</div>' if sub else ""
    return f'<div class="ag-kpi"{style}><div class="l">{esc(label)}</div><div class="v">{esc(value)}{u}</div>{s}</div>'


def note(text: str, kind: str = "") -> None:
    st.markdown(f'<div class="ag-note {kind}">{text}</div>', unsafe_allow_html=True)


def section(title: str, hint: str = "") -> None:
    h = f"<span>{esc(hint)}</span>" if hint else ""
    st.markdown(f'<h3 class="ag-sec">{esc(title)}{h}</h3>', unsafe_allow_html=True)


def page_header(title: str, sub: str) -> None:
    st.markdown(f'<h1 class="ag-page-title">{esc(title)}</h1><p class="ag-page-sub">{esc(sub)}</p>',
                unsafe_allow_html=True)


def footer() -> None:
    st.markdown('<div class="ag-foot">Research and educational prototype on NASA C-MAPSS (simulated turbofan '
                'data). Predictions are model estimates, not authorization to operate or ground an aircraft, '
                'and not a certified safety system.</div>', unsafe_allow_html=True)


def setup_needed(missing: list[str]) -> None:
    items = "".join(f"<li>{esc(m)}</li>" for m in missing)
    note(f"<b>Some project files are not in place yet.</b><ul style='margin:.4rem 0 0 1.1rem'>{items}</ul>"
         "Run the listed command(s) from the project root, then refresh this page.", "warn")


# ------------------------------------------------------------------------------------- plotly
def style_fig(fig: go.Figure, height: int = 340, legend: bool = True) -> go.Figure:
    fig.update_layout(
        height=height, margin=dict(l=8, r=8, t=30, b=8), paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)", font=dict(family="Barlow, Segoe UI, sans-serif", color=C["text"], size=13),
        colorway=SERIES, showlegend=legend, hovermode="x unified",
        legend=dict(orientation="h", y=1.12, x=0, bgcolor="rgba(0,0,0,0)", font=dict(color=C["muted"])),
        hoverlabel=dict(bgcolor=C["surface2"], bordercolor=C["line"], font=dict(color=C["text"])))
    fig.update_xaxes(gridcolor="rgba(141,162,200,.12)", zerolinecolor=C["line"], linecolor=C["line"],
                     tickfont=dict(color=C["muted"]))
    fig.update_yaxes(gridcolor="rgba(141,162,200,.12)", zerolinecolor=C["line"], linecolor=C["line"],
                     tickfont=dict(color=C["muted"]))
    return fig


def rul_gauge(rul: float, healthy_min: float, attention_max: float, cap: float, height: int = 300) -> go.Figure:
    top = max(cap, rul)
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=rul,
        number=dict(suffix=" cycles", font=dict(family="Barlow Semi Condensed", size=44, color=C["text"])),
        gauge=dict(
            axis=dict(range=[0, top], tickcolor=C["muted"], tickfont=dict(color=C["muted"]),
                      tickvals=[0, attention_max, healthy_min, top]),
            bar=dict(color=C["cyan"], thickness=0.22), bgcolor="rgba(0,0,0,0)", borderwidth=0,
            steps=[dict(range=[0, attention_max], color="rgba(248,113,113,.38)"),
                   dict(range=[attention_max, healthy_min], color="rgba(251,191,36,.34)"),
                   dict(range=[healthy_min, top], color="rgba(52,211,153,.30)")],
            threshold=dict(line=dict(color=C["text"], width=3), thickness=.8, value=rul))))
    fig.update_layout(height=height, margin=dict(l=24, r=24, t=30, b=0), paper_bgcolor="rgba(0,0,0,0)",
                      font=dict(family="Barlow", color=C["text"]))
    return fig
