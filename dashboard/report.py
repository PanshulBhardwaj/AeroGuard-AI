"""Diagnostic report builders (PDF via reportlab, CSV via pandas). No Streamlit dependency."""
from __future__ import annotations

import io
from xml.sax.saxutils import escape

import pandas as pd
from reportlab.graphics.charts.lineplots import LinePlot
from reportlab.graphics.shapes import Drawing
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

NAVY, BLUE, CYAN = colors.HexColor("#070D1C"), colors.HexColor("#13244A"), colors.HexColor("#0E7490")
_MAP = {"σ": "sigma", "−": "-", "≥": ">=", "≤": "<=", "→": "->", "Δ": "delta", "÷": "/", "×": "x", "·": "|"}


def pdf_text(s) -> str:
    """Helvetica has no Greek or math symbols; replace them so nothing prints as a black box."""
    s = str(s)
    for a, b in _MAP.items():
        s = s.replace(a, b)
    return escape(s.encode("cp1252", "replace").decode("cp1252"))


def history_csv(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")


def _table(rows, widths, header=True) -> Table:
    t = Table([[pdf_text(c) for c in r] for r in rows], colWidths=widths, repeatRows=1 if header else 0)
    style = [("FONTSIZE", (0, 0), (-1, -1), 8.5), ("GRID", (0, 0), (-1, -1), .25, colors.HexColor("#B8C4DC")),
             ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
    if header:
        style += [("BACKGROUND", (0, 0), (-1, 0), BLUE), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                  ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold")]
    t.setStyle(TableStyle(style))
    return t


def _trend(trace: pd.DataFrame, w: float, h: float) -> Drawing:
    d = Drawing(w, h)
    lp = LinePlot()
    lp.x, lp.y, lp.width, lp.height = 34, 22, w - 50, h - 34
    lp.data = [list(zip(trace["cycle"], trace["rul_pred"])), list(zip(trace["cycle"], trace["rul_ref"]))]
    lp.lines[0].strokeColor, lp.lines[0].strokeWidth = CYAN, 1.8
    lp.lines[1].strokeColor, lp.lines[1].strokeDashArray = colors.HexColor("#8DA2C8"), [2, 2]
    lp.xValueAxis.labelTextFormat = "%d"
    lp.yValueAxis.valueMin = 0
    lp.xValueAxis.labels.fontSize = lp.yValueAxis.labels.fontSize = 7
    d.add(lp)
    return d


def build_pdf(info: dict) -> bytes:
    """`info` keys: engine_id, cycle, rul, status_label, thresholds=(healthy_min, attention_max), rul_cap, profile,
    runtime, inference_ms, timestamp, subset, ref_rul, deviation={flag, n_channels, channels[(name, z)]},
    attribution=pd.Series (cycles of RUL, index = channel names), explanation=list[str],
    trace=DataFrame(cycle, rul_pred, rul_ref) or None, history=DataFrame or None."""
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm,
                            bottomMargin=16 * mm, title=f"AeroGuard AI diagnostic report - engine {info['engine_id']}")
    ss = getSampleStyleSheet()
    h1 = ParagraphStyle("h1", parent=ss["Title"], textColor=NAVY, fontSize=20, alignment=0, spaceAfter=2)
    h2 = ParagraphStyle("h2", parent=ss["Heading2"], textColor=CYAN, fontSize=12.5, spaceBefore=10, spaceAfter=4)
    body = ParagraphStyle("b", parent=ss["BodyText"], fontSize=9.5, leading=13)
    small = ParagraphStyle("s", parent=body, fontSize=8, leading=10.5, textColor=colors.HexColor("#46567A"))
    P = lambda t, s=body: Paragraph(pdf_text(t), s)  # noqa: E731

    hmin, amax = info["thresholds"]
    dev = info["deviation"]
    el = [P("AeroGuard AI - Engine Diagnostic Report", h1),
          P(f"Generated {info['timestamp']} | NASA C-MAPSS {info['subset']} | research prototype", small),
          Spacer(1, 6),
          _table([["Engine", "Cycle", "Predicted RUL", "Status", "Dataset reference RUL"],
                  [info["engine_id"], info["cycle"], f"{info['rul']:.0f} cycles", info["status_label"],
                   f"{info['ref_rul']:.0f} cycles" if info.get("ref_rul") is not None else "n/a"]],
                 [24 * mm, 24 * mm, 36 * mm, 40 * mm, 48 * mm]),
          Spacer(1, 4),
          P(f"Status rule: Healthy if predicted RUL >= {hmin:g}; Needs attention if < {amax:g}; otherwise Degrading "
            f"(thresholds from config.yaml). Model: {info['profile']} ({info['runtime']}), "
            f"{info['inference_ms']:.2f} ms per prediction on the machine that produced this report.", small)]

    el.append(P("Anomaly status", h2))
    if dev["flag"]:
        ch = ", ".join(f"{n} ({z:+.1f} sigma)" for n, z in dev["channels"]) or "none above threshold"
        el.append(P(f"Deviation flagged: {dev['n_channels']} channel(s) differ from early-life behaviour. "
                    f"Largest: {ch}. A deviation is a statistical signal and is not proof of a fault.", body))
    else:
        el.append(P("No cluster of channels deviates from early-life behaviour at the latest cycle.", body))

    el.append(P("Explanation", h2))
    for line in info["explanation"]:
        el.append(P("- " + line, body))

    attr = info["attribution"].sort_values(key=lambda s: -s.abs()).head(8)
    el += [P("Channel contribution (occlusion on the deployed model)", h2),
           _table([["Channel", "Cycles of RUL"]] + [[k, f"{v:+.2f}"] for k, v in attr.items()], [60 * mm, 40 * mm]),
           Spacer(1, 3),
           P("Positive = the channel currently lowers the RUL estimate relative to its early-life value; negative = "
             "raises it. Computed by replacing the channel with its early-life value and re-running the model. This is "
             "not SHAP.", small)]

    tr = info.get("trace")
    if tr is not None and len(tr):
        el += [P("Degradation trend", h2), _trend(tr, 170 * mm, 62 * mm),
               P("Solid: predicted RUL per cycle. Dashed: dataset reference (capped). Horizontal axis: cycle.", small)]

    hist = info.get("history")
    if hist is not None and len(hist):
        rows = [["Timestamp", "Cycle", "RUL", "Status", "Source"]] + [
            [r.timestamp, r.cycle, f"{r.rul_pred:.0f}", r.status, r.source] for r in hist.tail(15).itertuples()]
        el += [P("Recent prediction history for this engine (this session)", h2),
               _table(rows, [44 * mm, 18 * mm, 18 * mm, 28 * mm, 52 * mm])]

    el += [Spacer(1, 10), P("Limitations: this is a research and educational prototype on simulated NASA C-MAPSS data. "
                            "Predictions are model estimates with no calibrated uncertainty, are not a certified "
                            "aviation safety system, and are not authorization to operate or ground an aircraft.", small)]
    doc.build(el)
    return buf.getvalue()
