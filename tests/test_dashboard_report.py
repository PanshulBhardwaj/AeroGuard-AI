import pandas as pd

from dashboard import report


def _info(with_extras=True):
    cost = pd.Series({"Ps30": 9.5, "T50": 4.1, "NRf": -2.0})
    info = {"engine_id": 12, "cycle": 180, "rul": 41.7, "status_label": "Degrading", "thresholds": (80, 30),
            "rul_cap": 125, "profile": "Edge · INT8 TFLite", "runtime": "tensorflow-lite", "inference_ms": 0.42,
            "timestamp": "2026-11-22 10:00:00", "subset": "FD001", "ref_rul": 44.0,
            "deviation": {"flag": True, "n_channels": 3, "channels": [("Ps30", 4.2), ("T50", -3.4)]},
            "attribution": cost, "explanation": ["Engine 12: 42 cycles (σ − ≥ → test)."]}
    if with_extras:
        cyc = list(range(50, 181))
        info["trace"] = pd.DataFrame({"cycle": cyc, "rul_pred": [125 - (c - 50) * .6 for c in cyc],
                                      "rul_ref": [min(125, 180 - c + 44) for c in cyc]})
        info["history"] = pd.DataFrame([{"timestamp": "t", "engine_id": 12, "cycle": 180, "rul_pred": 41.7,
                                         "status": "degrading", "inference_ms": .4, "profile": "p", "source": "monitoring"}])
    return info


def test_pdf_is_valid_and_nonempty():
    pdf = report.build_pdf(_info())
    assert pdf.startswith(b"%PDF") and len(pdf) > 2000


def test_pdf_without_trace_or_history():
    assert report.build_pdf(_info(False)).startswith(b"%PDF")


def test_pdf_text_handles_symbols_and_markup():
    out = report.pdf_text("3σ ≥ 2 <b>")
    assert "sigma" in out and ">=" not in out.replace("&gt;=", "") and "&lt;b&gt;" in out


def test_history_csv_roundtrip():
    df = pd.DataFrame({"a": [1, 2], "b": ["x", "y"]})
    assert report.history_csv(df).decode().splitlines()[0] == "a,b"
