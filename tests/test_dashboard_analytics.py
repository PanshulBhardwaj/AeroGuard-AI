import numpy as np
import pandas as pd
import pytest

from dashboard import analytics as an


def test_classify_boundaries():
    assert an.classify_rul(80, 80, 30) == an.HEALTHY
    assert an.classify_rul(79.9, 80, 30) == an.DEGRADING
    assert an.classify_rul(30, 80, 30) == an.DEGRADING
    assert an.classify_rul(29.9, 80, 30) == an.ATTENTION


def test_bad_thresholds_rejected():
    with pytest.raises(ValueError):
        an.classify_rul(50, 30, 80)


def test_health_index_clipped():
    assert an.health_index(200, 125) == 100.0
    assert an.health_index(-5, 125) == 0.0
    assert an.health_index(62.5, 125) == pytest.approx(50.0)


def test_counts_and_overall():
    c = an.status_counts(["healthy", "healthy", "attention", "degrading"])
    assert c == {"healthy": 2, "degrading": 1, "attention": 1}
    assert an.overall_status(c)[1] == an.ATTENTION
    assert an.overall_status({"healthy": 3, "degrading": 1, "attention": 0})[1] == an.DEGRADING
    assert an.overall_status({"healthy": 3, "degrading": 0, "attention": 0})[1] == an.HEALTHY


def _frame(n=60, seed=0):
    rng = np.random.default_rng(seed)
    a = rng.normal(0, 1, n)
    b = rng.normal(0, 1, n)
    a[40:] += 8.0  # strong drift in channel a only after cycle 40
    return pd.DataFrame({"cycle": np.arange(1, n + 1), "a": a, "b": b})


def test_baseline_and_flags():
    df = _frame()
    mu, sd = an.baseline_stats(df, ["a", "b"], 30)
    z = an.deviation_z(df, ["a", "b"], mu, sd, smoothing=5)
    assert z["a"].iloc[-1] > 3 and abs(z["b"].iloc[-1]) < 3
    fl = an.deviation_flags(z, 3.0, 1)
    assert not fl["flag"].iloc[:30].any() and fl["flag"].iloc[-1]
    # requiring 2 channels suppresses a single-channel drift
    assert not an.deviation_flags(z, 3.0, 2)["flag"].iloc[-1]
    assert an.affected_channels(z.iloc[-1], 3.0)[0][0] == "a"


def test_baseline_needs_rows():
    with pytest.raises(ValueError):
        an.baseline_stats(pd.DataFrame({"cycle": [100], "a": [1.0]}), ["a"], 30)


def test_occlusion_recovers_known_model():
    # model: RUL = 100 - 5 * mean(channel 0) - 1 * mean(channel 1)
    f = lambda w: 100 - 5 * w[:, 0].mean() - 1 * w[:, 1].mean()  # noqa: E731
    w = np.stack([np.full(10, 2.0), np.full(10, -3.0), np.full(10, 9.0)], axis=1)
    base, cost = an.occlusion_attribution(w, f, np.zeros(3))
    assert base == pytest.approx(100 - 10 + 3)
    assert cost[0] == pytest.approx(10.0)   # removing channel 0 raises RUL by 10 -> it costs 10 cycles
    assert cost[1] == pytest.approx(-3.0)   # channel 1 currently adds 3 cycles
    assert cost[2] == pytest.approx(0.0)    # unused channel
    w0 = w.copy()
    an.occlusion_attribution(w, f, np.zeros(3))
    assert np.array_equal(w, w0)            # input window not mutated


def test_explanation_uses_only_given_numbers():
    cost = pd.Series({"s_11": 12.34, "s_4": 3.2, "s_2": -1.5, "s_7": 0.0})
    t = an.explanation_text(7, 150, 42.0, an.DEGRADING, cost, [("s_11", 4.2)], 3.0)
    joined = " ".join(t)
    assert "Engine 7" in joined and "42 cycles" in joined and "−12.3" in joined and "+1.5" in joined
    assert "+4.2σ" in joined and "not proof" in joined
    none = an.explanation_text(1, 10, 100, an.HEALTHY, pd.Series({"s_2": 0.0}), [], 3.0)
    assert "No channel deviates" in " ".join(none)


def test_sensor_groups_cover_labels():
    cols = list(an.SENSOR_INFO)
    assert set(sum((an.sensors_in_group(g, cols) for g in an.GROUPS), [])) == set(cols)
    assert an.sensor_short("s_11") == "Ps30"
