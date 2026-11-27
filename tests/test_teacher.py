import numpy as np
import pytest

pytest.importorskip("tensorflow")

from src.training.train_teacher import build_teacher, export_in_cycles, predict_cycles  # noqa: E402


def test_teacher_shapes_and_cycle_scaling():
    m = build_teacher(window=50, n_features=15)
    assert m.input_shape == (None, 50, 15) and m.output_shape == (None, 1)
    X = np.random.default_rng(0).normal(size=(8, 50, 15)).astype("float32")
    base = m.predict(X, verbose=0).ravel()
    exp = export_in_cycles(m, 125.0)
    np.testing.assert_allclose(predict_cycles(exp, X), base * 125.0, rtol=1e-5, atol=1e-5)


def test_teacher_learns_a_simple_signal():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(256, 10, 3)).astype("float32")
    y = (X[:, -1, 0] > 0).astype("float32") * 0.8 + 0.1       # depends on last step, feature 0
    m = build_teacher(10, 3, lstm_units=(8,), dense_units=8, dropout=0.0, l2=0.0)
    m.compile(optimizer="adam", loss="mse")
    before = float(np.mean((m.predict(X, verbose=0).ravel() - y) ** 2))
    m.fit(X, y, epochs=25, batch_size=32, verbose=0)
    after = float(np.mean((m.predict(X, verbose=0).ravel() - y) ** 2))
    assert after < before * 0.5
