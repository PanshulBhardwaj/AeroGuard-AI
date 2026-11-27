import gzip

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("tensorflow")
from tensorflow import keras  # noqa: E402

from src.data.loader import COLUMNS, add_train_rul  # noqa: E402
from src.data.preprocessing import Preprocessor, make_windows  # noqa: E402
from src.edge.inference import EdgePredictor, TFLiteRegressor  # noqa: E402
from src.optimization.pruning import (KeepMasked, apply_masks, compute_masks, prunable_layers,  # noqa: E402
                                      sparsity_report)
from src.optimization.quantization import (compare_predictions, convert_fp32, convert_int8,  # noqa: E402
                                           inspect_tflite)
from src.training.train_student import build_student, fit_student, normalized_view  # noqa: E402
from src.training.train_teacher import export_in_cycles  # noqa: E402

W, F, SCALE = 20, 4, 125.0


@pytest.fixture(scope="module")
def trained():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(600, W, F)).astype("float32")
    y = np.clip(0.5 + 0.3 * X[:, -5:, 0].mean(axis=1) + 0.2 * X[:, :, 1].mean(axis=1), 0, 1).astype("float32")
    m = build_student(W, F, filters=(8, 8), kernel_sizes=(3, 3), dense_units=8, dropout=0.0, l2=0.0)
    keras.utils.set_random_seed(0)
    fit_student(m, X[:500], y[:500], X[500:], y[500:], {"learning_rate": 5e-3, "patience": 30, "batch_size": 32,
                                                          "epochs": 30}, epochs=30)
    return m, X, y


def test_student_shapes_and_params():
    m = build_student(50, 15)
    assert m.input_shape == (None, 50, 15) and m.output_shape == (None, 1)
    assert m.count_params() < 25000


def test_int8_conversion_is_really_int8(trained, tmp_path):
    m, X, _ = trained
    exp = export_in_cycles(m, SCALE)
    p32, p8 = tmp_path / "f.tflite", tmp_path / "q.tflite"
    p32.write_bytes(convert_fp32(exp))
    p8.write_bytes(convert_int8(exp, X, 200))
    info = inspect_tflite(p8)
    assert info["input_dtype"] == "int8" and info["output_dtype"] == "int8"
    assert info["all_conv_dense_weights_int8"] is True
    assert p8.stat().st_size < p32.stat().st_size
    assert inspect_tflite(p32)["input_dtype"] == "float32"

    ref = exp.predict(X[:100], verbose=0).ravel()
    r32, r8 = TFLiteRegressor(p32), TFLiteRegressor(p8)
    p_32, p_8 = r32.predict(X[:100]), r8.predict(X[:100])
    assert compare_predictions(ref, p_32)["max_abs_diff_cycles"] < 1e-2   # FP32 TFLite == Keras
    d = compare_predictions(p_32, p_8)
    assert d["mean_abs_diff_cycles"] < 0.05 * SCALE and d["correlation"] > 0.95
    assert np.isfinite(p_8).all()


def test_pruning_masks_hold_through_finetuning(trained):
    m, X, y = trained
    clone = keras.models.clone_model(m)
    clone.set_weights(m.get_weights())
    masks = compute_masks(clone, 0.5)
    apply_masks(masks)
    rep = sparsity_report(clone)
    assert rep["sparsity"] >= 0.49
    for l in prunable_layers(clone):
        assert (l.kernel.numpy() == 0).mean() >= 0.49
    fit_student(clone, X[:500], y[:500], X[500:], y[500:],
                {"learning_rate": 1e-3, "patience": 5, "batch_size": 32, "epochs": 2},
                epochs=2, extra_callbacks=[KeepMasked(masks)])
    assert sparsity_report(clone)["sparsity"] >= 0.49   # still sparse after training


def test_edge_predictor_uses_rolling_buffer_and_training_pipeline(tmp_path):
    rng = np.random.default_rng(1)
    rows = []
    for e, n in ((1, 40), (2, 35)):
        for c in range(1, n + 1):
            rows.append([e, c, 0.0, 0.0, 100.0] + list(rng.normal(size=21) + c * 0.01))
    df = add_train_rul(pd.DataFrame(rows, columns=COLUMNS), cap=125)
    pre = Preprocessor().fit(df)
    pre.save(tmp_path / "pre.joblib")
    nf = len(pre.feature_cols_)
    model = export_in_cycles(build_student(W, nf, (4,), (3,), 4, 0.0, 0.0), SCALE)
    (tmp_path / "m.tflite").write_bytes(convert_fp32(model))
    ep = EdgePredictor(tmp_path / "m.tflite", tmp_path / "pre.joblib", W)

    eng = df[df.engine_id == 1].drop(columns=["rul", "rul_raw"])
    full = ep.predict_engine(eng)
    tail = ep.predict_engine(eng.tail(W))                 # rolling buffer of the last W cycles
    assert np.isclose(full["rul_raw"], tail["rul_raw"], atol=1e-5)
    expect = make_windows(pre.transform(eng), pre.feature_cols_, W, None, last_only=True)["X"][0]
    np.testing.assert_allclose(ep.window_from_raw(eng), expect)
    assert full["rul_cycles"] >= 0 and full["preprocess_ms"] >= 0 and full["inference_ms"] >= 0
