import numpy as np
import pandas as pd
import pytest

from src.data.loader import COLUMNS, add_train_rul
from src.data.preprocessing import (Preprocessor, build_dataset, load_dataset, make_windows,
                                    save_dataset, split_engines)


def make_df(lengths=(30, 40, 35, 32, 38, 36), seed=0, offset=0.0, conditions=False):
    rng = np.random.default_rng(seed)
    rows = []
    for e, n in enumerate(lengths, start=1):
        cond = e % 2 if conditions else 0
        for c in range(1, n + 1):
            s = rng.normal(size=21) + offset
            s[0] = 5.0 if not conditions else s[0]  # s_1 constant when single-condition
            s = s + cond * 100.0
            rows.append([e, c, cond * 10.0, cond * 0.5, 100.0] + list(s))
    return add_train_rul(pd.DataFrame(rows, columns=COLUMNS), cap=125)


def test_constant_columns_dropped():
    pre = Preprocessor().fit(make_df())
    assert "s_1" in pre.constant_cols_ and "s_1" not in pre.feature_cols_
    assert len(pre.feature_cols_) == 20


def test_scaler_uses_train_statistics_only():
    pre = Preprocessor().fit(make_df())
    a = pre.transform(make_df())[pre.feature_cols_].to_numpy()
    b = pre.transform(make_df(seed=1, offset=50.0))[pre.feature_cols_].to_numpy()
    assert abs(a.mean()) < 1e-3
    assert b.mean() > 10  # shift in unseen data is NOT normalized away


def test_per_condition_normalization():
    df = make_df(conditions=True)
    pre = Preprocessor(per_condition=True, n_conditions=2).fit(df)
    out = pre.transform(df)
    for _, g in out.groupby("op_setting_1"):
        v = g[pre.feature_cols_].to_numpy()
        assert np.abs(v.mean(axis=0)).max() < 1e-3
        assert np.allclose(v.std(axis=0), 1.0, atol=1e-2)


def test_split_engines_disjoint_complete_deterministic():
    tr, va = split_engines(range(1, 101), 0.2, seed=42)
    assert not set(tr) & set(va) and sorted(tr + va) == list(range(1, 101))
    assert len(va) == 20 and (tr, va) == split_engines(range(1, 101), 0.2, seed=42)


def test_windows_shape_alignment_and_no_engine_crossing():
    df = make_df(lengths=(6, 5))
    cols = ["s_2", "s_3"]
    w = make_windows(df, cols, length=3)
    assert w["X"].shape == (4 + 3, 3, 2)
    assert list(w["engine_id"]) == [1] * 4 + [2] * 3
    g = df[df.engine_id == 1]
    np.testing.assert_allclose(w["X"][0], g[cols].to_numpy(np.float32)[:3])
    assert w["y"][0] == g["rul"].iloc[2] and w["cycle"][0] == 3
    g2 = df[df.engine_id == 2]
    np.testing.assert_allclose(w["X"][-1], g2[cols].to_numpy(np.float32)[-3:])


def test_last_window_padding_for_short_engine():
    df = make_df(lengths=(3,))
    w = make_windows(df, ["s_2"], length=5, target_col=None, last_only=True)
    x = w["X"][0, :, 0]
    f = df["s_2"].to_numpy(np.float32)
    assert w["X"].shape == (1, 5, 1)
    np.testing.assert_allclose(x, [f[0], f[0], f[0], f[1], f[2]])


def _write_raw(path, lengths, rng_seed=0):
    rng = np.random.default_rng(rng_seed)
    lines = []
    for e, n in enumerate(lengths, start=1):
        for c in range(1, n + 1):
            v = [e, c] + list(np.round(rng.normal(size=24), 4))
            v[4], v[5] = 100.0, 5.0  # op_setting_3 and s_1 constant
            lines.append(" ".join(map(str, v)) + " ")
    path.write_text("\n".join(lines) + "\n")


@pytest.fixture
def raw(tmp_path):
    d = tmp_path / "CMaps"
    d.mkdir()
    _write_raw(d / "train_FD001.txt", [60 + 3 * i for i in range(10)])
    _write_raw(d / "test_FD001.txt", [15, 40, 25, 30, 22, 35, 18, 45, 28, 33], rng_seed=1)
    (d / "RUL_FD001.txt").write_text("\n".join(str(10 * (i + 1)) for i in range(10)) + "\n")
    return tmp_path


def test_pipeline_end_to_end(raw, tmp_path):
    b = build_dataset("FD001", raw, rul_cap=125, window=20, val_fraction=0.2, seed=1)
    m = b["meta"]
    assert not set(m["train_engines"]) & set(m["val_engines"])
    assert b["train"]["X"].shape[1:] == (20, 20) and "s_1" not in m["feature_cols"]
    assert set(b["train"]["engine_id"]) == set(m["train_engines"])
    assert set(b["val"]["engine_id"]) == set(m["val_engines"])
    assert b["test"]["X"].shape[0] == 10 and m["test_engines_left_padded"] == 2
    np.testing.assert_allclose(b["test"]["y"], [10 * (i + 1) for i in range(10)])
    assert all(np.isfinite(b[s]["X"]).all() for s in ("train", "val", "test"))

    # round-trip: saved arrays and the saved preprocessor reproduce the same data
    out = save_dataset(b, tmp_path / "proc")
    r = load_dataset(out)
    np.testing.assert_array_equal(r["train"]["X"], b["train"]["X"])
    assert r["meta"]["feature_cols"] == m["feature_cols"]
    raw_df = pd.read_csv(next(raw.rglob("test_FD001.txt")), sep=r"\s+", header=None).dropna(axis=1)
    raw_df.columns = COLUMNS
    a = b["preprocessor"].transform(raw_df)[m["feature_cols"]].to_numpy()
    c = r["preprocessor"].transform(raw_df)[m["feature_cols"]].to_numpy()
    np.testing.assert_allclose(a, c)
