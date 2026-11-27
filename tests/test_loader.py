import numpy as np
import pandas as pd
import pytest

from src.data.loader import (COLUMNS, add_train_rul, find_constant_columns,
                             load_subset, read_cmapss_file, validate_frame)


def _write_fake(path, n_engines=3, lengths=(5, 7, 6), trailing_space=True):
    rng = np.random.default_rng(0)
    lines = []
    for e in range(1, n_engines + 1):
        for c in range(1, lengths[e - 1] + 1):
            vals = [e, c] + list(np.round(rng.normal(size=24), 4))
            vals[4] = 100.0  # op_setting_3 constant
            lines.append(" ".join(str(v) for v in vals) + (" " if trailing_space else ""))
    path.write_text("\n".join(lines) + "\n")


@pytest.fixture
def raw(tmp_path):
    d = tmp_path / "nested" / "CMaps"
    d.mkdir(parents=True)
    _write_fake(d / "train_FD001.txt")
    _write_fake(d / "test_FD001.txt", lengths=(4, 3, 5))
    (d / "RUL_FD001.txt").write_text("10\n20\n30\n")
    return tmp_path


def test_columns_and_parsing(raw):
    df = read_cmapss_file(next(raw.rglob("train_FD001.txt")))
    assert list(df.columns) == COLUMNS and len(df) == 18


def test_rul_labels(raw):
    d = load_subset("FD001", raw)
    last = d.train.groupby("engine_id").tail(1)
    assert (last["rul"] == 0).all()
    assert d.train[d.train.engine_id == 2].rul.iloc[0] == 6  # 7 cycles -> first RUL = 6


def test_rul_cap(raw):
    d = add_train_rul(load_subset("FD001", raw).train, cap=3)
    assert d["rul"].max() == 3 and d["rul_raw"].max() == 6


def test_test_rul_alignment(raw):
    d = load_subset("FD001", raw)
    assert d.rul_test.loc[2] == 20 and list(d.rul_test.index) == [1, 2, 3]


def test_validation_clean(raw):
    rep = validate_frame(load_subset("FD001", raw).train)
    assert rep["missing_values"] == 0 and rep["duplicate_engine_cycle_keys"] == 0
    assert rep["engines_with_cycle_gaps"] == 0 and rep["engines"] == 3


def test_validation_detects_gap(raw):
    df = load_subset("FD001", raw).train
    df = df.drop(df.index[2])  # remove a cycle
    assert validate_frame(df)["engines_with_cycle_gaps"] == 1


def test_constant_columns(raw):
    assert "op_setting_3" in find_constant_columns(load_subset("FD001", raw).train)


def test_bad_subset(raw):
    with pytest.raises(ValueError):
        load_subset("FD999", raw)


def test_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_subset("FD001", tmp_path)
