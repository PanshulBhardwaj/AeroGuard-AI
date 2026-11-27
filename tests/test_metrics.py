import numpy as np

from src.evaluation.metrics import mae, nasa_score, r2, regression_report, rmse


def test_perfect_prediction():
    y = np.array([10.0, 50.0, 100.0])
    r = regression_report(y, y)
    assert r["rmse"] == 0 and r["mae"] == 0 and r["r2"] == 1 and r["nasa_score"] == 0


def test_rmse_mae_values():
    y, p = np.array([0.0, 0.0]), np.array([3.0, 4.0])
    assert np.isclose(rmse(y, p), np.sqrt(12.5)) and np.isclose(mae(y, p), 3.5)


def test_r2_of_mean_predictor_is_zero():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    assert np.isclose(r2(y, np.full(4, y.mean())), 0.0)


def test_nasa_score_penalizes_late_more_than_early():
    assert nasa_score([50], [60]) > nasa_score([50], [40]) > 0
    assert np.isclose(nasa_score([50], [60]), np.exp(1) - 1)
    assert np.isclose(nasa_score([50], [37]), np.exp(1) - 1)
