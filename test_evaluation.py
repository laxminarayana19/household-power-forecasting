import numpy as np
import pandas as pd

from household_power import evaluation as ev


def test_mase_is_zero_for_perfect_forecast():
    y_train = np.sin(np.arange(200) / 3.0) + np.arange(200) * 0.01
    y_test = np.array([1.0, 2.0, 3.0])
    assert ev.mase(y_test, y_test, y_train, seasonality=24) == 0.0


def test_mase_equals_one_when_error_matches_scale():
    y_train = np.tile([0.0, 1.0], 50)          # seasonal naive (lag 1) error = 1
    assert np.isclose(ev.mase_scale(y_train, seasonality=1), 1.0)
    assert np.isclose(ev.mase([0, 0], [1, -1], y_train, seasonality=1), 1.0)


def test_rmse_at_least_mae_and_bias_sign():
    y, f = np.array([1.0, 2.0, 3.0]), np.array([2.0, 2.0, 5.0])
    assert ev.rmse(y, f) >= ev.mae(y, f)
    assert ev.bias(y, f) > 0          # over-forecast -> positive bias


def test_comparison_table_has_required_columns():
    idx = pd.date_range("2010-01-01", periods=48, freq="h")
    actual = pd.Series(np.arange(48.0), index=idx)
    table = ev.comparison_table(actual, {"a": actual + 1, "b": actual}, scale=1.0,
                                reference="a")
    for col in ["model", "MAE", "RMSE", "MASE", "Bias"]:
        assert col in table.columns
    assert table.iloc[0]["model"] == "b"     # sorted by MAE


def test_diebold_mariano_is_antisymmetric():
    rng = np.random.default_rng(1)
    idx = pd.date_range("2010-01-01", periods=24 * 10, freq="h")
    a = pd.Series(rng.normal(size=len(idx)), index=idx)
    f1 = a + rng.normal(0, 0.5, len(idx))
    f2 = a + rng.normal(0, 1.0, len(idx))
    d12 = ev.diebold_mariano(a, f1, f2)["DM_stat"]
    d21 = ev.diebold_mariano(a, f2, f1)["DM_stat"]
    assert np.isclose(d12, -d21)
    assert d12 < 0                    # f1 is the more accurate forecast
