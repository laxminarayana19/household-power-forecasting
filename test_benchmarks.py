import numpy as np
import pandas as pd

from household_power import config as cfg
from household_power.models import benchmarks as bm


def test_forecast_lengths_match_test_period(hourly_df):
    y = hourly_df[cfg.TARGET]
    origins = [pd.Timestamp("2010-02-01"), pd.Timestamp("2010-02-02")]
    out = bm.rolling_benchmark_forecasts(y, origins)
    for name, f in out.items():
        assert len(f) == len(origins) * cfg.HORIZON, name
        assert f.index[0] == origins[0]
        assert f.index[-1] == origins[-1] + pd.Timedelta(hours=23)


def test_seasonal_naive_copies_previous_season(hourly_df):
    y = hourly_df[cfg.TARGET]
    hist = y.loc[:"2010-01-31 23:00"]
    daily = bm.seasonal_naive_forecast(hist, 24, season=24)
    weekly = bm.seasonal_naive_forecast(hist, 24, season=168)
    np.testing.assert_allclose(daily.values, hist.iloc[-24:].values)
    np.testing.assert_allclose(weekly.values, hist.iloc[-168:-144].values)


def test_naive_mean_and_drift():
    idx = pd.date_range("2010-01-01", periods=11, freq="h")
    hist = pd.Series(np.arange(11.0), index=idx)        # slope 1 per hour
    assert (bm.naive_forecast(hist, 3) == 10).all()
    assert (bm.mean_forecast(hist, 3) == 5).all()
    np.testing.assert_allclose(bm.drift_forecast(hist, 3).values, [11, 12, 13])


def test_benchmarks_do_not_use_values_after_origin(hourly_df):
    y = hourly_df[cfg.TARGET].copy()
    origin = pd.Timestamp("2010-02-01")
    before = bm.rolling_benchmark_forecasts(y, [origin])
    y.loc[origin:] = 999.0                               # corrupt the future
    after = bm.rolling_benchmark_forecasts(y, [origin])
    for name in before:
        pd.testing.assert_series_equal(before[name], after[name])
