import numpy as np
import pandas as pd

from household_power import config as cfg
from household_power import features as ft


def test_lag_features_do_not_use_future_target_values(hourly_df):
    origin = pd.Timestamp("2010-02-01")
    clean = ft.make_direct_table(hourly_df, origins=[origin])
    corrupted = hourly_df.copy()
    corrupted.loc[origin:, cfg.TARGET] = 999.0           # change the future only
    corrupted.loc[origin:, cfg.MEASURED_COVARIATES] = 999.0
    dirty = ft.make_direct_table(corrupted, origins=[origin])

    realistic = ft.FEATURE_GROUPS[ft.REALISTIC_GROUP]
    pd.testing.assert_frame_equal(clean[realistic], dirty[realistic])
    # ...whereas the conditional (future-covariate) features DO change:
    assert not clean[ft.MEASURED_FUTURE_FEATURES].equals(dirty[ft.MEASURED_FUTURE_FEATURES])


def test_direct_table_shape_and_targets(hourly_df):
    origin = pd.Timestamp("2010-02-01")
    table = ft.make_direct_table(hourly_df, origins=[origin])
    assert len(table) == cfg.HORIZON
    assert list(table["lead"]) == list(range(1, 25))
    expected = hourly_df[cfg.TARGET].loc[origin:origin + pd.Timedelta(hours=23)].values
    np.testing.assert_allclose(table["target"].values, expected)
    # same-hour-yesterday feature equals the value 24 h before each target
    np.testing.assert_allclose(table["y_same_hour_lag_24"].values,
                               hourly_df[cfg.TARGET].shift(24).loc[table["target_time"]].values)


def test_rolling_features_are_shifted(hourly_df):
    table = ft.make_one_step_table(hourly_df)
    y = hourly_df[cfg.TARGET]
    t = table.index[10]
    assert np.isclose(table.loc[t, "lag_1"], y.shift(1).loc[t])
    window = y.loc[:t - pd.Timedelta(hours=1)].iloc[-24:]
    assert np.isclose(table.loc[t, "roll_mean_24"], window.mean())


def test_calendar_features_known_in_advance():
    idx = pd.date_range("2010-11-13", periods=48, freq="h")   # Saturday
    out = ft.add_time_features(pd.DataFrame(index=idx))
    assert out["is_weekend"].iloc[0] == 1
    assert out["hour"].iloc[5] == 5
    assert np.isclose(out["hour_sin"].iloc[6], 1.0)
