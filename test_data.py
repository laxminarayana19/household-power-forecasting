import numpy as np
import pandas as pd
import pytest

from household_power import config as cfg
from household_power import data


def test_impute_fills_short_and_long_gaps(hourly_df):
    df = hourly_df.copy()
    df.iloc[200:202, :] = np.nan          # 2-hour gap -> interpolation
    df.iloc[500:560, :] = np.nan          # 60-hour gap -> weekly copy
    out = data.impute_hourly(df)
    assert out[cfg.TARGET].isna().sum() == 0
    assert out["imputed"].sum() == 62
    # long gap is filled with the value from one week earlier
    np.testing.assert_allclose(out[cfg.TARGET].iloc[530],
                               hourly_df[cfg.TARGET].iloc[530 - 168])


def test_split_periods_are_ordered_and_sized():
    idx = pd.date_range("2010-01-01", "2010-11-25 23:00", freq="h")
    p = data.split_periods(idx)
    assert p["val_start"] < p["test_start"] <= p["end"]
    n_test = len(idx[idx >= p["test_start"]])
    n_val = len(idx[(idx >= p["val_start"]) & (idx < p["test_start"])])
    assert n_test == cfg.TEST_DAYS * 24
    assert n_val == cfg.VAL_DAYS * 24
    assert p["test_start"].hour == 0


@pytest.mark.skipif(not cfg.HOURLY_PATH.exists(), reason="run the pipeline first")
def test_processed_dataset_has_no_missing_target():
    df = data.load_hourly_dataset()
    assert df[cfg.TARGET].isna().sum() == 0
    assert df.index.is_monotonic_increasing
    assert (df.index.to_series().diff().dropna() == pd.Timedelta(hours=1)).all()
