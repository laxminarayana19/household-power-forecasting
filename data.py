"""
Data acquisition and preparation.

Steps
-----
1. Download the UCI zip file (with a mirror as fallback) and extract it.
2. Parse the separate Date and Time columns into a single timestamp.
3. Convert the '?' missing-value markers to NaN.
4. Resample the one-minute readings to hourly means.
5. Impute the missing hours (short gaps: interpolation; long gaps:
   same hour one week earlier), keeping a flag of what was imputed.
6. Split the hourly series into train / validation / test periods.
"""

from __future__ import annotations

import urllib.request
from zipfile import ZipFile

import numpy as np
import pandas as pd

from . import config as cfg


# ------------------------------------------------------------------
# 1. Download
# ------------------------------------------------------------------
def download_data(force: bool = False) -> None:
    """Download and extract the raw text file if it is not present."""
    cfg.ensure_dirs()

    if cfg.TXT_PATH.exists() and not force:
        print(f"Raw data already present: {cfg.TXT_PATH}")
        return

    if not cfg.ZIP_PATH.exists() or force:
        last_error = None
        for url in cfg.DATA_URLS:
            try:
                print(f"Downloading {url} ...")
                urllib.request.urlretrieve(url, cfg.ZIP_PATH)
                break
            except Exception as err:  # network / HTTP errors
                print(f"  failed ({err}); trying next source")
                last_error = err
        else:
            raise RuntimeError(f"Could not download the dataset: {last_error}")

    with ZipFile(cfg.ZIP_PATH) as zf:
        # The mirror's zip contains extra macOS metadata; extract the txt only.
        member = [m for m in zf.namelist()
                  if m.endswith("household_power_consumption.txt")
                  and not m.startswith("__MACOSX")][0]
        with zf.open(member) as src, open(cfg.TXT_PATH, "wb") as dst:
            dst.write(src.read())
    print(f"Extracted to {cfg.TXT_PATH}")


# ------------------------------------------------------------------
# 2-3. Load and parse the minute-level file
# ------------------------------------------------------------------
def load_raw_minute_data() -> pd.DataFrame:
    """Return the minute-level data indexed by timestamp, '?' -> NaN."""
    download_data()

    df = pd.read_csv(cfg.TXT_PATH, sep=";", na_values="?", low_memory=False)

    # Date is dd/mm/yyyy (European format) - an explicit format avoids the
    # silent month/day swap that pandas' automatic parser can make.
    df.index = pd.to_datetime(df["Date"] + " " + df["Time"],
                              format="%d/%m/%Y %H:%M:%S")
    df.index.name = "datetime"
    df = df.drop(columns=["Date", "Time"]).astype(float).sort_index()
    return df


def missing_value_report(minute_df: pd.DataFrame) -> pd.DataFrame:
    """Summarise missing values at minute level."""
    n = len(minute_df)
    report = pd.DataFrame({
        "n_missing": minute_df.isna().sum(),
        "pct_missing": 100 * minute_df.isna().sum() / n,
    })
    # Check the timestamp grid is complete (no absent rows).
    full_index = pd.date_range(minute_df.index.min(),
                               minute_df.index.max(), freq="min")
    report.attrs["n_rows"] = n
    report.attrs["n_absent_timestamps"] = len(full_index.difference(minute_df.index))
    return report


def gap_lengths(series: pd.Series) -> pd.Series:
    """Length (in steps) of every run of consecutive NaNs in a series."""
    is_na = series.isna()
    run_id = (is_na != is_na.shift()).cumsum()
    runs = is_na.groupby(run_id).agg(["sum", "size"])
    runs = runs[runs["sum"] > 0]["size"]
    starts = [series.index[run_id == k][0] for k in runs.index]
    return pd.Series(runs.values, index=pd.DatetimeIndex(starts), name="gap_hours")


# ------------------------------------------------------------------
# 4-5. Resample and impute
# ------------------------------------------------------------------
def impute_hourly(hourly: pd.DataFrame,
                  max_interp: int = cfg.MAX_INTERPOLATE_HOURS) -> pd.DataFrame:
    """
    Fill missing hourly values.

    * Gaps of <= `max_interp` hours: linear interpolation (the signal
      changes little over a couple of hours).
    * Longer gaps (up to ~5 days in this data set): copy the value from
      the same hour one week earlier (or one week later if that is also
      missing). Linear interpolation over several days would wipe out the
      daily cycle and bias the seasonal models, whereas the weekly copy
      preserves a realistic daily/weekly shape.
    """
    out = hourly.copy()
    was_missing = out[cfg.TARGET].isna()

    # Linear interpolation limited to short gaps only.
    is_na = out[cfg.TARGET].isna()
    run_id = (is_na != is_na.shift()).cumsum()
    run_len = is_na.groupby(run_id).transform("sum")
    short_gap = is_na & (run_len <= max_interp)
    interpolated = out.interpolate(method="time", limit_area="inside")
    out.loc[short_gap] = interpolated.loc[short_gap]

    # Seasonal (weekly) fill for the remaining long gaps.
    for _ in range(4):  # repeat in case the previous week was also missing
        remaining = out[cfg.TARGET].isna()
        if not remaining.any():
            break
        last_week = out.shift(cfg.WEEKLY_PERIOD)
        next_week = out.shift(-cfg.WEEKLY_PERIOD)
        fill = last_week.where(last_week.notna(), next_week)
        out.loc[remaining] = fill.loc[remaining]

    out = out.ffill().bfill()  # safety net at the series edges
    out["imputed"] = was_missing.astype(int)
    return out


def make_hourly_dataset(save: bool = True) -> pd.DataFrame:
    """Full preparation: minute data -> clean, complete hourly data."""
    minute = load_raw_minute_data()

    # Hourly mean of the available minutes. An hour with no valid minute
    # becomes NaN and is imputed afterwards.
    hourly = minute.resample(cfg.FREQ).mean()

    # Drop the incomplete first hour and the partial final day.
    hourly = hourly.loc["2006-12-16 18:00:00":cfg.LAST_TIMESTAMP]
    hourly = hourly.asfreq(cfg.FREQ)

    hourly = impute_hourly(hourly)

    if save:
        cfg.ensure_dirs()
        hourly.to_csv(cfg.HOURLY_PATH)
        print(f"Saved hourly data: {cfg.HOURLY_PATH}  shape={hourly.shape}")
    return hourly


def load_hourly_dataset() -> pd.DataFrame:
    """Load the processed hourly file, creating it if necessary."""
    if not cfg.HOURLY_PATH.exists():
        return make_hourly_dataset(save=True)
    df = pd.read_csv(cfg.HOURLY_PATH, index_col=0, parse_dates=True)
    return df.asfreq(cfg.FREQ)


# ------------------------------------------------------------------
# 6. Train / validation / test split
# ------------------------------------------------------------------
def split_periods(index: pd.DatetimeIndex,
                  test_days: int = cfg.TEST_DAYS,
                  val_days: int = cfg.VAL_DAYS) -> dict:
    """
    Return the boundary timestamps of the three periods.

    train  : start ............ val_start - 1h
    val    : val_start ........ test_start - 1h   (model selection)
    test   : test_start ....... end               (final evaluation only)
    """
    end = index.max()
    test_start = end - pd.Timedelta(hours=test_days * 24 - 1)
    val_start = test_start - pd.Timedelta(hours=val_days * 24)
    return {
        "train_start": index.min(),
        "val_start": val_start,
        "test_start": test_start,
        "end": end,
    }


def forecast_origins(start: pd.Timestamp, n_days: int) -> list[pd.Timestamp]:
    """Midnight forecast origins: one 24-hour forecast per day."""
    return [start + pd.Timedelta(days=d) for d in range(n_days)]
