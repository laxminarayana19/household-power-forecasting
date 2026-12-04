"""
Feature engineering.

Two kinds of supervised tables are built:

1. `make_direct_table` - a *direct multi-horizon* table used for genuine
   24-hour-ahead forecasts. Each row is (forecast origin o, lead h) and
   only contains information available at time o (the last observed hour
   is o - 1h). The target is the value at t = o + h - 1h.

2. `make_one_step_table` - the classic table from the assignment README
   (lag_1, lag_24 ... computed from the actual series). In the test period
   its lag_1 is the *observed* value one hour earlier, so it produces
   1-hour-ahead, not 24-hour-ahead, forecasts. It is kept only to show
   why such a comparison would be unfair.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as cfg


# ------------------------------------------------------------------
# Calendar features (always known in advance)
# ------------------------------------------------------------------
def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Calendar features from the DatetimeIndex (README specification)."""
    out = df.copy()
    idx = out.index
    out["hour"] = idx.hour
    out["dayofweek"] = idx.dayofweek
    out["month"] = idx.month
    out["is_weekend"] = (idx.dayofweek >= 5).astype(int)
    out["hour_sin"] = np.sin(2 * np.pi * out["hour"] / 24)
    out["hour_cos"] = np.cos(2 * np.pi * out["hour"] / 24)
    out["dow_sin"] = np.sin(2 * np.pi * out["dayofweek"] / 7)
    out["dow_cos"] = np.cos(2 * np.pi * out["dayofweek"] / 7)
    out["month_sin"] = np.sin(2 * np.pi * out["month"] / 12)
    out["month_cos"] = np.cos(2 * np.pi * out["month"] / 12)
    doy = idx.dayofyear
    out["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    out["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    return out


def fourier_terms(index: pd.DatetimeIndex, period: int, k: int,
                  prefix: str) -> pd.DataFrame:
    """
    K pairs of sine/cosine terms for a seasonal period (in hours).
    Used as deterministic SARIMAX regressors for the weekly cycle, which
    a seasonal ARIMA with s = 168 could not estimate in reasonable time.
    """
    t = (index - pd.Timestamp("2006-12-18")) / pd.Timedelta(hours=1)  # a Monday
    t = np.asarray(t, dtype=float)
    cols = {}
    for j in range(1, k + 1):
        cols[f"{prefix}_sin{j}"] = np.sin(2 * np.pi * j * t / period)
        cols[f"{prefix}_cos{j}"] = np.cos(2 * np.pi * j * t / period)
    return pd.DataFrame(cols, index=index)


def calendar_exog(index: pd.DatetimeIndex) -> pd.DataFrame:
    """Calendar regressors for SARIMAX: weekly Fourier terms + weekend flag."""
    exog = fourier_terms(index, cfg.WEEKLY_PERIOD, k=3, prefix="week")
    exog["is_weekend"] = (index.dayofweek >= 5).astype(float)
    return exog


# ------------------------------------------------------------------
# Feature groups (used for the ablation study)
# ------------------------------------------------------------------
CALENDAR_FEATURES = [
    "lead", "origin_hour", "hour", "dayofweek", "month", "is_weekend",
    "hour_sin", "hour_cos", "dow_sin", "dow_cos", "month_sin", "month_cos",
    "doy_sin", "doy_cos",
]
LAG_FEATURES = [
    "y_lag_1", "y_lag_2", "y_lag_3", "y_lag_6", "y_lag_12",  # recent level
    "y_same_hour_lag_24", "y_same_hour_lag_48",                # yesterday
    "y_same_hour_lag_168", "y_same_hour_lag_336",              # last week(s)
]
ROLLING_FEATURES = [
    f"y_roll_{stat}_{w}" for w in (3, 6, 12, 24, 168) for stat in ("mean", "std")
] + ["y_same_hour_mean_7d", "y_same_hour_std_7d"]
MEASURED_LAGGED_FEATURES = [
    f"{c}_{suffix}" for c in cfg.MEASURED_COVARIATES
    for suffix in ("lag_1", "roll_mean_24")
]
MEASURED_FUTURE_FEATURES = [f"{c}_future" for c in cfg.MEASURED_COVARIATES]

FEATURE_GROUPS = {
    "A. Calendar only": CALENDAR_FEATURES,
    "B. + target lags": CALENDAR_FEATURES + LAG_FEATURES,
    "C. + rolling statistics": CALENDAR_FEATURES + LAG_FEATURES + ROLLING_FEATURES,
    "D. + lagged measured covariates": (CALENDAR_FEATURES + LAG_FEATURES
                                        + ROLLING_FEATURES + MEASURED_LAGGED_FEATURES),
    "E. + future measured covariates (conditional)": (
        CALENDAR_FEATURES + LAG_FEATURES + ROLLING_FEATURES
        + MEASURED_LAGGED_FEATURES + MEASURED_FUTURE_FEATURES),
}
REALISTIC_GROUP = "D. + lagged measured covariates"
CONDITIONAL_GROUP = "E. + future measured covariates (conditional)"


# ------------------------------------------------------------------
# Direct multi-horizon table
# ------------------------------------------------------------------
def _origin_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Features describing the state of the series at origin o.
    The value stored at row o uses observations up to o - 1h only
    (every series is shifted by at least one step).
    """
    y = df[cfg.TARGET]
    feats = {}
    for lag in (1, 2, 3, 6, 12):
        feats[f"y_lag_{lag}"] = y.shift(lag)
    past = y.shift(1)
    for w in (3, 6, 12, 24, 168):
        feats[f"y_roll_mean_{w}"] = past.rolling(w).mean()
        feats[f"y_roll_std_{w}"] = past.rolling(w).std()
    for c in cfg.MEASURED_COVARIATES:
        feats[f"{c}_lag_1"] = df[c].shift(1)
        feats[f"{c}_roll_mean_24"] = df[c].shift(1).rolling(24).mean()
    out = pd.DataFrame(feats, index=df.index)
    out["origin_hour"] = df.index.hour
    return out


def _target_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Features attached to the target hour t. Seasonal lags of 24 hours or
    more are always in the past for leads h <= 24, so they are legal.
    """
    y = df[cfg.TARGET]
    feats = {
        "y_same_hour_lag_24": y.shift(24),
        "y_same_hour_lag_48": y.shift(48),
        "y_same_hour_lag_168": y.shift(168),
        "y_same_hour_lag_336": y.shift(336),
    }
    same_hour = pd.concat([y.shift(24 * k) for k in range(1, 8)], axis=1)
    feats["y_same_hour_mean_7d"] = same_hour.mean(axis=1)
    feats["y_same_hour_std_7d"] = same_hour.std(axis=1)
    for c in cfg.MEASURED_COVARIATES:
        # Realised future value: NOT known at the origin -> conditional only.
        feats[f"{c}_future"] = df[c]
    cal = add_time_features(pd.DataFrame(index=df.index))
    out = pd.concat([pd.DataFrame(feats, index=df.index), cal], axis=1)
    out["target"] = y
    return out


def make_direct_table(df: pd.DataFrame, horizon: int = cfg.HORIZON,
                      origins: pd.DatetimeIndex | None = None) -> pd.DataFrame:
    """
    Build the (origin, lead) table.

    Parameters
    ----------
    df       : hourly data with the target and measured covariates.
    horizon  : maximum lead time in hours.
    origins  : forecast origins to include. Default: every hour.

    Returns a DataFrame with columns `origin`, `target_time`, `lead`,
    all features and `target`.
    """
    if horizon > cfg.DAILY_PERIOD:
        raise ValueError("Same-hour lags assume horizon <= 24 hours.")

    o_feat = _origin_features(df)
    t_feat = _target_features(df)
    n = len(df)
    index = df.index

    if origins is None:
        origin_pos = np.arange(n)
    else:
        origin_pos = index.get_indexer(pd.DatetimeIndex(origins))
        if (origin_pos < 0).any():
            raise KeyError("Some origins are not in the data index.")

    blocks = []
    for h in range(1, horizon + 1):
        target_pos = origin_pos + h - 1
        keep = target_pos < n
        op, tp = origin_pos[keep], target_pos[keep]
        block = pd.concat([
            o_feat.iloc[op].reset_index(drop=True),
            t_feat.iloc[tp].reset_index(drop=True),
        ], axis=1)
        block["origin"] = index[op]
        block["target_time"] = index[tp]
        block["lead"] = h
        blocks.append(block)

    table = pd.concat(blocks, ignore_index=True)
    feature_cols = FEATURE_GROUPS[CONDITIONAL_GROUP]
    table = table.dropna(subset=feature_cols + ["target"])
    return table.sort_values(["origin", "lead"]).reset_index(drop=True)


# ------------------------------------------------------------------
# One-step-ahead table (README style) - for the leakage illustration
# ------------------------------------------------------------------
def make_one_step_table(df: pd.DataFrame, target: str = cfg.TARGET) -> pd.DataFrame:
    """Lag and rolling features on the actual series (1-step-ahead only)."""
    out = add_time_features(df[[target]])
    for lag in (1, 2, 3, 6, 12, 24, 48, 168):
        out[f"lag_{lag}"] = out[target].shift(lag)
    for w in (3, 6, 12, 24, 168):
        out[f"roll_mean_{w}"] = out[target].shift(1).rolling(w).mean()
        out[f"roll_std_{w}"] = out[target].shift(1).rolling(w).std()
    return out.dropna()
