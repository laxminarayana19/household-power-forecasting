"""
Exploratory and stationarity analysis.

* ADF test   : H0 = the series has a unit root (non-stationary).
* KPSS test  : H0 = the series is (level-)stationary.
  Using both guards against the low power of either test on its own:
  a series is treated as stationary only when ADF rejects AND KPSS does
  not reject.
* STL / MSTL decomposition into trend, daily and weekly seasonality.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller, kpss
from statsmodels.tsa.seasonal import MSTL
from statsmodels.stats.diagnostic import acorr_ljungbox

from . import config as cfg


def adf_kpss(series: pd.Series, name: str) -> dict:
    """Run ADF and KPSS on one series and return a summary row."""
    x = series.dropna().values
    with warnings.catch_warnings():
        # KPSS warns when the p-value is outside its lookup table (0.01-0.1);
        # newer statsmodels also warns about the adfuller return type.
        warnings.simplefilter("ignore")
        adf_stat, adf_p, adf_lags, *_ = adfuller(x, autolag="AIC")
        kpss_stat, kpss_p, *_ = kpss(x, regression="c", nlags="auto")
    stationary = (adf_p < 0.05) and (kpss_p > 0.05)
    return {
        "series": name,
        "ADF_stat": adf_stat,
        "ADF_p": adf_p,
        "ADF_lags": adf_lags,
        "KPSS_stat": kpss_stat,
        "KPSS_p": kpss_p,
        "conclusion": "stationary" if stationary else "non-stationary",
    }


def differencing_versions(y: pd.Series) -> dict[str, pd.Series]:
    """The transformations whose stationarity is compared in the report."""
    return {
        "Hourly level": y,
        "First difference (d=1)": y.diff(),
        "Second difference (d=2)": y.diff().diff(),
        "Seasonal difference (D=1, s=24)": y.diff(cfg.DAILY_PERIOD),
        "Seasonal + first difference": y.diff(cfg.DAILY_PERIOD).diff(),
        "Daily mean level": y.resample("D").mean(),
        "Daily mean, weekly difference": y.resample("D").mean().diff(7),
    }


def stationarity_table(y: pd.Series) -> pd.DataFrame:
    """ADF + KPSS for every differencing option."""
    rows = [adf_kpss(s, name) for name, s in differencing_versions(y).items()]
    return pd.DataFrame(rows)


def rolling_stats(y: pd.Series, window: int = 24 * 30) -> pd.DataFrame:
    """30-day rolling mean and standard deviation (visual stationarity check)."""
    return pd.DataFrame({
        "rolling_mean": y.rolling(window).mean(),
        "rolling_std": y.rolling(window).std(),
    })


def mstl_decomposition(y: pd.Series, weeks: int = 8):
    """
    Multiple-seasonal STL decomposition (daily + weekly) on a recent window.

    A window is used because MSTL on 34,000 hourly points is slow and the
    seasonal shape drifts across the four years anyway.
    """
    window = y.iloc[-weeks * cfg.WEEKLY_PERIOD:]
    return MSTL(window, periods=(cfg.DAILY_PERIOD, cfg.WEEKLY_PERIOD)).fit()


def seasonal_strength(y: pd.Series, weeks: int = 52) -> pd.DataFrame:
    """
    Strength of trend and each seasonal component (Wang, Smith & Hyndman
    2006): F = max(0, 1 - Var(R) / Var(S + R)). Values near 1 mean a strong
    component.
    """
    window = y.iloc[-weeks * cfg.WEEKLY_PERIOD:]
    res = MSTL(window, periods=(cfg.DAILY_PERIOD, cfg.WEEKLY_PERIOD)).fit()
    r = res.resid
    out = {"trend": max(0.0, 1 - r.var() / (res.trend + r).var())}
    for col in res.seasonal.columns:
        out[col] = max(0.0, 1 - r.var() / (res.seasonal[col] + r).var())
    return pd.DataFrame([out])


def ljung_box(resid: pd.Series, lags=(24, 48, 168)) -> pd.DataFrame:
    """Ljung-Box test for remaining autocorrelation in residuals."""
    out = acorr_ljungbox(resid.dropna(), lags=list(lags), return_df=True)
    out.index.name = "lag"
    return out.reset_index()


def hourly_profile(y: pd.Series) -> pd.DataFrame:
    """Mean demand for each hour-of-day x day-of-week (for a heat map)."""
    frame = pd.DataFrame({"y": y, "hour": y.index.hour, "dow": y.index.dayofweek})
    return frame.pivot_table(index="dow", columns="hour", values="y", aggfunc="mean")


def summary_statistics(df: pd.DataFrame) -> pd.DataFrame:
    """Descriptive statistics of the hourly variables."""
    cols = [cfg.TARGET] + cfg.MEASURED_COVARIATES + cfg.SUB_METERING
    return df[cols].describe().T
