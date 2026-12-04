"""
Forecast evaluation.

All models are scored on exactly the same test hours.

* MAE   - mean absolute error (kW); robust, easy to interpret.
* RMSE  - root mean squared error (kW); penalises large misses (peaks).
* MASE  - MAE divided by the in-sample MAE of the daily seasonal naive
          forecast (Hyndman & Koehler, 2006). MASE < 1 means the model beats
          a "same hour yesterday" rule on the training data.
* Bias  - mean(forecast - actual); > 0 means systematic over-forecasting.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from . import config as cfg


def mae(y_true, y_pred) -> float:
    return float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred))))


def rmse(y_true, y_pred) -> float:
    return float(np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)))


def bias(y_true, y_pred) -> float:
    return float(np.mean(np.asarray(y_pred) - np.asarray(y_true)))


def mase_scale(y_train, seasonality: int = cfg.DAILY_PERIOD) -> float:
    """In-sample MAE of the seasonal naive forecast (denominator of MASE)."""
    y_train = np.asarray(y_train, dtype=float)
    return float(np.mean(np.abs(y_train[seasonality:] - y_train[:-seasonality])))


def mase(y_true, y_pred, y_train=None, seasonality: int = cfg.DAILY_PERIOD,
         scale: float | None = None) -> float:
    if scale is None:
        scale = mase_scale(y_train, seasonality)
    if scale == 0:
        return float("nan")
    return mae(y_true, y_pred) / scale


def evaluate_forecast(name: str, y_true: pd.Series, y_pred: pd.Series,
                      scale: float) -> dict:
    """One row of the model-comparison table."""
    y_pred = pd.Series(y_pred).reindex(y_true.index)
    valid = y_pred.notna() & y_true.notna()
    yt, yp = y_true[valid], y_pred[valid]
    return {
        "model": name,
        "MAE": mae(yt, yp),
        "RMSE": rmse(yt, yp),
        "MASE": mae(yt, yp) / scale,
        "Bias": bias(yt, yp),
        "n_hours": int(valid.sum()),
    }


def comparison_table(actual: pd.Series, forecasts: dict, scale: float,
                     reference: str | None = None) -> pd.DataFrame:
    """
    Metrics for every model. If `reference` is given, a column with the
    percentage MAE improvement over that model (the strongest benchmark)
    is added.
    """
    rows = [evaluate_forecast(n, actual, f, scale) for n, f in forecasts.items()
            if pd.Series(f).notna().any()]
    table = pd.DataFrame(rows)
    if reference is not None and reference in table["model"].values:
        ref_mae = table.loc[table["model"] == reference, "MAE"].iloc[0]
        table["MAE_skill_vs_best_benchmark_%"] = 100 * (1 - table["MAE"] / ref_mae)
    return table.sort_values("MAE").reset_index(drop=True)


def error_by_horizon(actual: pd.Series, forecast: pd.Series,
                     horizon: int = cfg.HORIZON) -> pd.Series:
    """MAE at each lead time 1..24 (origins are at midnight, so lead = hour+1)."""
    err = (forecast.reindex(actual.index) - actual).abs()
    lead = np.arange(len(actual)) % horizon + 1
    return err.groupby(lead).mean()


def error_by_hour(actual: pd.Series, forecast: pd.Series) -> pd.Series:
    """MAE by hour of day."""
    err = (forecast.reindex(actual.index) - actual).abs()
    return err.groupby(actual.index.hour).mean()


def interval_coverage(actual: pd.Series, lower: pd.Series,
                      upper: pd.Series) -> dict:
    """Empirical coverage and mean width of a prediction interval."""
    lo, hi = lower.reindex(actual.index), upper.reindex(actual.index)
    inside = (actual >= lo) & (actual <= hi)
    return {"coverage": float(inside.mean()),
            "mean_width_kW": float((hi - lo).mean())}


def diebold_mariano(actual: pd.Series, f1: pd.Series, f2: pd.Series,
                    h: int = cfg.HORIZON, power: int = 1) -> dict:
    """
    Diebold-Mariano test (with the Harvey-Leybourne-Newbold small-sample
    correction) of equal accuracy between forecasts f1 and f2.

    Loss = |error|**power. A negative statistic means f1 is more accurate.
    The long-run variance uses h-1 autocovariances because forecasts made
    from the same origin share information (errors are correlated).
    """
    e1 = (f1.reindex(actual.index) - actual).abs() ** power
    e2 = (f2.reindex(actual.index) - actual).abs() ** power
    d = (e1 - e2).dropna().values
    n = len(d)
    d_bar = d.mean()
    gamma = [np.sum((d[k:] - d_bar) * (d[:n - k] - d_bar)) / n for k in range(h)]
    var_d = (gamma[0] + 2 * sum(gamma[1:])) / n
    if var_d <= 0:
        var_d = gamma[0] / n  # fall back to the naive variance
    dm = d_bar / np.sqrt(var_d)
    correction = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    dm_hln = dm * correction
    p = 2 * stats.t.sf(np.abs(dm_hln), df=n - 1)
    return {"DM_stat": float(dm_hln), "p_value": float(p)}
