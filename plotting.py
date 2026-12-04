"""
All figures used in the notebooks and the report.

Design choices: one colour per model, used consistently in every figure;
thin lines; light grid; every axis labelled with units. Figures are
saved at 200 dpi so they stay sharp when printed in the report.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import sys

import matplotlib

if "ipykernel" not in sys.modules:   # scripts: render to files without a display
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from scipy import stats
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

from . import config as cfg

# ------------------------------------------------------------------
# Style
# ------------------------------------------------------------------
INK = "#191919"
MUTED = "#666666"
GRID = "#e5e5e5"
GREY = "#9c9c9c"

MODEL_COLOURS = {
    "actual": INK,
    "seasonal_naive_weekly": "#257de0",
    "seasonal_naive_daily": "#5b9be6",
    "sarima": "#f47230",
    "sarimax_calendar": "#b8500f",
    "xgboost": "#00b894",
    "chronos_bolt": "#6a4ce2",
    "sarimax_measured_conditional": "#ee7fac",
    "xgboost_conditional": "#ec4647",
    "mean": GREY, "naive": GREY, "drift": GREY,
}

MODEL_LABELS = {
    "mean": "Mean",
    "naive": "Naive",
    "seasonal_naive_daily": "Seasonal naive (daily, lag 24)",
    "seasonal_naive_weekly": "Seasonal naive (weekly, lag 168)",
    "drift": "Drift",
    "sarima": "SARIMA (target only)",
    "sarimax_calendar": "SARIMAX + calendar terms",
    "sarimax_measured_conditional": "SARIMAX + measured vars (conditional)",
    "xgboost": "XGBoost (direct, realistic)",
    "xgboost_conditional": "XGBoost + future measured vars (conditional)",
    "chronos_bolt": "Chronos-Bolt (zero-shot)",
}


def set_style():
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 200,
        "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
        "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 8.5,
        "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False,
        "lines.linewidth": 1.4, "legend.frameon": False,
    })


set_style()


def save(fig, name: str):
    """Save a figure into outputs/figures and close it."""
    cfg.ensure_dirs()
    path = cfg.FIGURE_DIR / name
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def label(name: str) -> str:
    return MODEL_LABELS.get(name, name)


def colour(name: str) -> str:
    return MODEL_COLOURS.get(name, GREY)


# ------------------------------------------------------------------
# Exploratory analysis
# ------------------------------------------------------------------
def plot_overview(df: pd.DataFrame):
    """Daily means and 30-day rolling mean / SD of the hourly series."""
    y = df[cfg.TARGET]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.4), sharex=True)

    daily = y.resample("D").mean()
    axes[0].plot(daily.index, daily.values, color="#257de0", linewidth=0.7)
    axes[0].set_ylabel("Daily mean (kW)")
    axes[0].set_title("(a) Daily mean: winter peaks, August holiday dips")

    roll_mean = y.rolling(24 * 30).mean()
    roll_std = y.rolling(24 * 30).std()
    axes[1].plot(roll_mean.index, roll_mean, color="#257de0", label="30-day rolling mean")
    axes[1].plot(roll_std.index, roll_std, color="#f47230", label="30-day rolling SD")
    axes[1].set_ylabel("kW")
    axes[1].set_title("(b) Rolling mean and SD move with the season")
    axes[1].legend(loc="upper right", fontsize=8)
    for ax in axes:
        ax.xaxis.set_major_locator(mdates.YearLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax.set_xlabel("Date")
    fig.tight_layout()
    return fig


def plot_seasonal_profiles(df: pd.DataFrame, profile: pd.DataFrame):
    """Hour x weekday heat map, weekday/weekend profiles, monthly boxplot."""
    y = df[cfg.TARGET]
    fig = plt.figure(figsize=(11, 5.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1])

    ax = fig.add_subplot(gs[0, :])
    im = ax.imshow(profile.values, aspect="auto", cmap="Blues", origin="upper")
    ax.set_yticks(range(7), ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
    ax.set_xticks(range(0, 24, 2), [f"{h:02d}" for h in range(0, 24, 2)])
    ax.set_xlabel("Hour of day")
    ax.set_title("(a) Mean demand by hour and weekday (kW)")
    ax.grid(False)
    fig.colorbar(im, ax=ax, label="kW", fraction=0.025, pad=0.01)

    ax = fig.add_subplot(gs[1, 0])
    frame = pd.DataFrame({"y": y, "hour": y.index.hour,
                          "weekend": y.index.dayofweek >= 5})
    for is_we, col, name in [(False, "#257de0", "Weekday"), (True, "#f47230", "Weekend")]:
        prof = frame[frame.weekend == is_we].groupby("hour")["y"]
        m, q1, q3 = prof.mean(), prof.quantile(0.25), prof.quantile(0.75)
        ax.plot(m.index, m.values, color=col, label=f"{name} mean", linewidth=2)
        ax.fill_between(m.index, q1, q3, color=col, alpha=0.15)
    ax.set_xlabel("Hour of day")
    ax.set_ylabel("kW")
    ax.set_title("(b) Daily profile (band = interquartile range)")
    ax.legend(loc="upper left")

    ax = fig.add_subplot(gs[1, 1])
    daily = y.resample("D").mean()
    groups = [daily[daily.index.month == m].values for m in range(1, 13)]
    ax.boxplot(groups, tick_labels=list("JFMAMJJASOND"), showfliers=False,
               medianprops={"color": "#f47230"},
               boxprops={"color": MUTED}, whiskerprops={"color": MUTED},
               capprops={"color": MUTED})
    ax.set_xlabel("Month")
    ax.set_ylabel("Daily mean (kW)")
    ax.set_title("(c) Annual seasonality of daily demand")
    fig.tight_layout()
    return fig


def plot_decomposition(mstl_result):
    """Observed, trend, daily and weekly seasonal components and remainder."""
    comps = [("Observed", mstl_result.observed),
             ("Trend", mstl_result.trend)]
    for col in mstl_result.seasonal.columns:
        period = col.split("_")[-1]
        comps.append((f"Seasonal ({period} h)", mstl_result.seasonal[col]))
    comps.append(("Remainder", mstl_result.resid))

    fig, axes = plt.subplots(len(comps), 1, figsize=(10, 7), sharex=True)
    for ax, (name, series) in zip(axes, comps):
        ax.plot(series.index, series.values, color="#257de0", linewidth=0.7)
        ax.set_ylabel(f"{name}\n(kW)", fontsize=8.5)
    axes[0].set_title("MSTL decomposition of the last 8 training weeks")
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    axes[-1].set_xlabel("Date (2010)")
    fig.tight_layout()
    return fig


def plot_acf_pacf(y: pd.Series, lags: int = 200):
    """ACF and PACF for the level, seasonal difference, and both differences."""
    versions = [
        ("Level", y),
        ("Seasonal difference (lag 24)", y.diff(24)),
        ("Seasonal + first difference", y.diff(24).diff()),
    ]
    fig, axes = plt.subplots(3, 2, figsize=(11, 6.3))
    for row, (name, s) in enumerate(versions):
        s = s.dropna()
        plot_acf(s, lags=lags, ax=axes[row, 0], markersize=2, color="#257de0",
                 vlines_kwargs={"colors": "#257de0", "linewidth": 0.6})
        plot_pacf(s, lags=lags, ax=axes[row, 1], markersize=2, method="ywm",
                  color="#f47230", vlines_kwargs={"colors": "#f47230", "linewidth": 0.6})
        axes[row, 0].set_title(f"ACF - {name}")
        axes[row, 1].set_title(f"PACF - {name}")
        for ax in axes[row]:
            for k in (24, 48, 168):
                ax.axvline(k, color=GREY, linestyle=":", linewidth=0.8)
            ax.set_ylim(-0.6, 1.05)
    for ax in axes[-1]:
        ax.set_xlabel("Lag (hours); dotted lines at 24, 48 and 168")
    fig.tight_layout()
    return fig


def plot_covariates(df: pd.DataFrame):
    """Correlations between target and measured variables."""
    cols = [cfg.TARGET] + cfg.MEASURED_COVARIATES + cfg.SUB_METERING
    corr = df[cols].corr()
    short = ["Active P", "Reactive P", "Voltage", "Intensity", "Sub 1", "Sub 2", "Sub 3"]

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2),
                             gridspec_kw={"width_ratios": [1.15, 1]})
    ax = axes[0]
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols)), short, rotation=45, ha="right")
    ax.set_yticks(range(len(cols)), short)
    for i in range(len(cols)):
        for j in range(len(cols)):
            ax.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center",
                    fontsize=7, color="white" if abs(corr.values[i, j]) > 0.6 else INK)
    ax.grid(False)
    ax.set_title("(a) Pearson correlation (hourly)")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)

    ax = axes[1]
    sample = df.sample(5000, random_state=cfg.RANDOM_STATE)
    ax.scatter(sample["Global_intensity"], sample[cfg.TARGET], s=4,
               alpha=0.3, color="#257de0", edgecolors="none")
    ax.set_xlabel("Global intensity (A)")
    ax.set_ylabel("Global active power (kW)")
    ax.set_title("(b) Intensity is almost a rescaled target")
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------
# SARIMA
# ------------------------------------------------------------------
def plot_aic_grid(grid: pd.DataFrame):
    """AIC heat maps over (p, q) for each d."""
    ds = sorted(grid["d"].unique())
    fig, axes = plt.subplots(1, len(ds), figsize=(11, 3.6))
    for ax, d in zip(np.atleast_1d(axes), ds):
        gd = grid[grid["d"] == d]
        sub = gd.pivot(index="p", columns="q", values="AIC")
        conv = gd.pivot(index="p", columns="q", values="converged").astype(bool)
        im = ax.imshow(sub.values, cmap="Blues_r", origin="lower")
        valid = np.where(conv.values, sub.values, np.nan)
        best = np.unravel_index(np.nanargmin(valid), sub.shape)
        bad = np.argwhere(~conv.values)
        if len(bad):
            ax.scatter(bad[:, 1], bad[:, 0], marker="x", s=25, color=INK,
                       linewidths=0.8, label="not converged")
        ax.scatter(best[1], best[0], marker="*", s=120, color="#f47230",
                   label=f"min AIC, converged (p={sub.index[best[0]]}, q={sub.columns[best[1]]})")
        ax.set_xticks(range(sub.shape[1]), sub.columns)
        ax.set_yticks(range(sub.shape[0]), sub.index)
        ax.set_xlabel("q (MA order)")
        ax.set_ylabel("p (AR order)")
        ax.set_title(f"d = {d}")
        ax.grid(False)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), fontsize=7.5, ncols=1)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03, label="AIC")
    fig.suptitle("AIC of SARIMA(p,d,q)(0,1,0)[24] over the full grid", y=1.02)
    fig.tight_layout()
    return fig


def plot_residual_diagnostics(resid: pd.Series, title: str):
    """Residuals over time, ACF, histogram vs normal, Q-Q plot."""
    resid = resid.dropna()
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.2),
                             gridspec_kw={"width_ratios": [1.4, 1.2, 1, 1]})
    axes = np.array(axes).reshape(2, 2)

    axes[0, 0].plot(resid.index, resid.values, color="#257de0", linewidth=0.5)
    axes[0, 0].axhline(0, color=INK, linewidth=0.8)
    axes[0, 0].set_title("(a) Residuals over time")
    axes[0, 0].tick_params(axis="x", rotation=45)
    axes[0, 0].set_ylabel("Residual (kW)")
    axes[0, 0].xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))

    plot_acf(resid, lags=200, ax=axes[0, 1], markersize=2, color="#257de0",
             vlines_kwargs={"colors": "#257de0", "linewidth": 0.6})
    for k in (24, 168):
        axes[0, 1].axvline(k, color=GREY, linestyle=":", linewidth=0.8)
    axes[0, 1].set_ylim(-0.3, 0.3)
    axes[0, 1].set_title("(b) ACF (dotted: lags 24, 168)")
    axes[0, 1].set_xlabel("Lag (hours)")

    axes[1, 0].hist(resid, bins=60, density=True, color="#257de0", alpha=0.6)
    x = np.linspace(resid.min(), resid.max(), 200)
    axes[1, 0].plot(x, stats.norm.pdf(x, resid.mean(), resid.std()),
                    color="#f47230", label="Normal fit")
    axes[1, 0].set_title(f"(c) Skew {stats.skew(resid):.2f}, "
                         f"excess kurtosis {stats.kurtosis(resid):.1f}")
    axes[1, 0].set_xlabel("Residual (kW)")
    axes[1, 0].set_ylabel("Density")
    axes[1, 0].legend(fontsize=7, loc="upper left")

    (osm, osr), (slope, intercept, _) = stats.probplot(resid, dist="norm")
    axes[1, 1].scatter(osm, osr, s=4, color="#257de0", alpha=0.5)
    axes[1, 1].plot(osm, slope * osm + intercept, color="#f47230")
    axes[1, 1].set_title("(d) Normal Q-Q plot")
    axes[1, 1].set_xlabel("Theoretical quantile")
    axes[1, 1].set_ylabel("Sample quantile (kW)")
    fig.suptitle(title, y=1.01)
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------
# Forecasts
# ------------------------------------------------------------------
def plot_all_forecasts_small_multiples(actual: pd.Series, forecasts: dict):
    """One panel per model over the whole 14-day test period."""
    names = list(forecasts)
    ncols = 2
    nrows = int(np.ceil(len(names) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(11, 1.2 * nrows + 0.7),
                             sharex=True, sharey=True)
    axes = np.atleast_2d(axes)
    for ax, name in zip(axes.flat, names):
        ax.plot(actual.index, actual.values, color=INK, linewidth=0.8, label="Actual")
        ax.plot(forecasts[name].index, forecasts[name].values,
                color=colour(name) if colour(name) != GREY else "#257de0",
                linewidth=1.0, label="Forecast")
        ax.set_title(label(name), fontsize=9.5, loc="left")
        for day in pd.date_range(actual.index[0], actual.index[-1], freq="D"):
            ax.axvline(day, color=GRID, linewidth=0.5, zorder=0)
    for ax in axes.flat[len(names):]:
        ax.set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel("kW")
    for ax in axes[-1]:
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    handles, labels_ = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, ["Actual", "24-h-ahead forecast (new origin each midnight)"],
               loc="upper center", ncols=2, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    return fig


def plot_final_day(history: pd.Series, actual: pd.Series, forecasts: dict,
                   intervals: dict, title: str, benchmark: str = "seasonal_naive_daily"):
    """
    Last 24-hour forecast of the key models with 80% prediction intervals,
    plus two days of preceding history for context. Left: the strongest
    benchmark and SARIMA; right: the benchmark, XGBoost and (if run) Chronos.
    """
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9), sharey=True)
    hist = history.iloc[-48:]
    for ax, group in zip(axes, [[benchmark, "sarima"],
                                [benchmark, "xgboost", "chronos_bolt"]]):
        ax.plot(hist.index, hist.values, color=GREY, linewidth=1, label="History")
        ax.plot(actual.index, actual.values, color=INK, linewidth=1.8, label="Actual")
        for name in group:
            if name not in forecasts:
                continue
            f = forecasts[name]
            ax.plot(f.index, f.values, color=colour(name), linewidth=1.6, label=label(name))
            if name in intervals:
                lo, hi = intervals[name]
                ax.fill_between(lo.index, lo.values, hi.values, color=colour(name),
                                alpha=0.18, linewidth=0, label="80% prediction interval")
        ax.axvline(actual.index[0], color=MUTED, linestyle="--", linewidth=0.8)
        ax.axhline(0, color=MUTED, linewidth=0.6)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b\n%H:%M"))
        ax.set_xlabel("Time (dashed line = forecast origin)")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncols=2, fontsize=8)
    axes[0].set_ylabel("Global active power (kW)")
    fig.suptitle(title, y=1.0)
    fig.tight_layout()
    return fig


def plot_overlay_test(actual: pd.Series, forecasts: dict, names: list[str],
                      days: int = 4):
    """Overlay of the main models on the last few test days (readable zoom)."""
    a = actual.iloc[-days * 24:]
    fig, ax = plt.subplots(figsize=(11, 3.8))
    ax.plot(a.index, a.values, color=INK, linewidth=1.8, label="Actual")
    for name in names:
        if name in forecasts:
            f = forecasts[name].reindex(a.index)
            ax.plot(f.index, f.values, color=colour(name), linewidth=1.3, label=label(name))
    ax.set_ylabel("Global active power (kW)")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%a %d %b"))
    ax.legend(loc="upper center", ncols=3, bbox_to_anchor=(0.5, 1.18))
    fig.tight_layout()
    return fig


def plot_error_diagnostics(actual: pd.Series, forecasts: dict, names: list[str]):
    """MAE by lead time and by hour of day, and the error distribution."""
    from .evaluation import error_by_horizon
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.3))
    for name in names:
        if name not in forecasts:
            continue
        f = forecasts[name]
        eh = error_by_horizon(actual, f)
        axes[0].plot(eh.index, eh.values, color=colour(name), label=label(name))
        daily = (f.reindex(actual.index) - actual).abs().resample("D").mean()
        axes[1].plot(daily.index, daily.values, color=colour(name), marker="o", markersize=3)
        err = (f.reindex(actual.index) - actual).dropna()
        axes[2].hist(err, bins=40, histtype="step", density=True,
                     color=colour(name), linewidth=1.3)
    axes[0].set_title("(a) MAE by forecast lead time")
    axes[0].set_xlabel("Lead time h (target hour = h - 1, origin 00:00)")
    axes[0].set_ylabel("MAE (kW)")
    axes[1].set_title("(b) MAE of each daily forecast")
    axes[1].set_xlabel("Forecast day")
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    axes[1].tick_params(axis="x", rotation=45)
    axes[1].set_ylabel("MAE (kW)")
    axes[2].set_title("(c) Error distribution")
    axes[2].set_xlabel("Forecast - actual (kW)")
    axes[2].set_ylabel("Density")
    axes[2].axvline(0, color=INK, linewidth=0.8)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center",
               ncols=min(len(names), 4), bbox_to_anchor=(0.5, 1.08))
    fig.tight_layout()
    return fig


def plot_metric_bars(table: pd.DataFrame, reference: str):
    """Horizontal bars of test MAE and RMSE, reference benchmark marked."""
    t = table.sort_values("MAE", ascending=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 0.38 * len(t) + 1.2), sharey=True)
    ylabels = [label(m) for m in t["model"]]
    for ax, metric in zip(axes, ["MAE", "RMSE"]):
        cols = [colour(m) if colour(m) != GREY else "#bdbdbd" for m in t["model"]]
        ax.barh(ylabels, t[metric], color=cols, height=0.65)
        ref = t.loc[t["model"] == reference, metric].iloc[0]
        ax.axvline(ref, color=INK, linestyle="--", linewidth=0.9,
                   label="Strongest benchmark")
        for y_, v in enumerate(t[metric]):
            ax.text(v + 0.005, y_, f"{v:.3f}", va="center", fontsize=8, color=INK)
        ax.set_xlabel(f"Test {metric} (kW)")
        ax.grid(axis="y", visible=False)
    axes[0].invert_yaxis()
    axes[0].legend(loc="lower right")
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------
# Feature model
# ------------------------------------------------------------------
def plot_feature_importance(gain: pd.Series, perm: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4),
                             gridspec_kw={"width_ratios": [1.2, 1]})
    g = gain.iloc[:15][::-1]
    axes[0].barh(g.index, g.values, color="#00b894", height=0.65)
    axes[0].set_xlabel("Share of total gain")
    axes[0].set_title("(a) XGBoost gain importance (top 15 features)")
    axes[0].grid(axis="y", visible=False)

    p = perm.iloc[::-1]
    axes[1].barh(p["feature_group"], p["MAE_increase"], xerr=p["MAE_increase_sd"],
                 color="#00b894", height=0.6)
    axes[1].set_xlabel("Increase in validation MAE when shuffled (kW)")
    axes[1].set_title("(b) Grouped permutation importance")
    axes[1].grid(axis="y", visible=False)
    fig.tight_layout()
    return fig


def plot_ablation(ablation: pd.DataFrame, reference_mae: float):
    t = ablation.copy()
    fig, ax = plt.subplots(figsize=(9, 3.2))
    cols = ["#00b894"] * (len(t) - 1) + ["#ec4647"]
    ax.barh(t["feature_set"], t["test_MAE"], color=cols, height=0.6)
    ax.axvline(reference_mae, color=INK, linestyle="--", linewidth=0.9,
               label="Strongest benchmark")
    for y_, v in enumerate(t["test_MAE"]):
        ax.text(v + 0.004, y_, f"{v:.3f}", va="center", fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Test MAE (kW)")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right")
    ax.set_title("XGBoost feature ablation (cumulative feature groups)")
    fig.tight_layout()
    return fig
