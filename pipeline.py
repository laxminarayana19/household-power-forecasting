"""
End-to-end forecasting pipeline.

Each stage is a separate function so the notebooks can run (and explain)
one stage at a time, while `scripts/run_pipeline.py` runs them all.

Evaluation design (identical for every model)
---------------------------------------------
* Hourly data, target = Global_active_power (kW).
* Forecast origin = midnight; horizon = next 24 hours (00:00-23:00).
* Validation = 14 daily origins before the test period. Used for ALL
  modelling choices (strongest benchmark, SARIMA variant, XGBoost
  hyper-parameters) so that the test set is never used for selection.
* Test = the final 14 complete days (14 origins x 24 h = 336 hours).
"""

from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

from . import config as cfg
from . import analysis, data, evaluation, features, plotting
from .models import benchmarks, feature_models, foundation, sarimax


# ==================================================================
# Stage 1 - data
# ==================================================================
def stage_data() -> pd.DataFrame:
    cfg.ensure_dirs()
    hourly = data.make_hourly_dataset(save=True)

    minute = data.load_raw_minute_data()
    report = data.missing_value_report(minute)
    report.to_csv(cfg.METRICS_DIR / "missing_values_minute.csv")

    raw_hourly = minute.resample(cfg.FREQ).mean().loc[:cfg.LAST_TIMESTAMP]
    gaps = data.gap_lengths(raw_hourly[cfg.TARGET])
    gaps.to_csv(cfg.METRICS_DIR / "hourly_gaps.csv")

    info = {
        "n_minute_rows": int(len(minute)),
        "n_minute_missing": int(minute[cfg.TARGET].isna().sum()),
        "pct_minute_missing": float(100 * minute[cfg.TARGET].isna().mean()),
        "n_absent_timestamps": int(report.attrs["n_absent_timestamps"]),
        "n_hours": int(len(hourly)),
        "n_hours_imputed": int(hourly["imputed"].sum()),
        "n_gaps": int(len(gaps)),
        "longest_gap_hours": int(gaps.max()),
        "longest_gap_start": str(gaps.idxmax()),
        "start": str(hourly.index.min()),
        "end": str(hourly.index.max()),
    }
    _save_json(info, "data_summary.json")
    analysis.summary_statistics(hourly).to_csv(cfg.METRICS_DIR / "summary_statistics.csv")
    return hourly


# ==================================================================
# Stage 2 - exploratory and stationarity analysis
# ==================================================================
def stage_eda(hourly: pd.DataFrame, periods: dict) -> dict:
    y = hourly[cfg.TARGET]
    y_train = y.loc[:periods["test_start"] - pd.Timedelta(hours=1)]

    plotting.save(plotting.plot_overview(hourly), "eda_overview.png")
    profile = analysis.hourly_profile(y_train)
    plotting.save(plotting.plot_seasonal_profiles(hourly.loc[y_train.index], profile),
                  "eda_seasonal_profiles.png")
    plotting.save(plotting.plot_covariates(hourly.loc[y_train.index]), "eda_covariates.png")

    window = y.loc[:periods["val_start"] - pd.Timedelta(hours=1)]
    mstl = analysis.mstl_decomposition(window, weeks=8)
    plotting.save(plotting.plot_decomposition(mstl), "eda_decomposition.png")

    # ACF/PACF on the last year of training data (full 4 years is
    # dominated by the annual cycle and is slow to plot).
    plotting.save(plotting.plot_acf_pacf(window.iloc[-365 * 24:]), "eda_acf_pacf.png")

    station = analysis.stationarity_table(y_train)
    station.to_csv(cfg.METRICS_DIR / "stationarity_tests.csv", index=False)
    strength = analysis.seasonal_strength(window)
    strength.to_csv(cfg.METRICS_DIR / "seasonal_strength.csv", index=False)

    # Level of demand in the test-period calendar window in every year:
    # shows whether "the same time last year" is a reliable guide.
    t0, t1 = periods["test_start"], periods["end"]
    level = {yr: y.loc[t0.replace(year=yr):t1.replace(year=yr)].mean()
             for yr in sorted(set(y.index.year)) if t0.replace(year=yr) >= y.index[0]}
    pd.Series(level, name="mean_kW").rename_axis("year").to_csv(
        cfg.METRICS_DIR / "test_window_level_by_year.csv")
    print(station.round(4).to_string())
    return {"stationarity": station, "strength": strength}


# ==================================================================
# Stage 3 - benchmarks
# ==================================================================
def stage_benchmarks(y: pd.Series, origins_val, origins_test) -> dict:
    return {
        "val": benchmarks.rolling_benchmark_forecasts(y, origins_val),
        "test": benchmarks.rolling_benchmark_forecasts(y, origins_test),
    }


# ==================================================================
# Stage 4/5 - SARIMA and SARIMAX
# ==================================================================
def _sarima_window(y, end, weeks=cfg.SARIMA_FIT_WEEKS):
    end = end - pd.Timedelta(hours=1)
    return y.loc[end - pd.Timedelta(hours=weeks * 168 - 1):end]


def stage_sarima_order_selection(y: pd.Series, periods: dict, station: pd.DataFrame,
                                 use_cache: bool = True) -> dict:
    grid_path = cfg.METRICS_DIR / "sarima_aic_grid.csv"
    seas_path = cfg.METRICS_DIR / "sarima_seasonal_search.csv"
    window = _sarima_window(y, periods["val_start"])

    if use_cache and grid_path.exists():
        print("Using cached SARIMA AIC grid.")
        grid = pd.read_csv(grid_path)
    else:
        t0 = time.time()
        grid = sarimax.grid_search_orders(window)
        print(f"Grid search took {time.time() - t0:.0f} s")
        grid.to_csv(grid_path, index=False)

    # d from the unit-root tests on the seasonally differenced series.
    row = station.set_index("series").loc["Seasonal difference (D=1, s=24)"]
    d = 0 if row["conclusion"] == "stationary" else 1
    order = sarimax.select_order(grid, d)
    print(f"Selected non-seasonal order (from tests d={d}, AIC for p,q): {order}")

    if use_cache and seas_path.exists():
        seas = pd.read_csv(seas_path)
    else:
        seas = sarimax.seasonal_search(window, order)
        seas.to_csv(seas_path, index=False)
    best = seas.sort_values("AIC").iloc[0]
    seasonal_order = (int(best["P"]), int(best["D"]), int(best["Q"]), cfg.DAILY_PERIOD)
    print(f"Selected seasonal order: {seasonal_order}")
    plotting.save(plotting.plot_aic_grid(grid), "sarima_aic_grid.png")
    return {"grid": grid, "order": order, "seasonal_order": seasonal_order,
            "seasonal_search": seas, "d_from_tests": d}


def stage_sarimax_forecasts(hourly: pd.DataFrame, periods: dict, order, seasonal_order,
                            origins_val, origins_test) -> dict:
    """
    Three variants, each fitted twice (once before validation, once before
    test, always on the preceding 8 weeks):

    * sarima                        - target only (a genuine forecast)
    * sarimax_calendar              - + weekly Fourier terms and weekend flag
                                      (known in advance: genuine forecast)
    * sarimax_measured_conditional  - + realised reactive power, voltage and
                                      intensity (NOT known in advance:
                                      conditional forecast)
    """
    y = hourly[cfg.TARGET]
    exogs = {
        "sarima": None,
        "sarimax_calendar": features.calendar_exog(hourly.index),
        "sarimax_measured_conditional": hourly[cfg.MEASURED_COVARIATES],
    }
    out = {"val": {}, "test": {}, "fits": {}, "intervals": {}}
    for name, X in exogs.items():
        for split, start, origins in [("val", periods["val_start"], origins_val),
                                      ("test", periods["test_start"], origins_test)]:
            yw = _sarima_window(y, start)
            Xw = None if X is None else X.loc[yw.index]
            t0 = time.time()
            fit = sarimax.fit_sarimax(yw, order, seasonal_order, exog=Xw)
            fc = sarimax.rolling_forecast(fit, y, origins, exog=X,
                                          history_start=yw.index[0])
            print(f"  {name:30s} {split:4s} fitted in {time.time() - t0:5.0f} s "
                  f"(AIC {fit.aic:.1f})")
            out[split][name] = fc["forecast"].rename(name)
            out["intervals"].setdefault(split, {})[name] = fc
            if split == "test":
                out["fits"][name] = fit
    return out


def stage_sarima_diagnostics(fit, name: str = "sarima") -> pd.DataFrame:
    resid = sarimax.model_residuals(fit)
    plotting.save(plotting.plot_residual_diagnostics(
        resid, f"Residual diagnostics: SARIMA{fit.model.order}x"
               f"{fit.model.seasonal_order}, target only"),
        f"{name}_residual_diagnostics.png")
    lb = analysis.ljung_box(resid)
    lb.to_csv(cfg.METRICS_DIR / f"{name}_ljung_box.csv", index=False)
    with open(cfg.METRICS_DIR / f"{name}_summary.txt", "w") as fh:
        fh.write(str(fit.summary()))
    return lb


# ==================================================================
# Stage 6 - feature-based model (XGBoost)
# ==================================================================
def stage_feature_model(hourly: pd.DataFrame, periods: dict,
                        origins_val, origins_test) -> dict:
    t0 = time.time()
    df = hourly[[cfg.TARGET] + cfg.MEASURED_COVARIATES]
    all_origins = df.index[::cfg.XGB_ORIGIN_STRIDE]
    table = features.make_direct_table(df, origins=all_origins)
    val_table = features.make_direct_table(df, origins=origins_val)
    test_table = features.make_direct_table(df, origins=origins_test)
    train = table[table["target_time"] < periods["val_start"]]
    train_val = table[table["target_time"] < periods["test_start"]]
    print(f"Direct table: {len(train):,} training rows, {len(val_table)} validation, "
          f"{len(test_table)} test rows ({time.time() - t0:.0f} s)")

    realistic = features.FEATURE_GROUPS[features.REALISTIC_GROUP]
    print("Tuning XGBoost on the validation period ...")
    tuning = feature_models.tune_hyperparameters(train, val_table, realistic)
    tuning.to_csv(cfg.METRICS_DIR / "xgboost_tuning.csv", index=False)
    best = tuning.iloc[0]
    params = {"max_depth": int(best["max_depth"]),
              "min_child_weight": int(best["min_child_weight"])}

    # ---- Ablation over cumulative feature groups ---------------------
    ablation, preds_val, preds_test, boosters = [], {}, {}, {}
    for group, cols in features.FEATURE_GROUPS.items():
        booster_tr, n_rounds, val_mae = feature_models.train_with_early_stopping(
            train, val_table, cols, params)
        preds_val[group] = feature_models.predict(booster_tr, val_table, cols)
        final = feature_models.fit_final(train_val, cols, params, n_rounds)
        preds_test[group] = feature_models.predict(final, test_table, cols)
        test_mae = evaluation.mae(test_table["target"], preds_test[group])
        ablation.append({"feature_set": group, "n_features": len(cols),
                         "n_rounds": n_rounds, "val_MAE": val_mae, "test_MAE": test_mae})
        boosters[group] = (booster_tr, final)
        print(f"  {group:48s} val MAE {val_mae:.4f}  test MAE {test_mae:.4f}")
    ablation = pd.DataFrame(ablation)

    # ---- One-step-ahead (README-style) model, for comparison only -----
    one = features.make_one_step_table(df)
    one_cols = [c for c in one.columns if c != cfg.TARGET]
    one_train = one.loc[:periods["test_start"] - pd.Timedelta(hours=1)]
    one_test = one.loc[periods["test_start"]:]
    import xgboost as xgb
    b1 = xgb.train(feature_models._params(params),
                   xgb.DMatrix(one_train[one_cols], label=one_train[cfg.TARGET]),
                   num_boost_round=int(ablation.iloc[3]["n_rounds"]))
    one_pred = pd.Series(b1.predict(xgb.DMatrix(one_test[one_cols])), index=one_test.index)
    ablation = pd.concat([ablation, pd.DataFrame([{
        "feature_set": "One-step-ahead (README table, uses lag_1 - not comparable)",
        "n_features": len(one_cols), "n_rounds": int(ablation.iloc[3]["n_rounds"]),
        "val_MAE": np.nan,
        "test_MAE": evaluation.mae(one_test[cfg.TARGET], one_pred)}])], ignore_index=True)
    ablation.to_csv(cfg.METRICS_DIR / "xgboost_feature_ablation.csv", index=False)

    # ---- Importance (validation data only) ---------------------------
    booster_tr = boosters[features.REALISTIC_GROUP][0]
    gain = feature_models.gain_importance(boosters[features.REALISTIC_GROUP][1])
    perm_groups = {
        "Calendar": features.CALENDAR_FEATURES,
        "Target lags": features.LAG_FEATURES,
        "Rolling statistics": features.ROLLING_FEATURES,
        "Lagged measured covariates": features.MEASURED_LAGGED_FEATURES,
    }
    perm = feature_models.grouped_permutation_importance(
        booster_tr, val_table, realistic, perm_groups)
    gain.to_csv(cfg.METRICS_DIR / "xgboost_gain_importance.csv")
    perm.to_csv(cfg.METRICS_DIR / "xgboost_permutation_importance.csv", index=False)
    plotting.save(plotting.plot_feature_importance(gain, perm), "feature_importance.png")

    # The realistic XGBoost forecast uses the feature set (A-D, i.e. no
    # future covariates) with the lowest VALIDATION MAE.
    realistic_sets = ablation[ablation["feature_set"].isin(
        [g for g in features.FEATURE_GROUPS if g != features.CONDITIONAL_GROUP])]
    chosen = realistic_sets.sort_values("val_MAE").iloc[0]["feature_set"]
    print(f"Feature set chosen on validation: {chosen}")

    return {
        "val": {"xgboost": preds_val[chosen].rename("xgboost"),
                "xgboost_conditional": preds_val[features.CONDITIONAL_GROUP].rename("xgboost_conditional")},
        "test": {"xgboost": preds_test[chosen].rename("xgboost"),
                 "xgboost_conditional": preds_test[features.CONDITIONAL_GROUP].rename("xgboost_conditional")},
        "ablation": ablation, "params": params, "tuning": tuning,
        "chosen_feature_set": chosen, "seconds": time.time() - t0,
    }


# ==================================================================
# Stage 7 - foundation model
# ==================================================================
def stage_foundation(y: pd.Series, origins_val, origins_test) -> dict:
    try:
        pipe = foundation.load_chronos()
    except foundation.FoundationModelUnavailable as err:
        print(f"\n*** Foundation model skipped: {err}\n")
        return {"val": {}, "test": {}, "intervals": {}, "available": False,
                "error": str(err)}
    val = foundation.chronos_rolling_forecast(y, origins_val, pipe)
    test = foundation.chronos_rolling_forecast(y, origins_test, pipe)
    return {"val": {"chronos_bolt": val["forecast"].rename("chronos_bolt")},
            "test": {"chronos_bolt": test["forecast"].rename("chronos_bolt")},
            "intervals": {"chronos_bolt": test}, "available": True,
            "seconds_per_origin": test.attrs.get("seconds_per_origin")}


# ==================================================================
# Stage 8 - evaluation and outputs
# ==================================================================
CONDITIONAL_MODELS = {"sarimax_measured_conditional", "xgboost_conditional"}


def stage_evaluation(hourly, periods, forecasts_val, forecasts_test,
                     sarima_out, foundation_out) -> dict:
    y = hourly[cfg.TARGET]
    actual_val = y.loc[periods["val_start"]:periods["test_start"] - pd.Timedelta(hours=1)]
    actual_test = y.loc[periods["test_start"]:]

    scale_val = evaluation.mase_scale(y.loc[:periods["val_start"] - pd.Timedelta(hours=1)])
    scale_test = evaluation.mase_scale(y.loc[:periods["test_start"] - pd.Timedelta(hours=1)])

    # Strongest benchmark chosen on VALIDATION data.
    bench_names = list(benchmarks.BENCHMARKS)
    val_table = evaluation.comparison_table(actual_val, forecasts_val, scale_val)
    best_bench = (val_table[val_table["model"].isin(bench_names)]
                  .sort_values("MAE").iloc[0]["model"])
    val_table = evaluation.comparison_table(actual_val, forecasts_val, scale_val,
                                            reference=best_bench)
    test_table = evaluation.comparison_table(actual_test, forecasts_test, scale_test,
                                             reference=best_bench)
    for t in (val_table, test_table):
        t["type"] = np.where(t["model"].isin(CONDITIONAL_MODELS),
                             "conditional (uses realised future covariates)",
                             np.where(t["model"].isin(bench_names), "benchmark",
                                      "genuine forecast"))
    val_table.to_csv(cfg.METRICS_DIR / "model_comparison_validation.csv", index=False)

    # Diebold-Mariano tests against the strongest benchmark.
    dm_rows = []
    for name, f in forecasts_test.items():
        if name == best_bench:
            continue
        dm = evaluation.diebold_mariano(actual_test, f, forecasts_test[best_bench])
        dm_rows.append({"model": name, **dm})
    dm = pd.DataFrame(dm_rows)
    test_table = test_table.merge(dm.rename(columns={"DM_stat": "DM_vs_best_benchmark",
                                                     "p_value": "DM_p_value"}),
                                  on="model", how="left")
    test_table.to_csv(cfg.METRICS_DIR / "model_comparison.csv", index=False)

    # Pairwise Diebold-Mariano tests between the genuine forecasting models
    # (are the differences between the top models statistically meaningful?).
    genuine = [m for m in [best_bench, "seasonal_naive_weekly", "sarima", "sarimax_calendar",
                           "xgboost", "chronos_bolt"] if m in forecasts_test]
    genuine = list(dict.fromkeys(genuine))
    pair_rows = []
    for i, a in enumerate(genuine):
        for b in genuine[i + 1:]:
            r = evaluation.diebold_mariano(actual_test, forecasts_test[a], forecasts_test[b])
            pair_rows.append({"model_1": a, "model_2": b, **r})
    pd.DataFrame(pair_rows).to_csv(cfg.METRICS_DIR / "diebold_mariano_pairwise.csv", index=False)

    # Prediction-interval coverage (80 % and 95 %).
    cov_rows = []
    for name, fc in sarima_out["intervals"]["test"].items():
        for lvl in (80, 95):
            cov_rows.append({"model": name, "level": lvl, **evaluation.interval_coverage(
                actual_test, fc[f"lower_{lvl}"], fc[f"upper_{lvl}"])})
    for name, fc in foundation_out.get("intervals", {}).items():
        cov_rows.append({"model": name, "level": 80, **evaluation.interval_coverage(
            actual_test, fc["lower_80"], fc["upper_80"])})
    coverage = pd.DataFrame(cov_rows)
    coverage.to_csv(cfg.METRICS_DIR / "interval_coverage.csv", index=False)

    # Error by lead time for the main models.
    main = [best_bench, "sarima", "sarimax_calendar", "xgboost", "chronos_bolt"]
    main = [m for m in main if m in forecasts_test]
    by_lead = pd.DataFrame({m: evaluation.error_by_horizon(actual_test, forecasts_test[m])
                            for m in main})
    by_lead.to_csv(cfg.METRICS_DIR / "mae_by_lead_time.csv")

    # ---- Figures --------------------------------------------------
    plotting.save(plotting.plot_all_forecasts_small_multiples(actual_test, forecasts_test),
                  "forecast_comparison.png")
    plotting.save(plotting.plot_overlay_test(actual_test, forecasts_test, main),
                  "forecast_overlay_last_days.png")
    last_day = actual_test.iloc[-24:]
    intervals = {}
    for name in ("sarima", "sarimax_calendar"):
        fc = sarima_out["intervals"]["test"][name].loc[last_day.index]
        intervals[name] = (fc["lower_80"], fc["upper_80"])
    if "chronos_bolt" in foundation_out.get("intervals", {}):
        fc = foundation_out["intervals"]["chronos_bolt"].loc[last_day.index]
        intervals["chronos_bolt"] = (fc["lower_80"], fc["upper_80"])
    plotting.save(plotting.plot_final_day(
        y.loc[:last_day.index[0] - pd.Timedelta(hours=1)], last_day,
        {k: v.loc[last_day.index] for k, v in forecasts_test.items()}, intervals,
        f"Final 24-hour forecast ({last_day.index[0]:%a %d %b %Y}) with 80% prediction intervals",
        benchmark=best_bench),
        "final_24h_forecast.png")
    plotting.save(plotting.plot_error_diagnostics(actual_test, forecasts_test, main),
                  "error_diagnostics.png")
    plotting.save(plotting.plot_metric_bars(test_table, best_bench), "metric_comparison.png")

    # ---- Forecast file in the README format -------------------------
    sarimax_choice = (val_table[val_table["model"].isin(["sarima", "sarimax_calendar"])]
                      .sort_values("MAE").iloc[0]["model"])
    out = pd.DataFrame({"actual": actual_test})
    for name in bench_names:
        out[name] = forecasts_test[name]
    out["sarimax"] = forecasts_test[sarimax_choice]
    out["feature_model"] = forecasts_test["xgboost"]
    out["foundation_model"] = forecasts_test.get("chronos_bolt", pd.Series(np.nan, index=actual_test.index))
    for name, f in forecasts_test.items():
        if name not in out:
            out[name] = f
    out.index.name = "datetime"
    out.to_csv(cfg.FORECAST_DIR / "all_forecasts.csv")

    val_out = pd.DataFrame({"actual": actual_val})
    for name, f in forecasts_val.items():
        val_out[name] = f
    val_out.to_csv(cfg.FORECAST_DIR / "validation_forecasts.csv")

    # Prediction intervals (lower/upper bounds) for the probabilistic models.
    pi = []
    for name, fc in sarima_out["intervals"]["test"].items():
        pi.append(fc.add_prefix(f"{name}_"))
    for name, fc in foundation_out.get("intervals", {}).items():
        pi.append(fc.add_prefix(f"{name}_"))
    pd.concat(pi, axis=1).to_csv(cfg.FORECAST_DIR / "prediction_intervals.csv")

    return {"test_table": test_table, "val_table": val_table, "best_benchmark": best_bench,
            "coverage": coverage, "sarimax_choice": sarimax_choice, "by_lead": by_lead,
            "scale_test": scale_test}


# ==================================================================
# Orchestration
# ==================================================================
def run_pipeline(use_cache: bool = True, run_foundation: bool = True) -> dict:
    t_start = time.time()
    cfg.ensure_dirs()
    np.random.seed(cfg.RANDOM_STATE)
    timings = {}

    print("\n=== 1. Data ===")
    t = time.time(); hourly = stage_data(); timings["data"] = time.time() - t
    y = hourly[cfg.TARGET]
    periods = data.split_periods(hourly.index)
    origins_val = data.forecast_origins(periods["val_start"], cfg.VAL_DAYS)
    origins_test = data.forecast_origins(periods["test_start"], cfg.TEST_DAYS)
    print({k: str(v) for k, v in periods.items()})

    print("\n=== 2. EDA and stationarity ===")
    eda = stage_eda(hourly, periods)

    print("\n=== 3. Benchmarks ===")
    t = time.time(); bench = stage_benchmarks(y, origins_val, origins_test)
    timings["benchmarks"] = time.time() - t

    print("\n=== 4. SARIMA order selection ===")
    t = time.time()
    sel = stage_sarima_order_selection(y, periods, eda["stationarity"], use_cache)
    timings["sarima_order_selection"] = time.time() - t

    print("\n=== 4-5. SARIMA / SARIMAX forecasts ===")
    t = time.time()
    sar = stage_sarimax_forecasts(hourly, periods, sel["order"], sel["seasonal_order"],
                                  origins_val, origins_test)
    timings["sarimax_fit_and_forecast"] = time.time() - t
    lb = stage_sarima_diagnostics(sar["fits"]["sarima"])
    print(lb.to_string())

    print("\n=== 5-6. Feature-based model (XGBoost) ===")
    t = time.time()
    fm = stage_feature_model(hourly, periods, origins_val, origins_test)
    timings["xgboost_total"] = time.time() - t

    print("\n=== 7. Foundation model ===")
    t = time.time()
    fdn = (stage_foundation(y, origins_val, origins_test) if run_foundation
           else {"val": {}, "test": {}, "intervals": {}, "available": False,
                 "error": "skipped by user"})
    timings["foundation"] = time.time() - t

    print("\n=== 8. Evaluation ===")
    forecasts_val = {**bench["val"], **sar["val"], **fm["val"], **fdn["val"]}
    forecasts_test = {**bench["test"], **sar["test"], **fm["test"], **fdn["test"]}
    ev = stage_evaluation(hourly, periods, forecasts_val, forecasts_test, sar, fdn)
    plotting.save(plotting.plot_ablation(
        fm["ablation"].iloc[:-1],
        ev["test_table"].set_index("model").loc[ev["best_benchmark"], "MAE"]),
        "feature_ablation.png")

    summary = {
        "periods": {k: str(v) for k, v in periods.items()},
        "sarima_order": sel["order"], "sarima_seasonal_order": sel["seasonal_order"],
        "sarima_d_from_tests": sel["d_from_tests"],
        "best_benchmark_on_validation": ev["best_benchmark"],
        "sarimax_variant_chosen_on_validation": ev["sarimax_choice"],
        "xgboost_params": fm["params"],
        "xgboost_feature_set": fm["chosen_feature_set"],
        "foundation_available": fdn["available"],
        "foundation_error": fdn.get("error"),
        "chronos_seconds_per_origin": fdn.get("seconds_per_origin"),
        "mase_scale_test": ev["scale_test"],
        "timings_seconds": timings,
        "total_runtime_seconds": time.time() - t_start,
    }
    _save_json(summary, "run_summary.json")
    print("\nTest-set comparison:")
    print(ev["test_table"].round(3).to_string())
    print(f"\nFinished in {time.time() - t_start:.0f} s")
    return {"summary": summary, **ev}


def _save_json(obj, name):
    with open(cfg.METRICS_DIR / name, "w") as fh:
        json.dump(obj, fh, indent=2, default=str)
