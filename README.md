# Household Power Consumption Forecasting

A reproducible pipeline for **day-ahead (24-hour) forecasting of household electricity demand**, comparing simple benchmarks, SARIMA/SARIMAX, a direct multi-horizon XGBoost model and the Chronos-Bolt time-series foundation model.

Data: the UCI **Individual Household Electric Power Consumption** dataset (one-minute readings from one house, Dec 2006 – Nov 2010).

## Headline results (test period 12–25 Nov 2010, 14 × 24-hour forecasts)

| Model | MAE (kW) | RMSE (kW) | MASE | Bias (kW) | Type |
| --- | --- | --- | --- | --- | --- |
| SARIMA(5,0,4)(1,1,1)[24] | **0.436** | **0.640** | **0.683** | −0.022 | genuine forecast |
| SARIMAX + calendar terms | 0.439 | 0.641 | 0.686 | −0.023 | genuine forecast |
| XGBoost (direct, calendar + lags) | 0.467 | 0.643 | 0.731 | +0.166 | genuine forecast |
| Seasonal naive, weekly | 0.573 | 0.832 | 0.897 | +0.063 | benchmark |
| Seasonal naive, daily (strongest benchmark on validation) | 0.585 | 0.906 | 0.915 | +0.017 | benchmark |
| Mean | 0.678 | 0.838 | 1.061 | −0.097 | benchmark |
| Naive | 0.809 | 1.094 | 1.266 | −0.627 | benchmark |
| Drift | 0.810 | 1.095 | 1.267 | −0.628 | benchmark |
| SARIMAX + realised measured variables | 0.016 | 0.028 | 0.025 | +0.003 | **conditional** (not a real forecast) |
| XGBoost + realised measured variables | 0.016 | 0.037 | 0.025 | +0.003 | **conditional** (not a real forecast) |

Chronos-Bolt rows are added automatically when the pipeline is run with internet access to the Hugging Face Hub (see *Foundation model* below).

Key findings:

* The daily seasonal naive ("same hour yesterday") is the strongest benchmark, chosen on the validation period.
* SARIMA, SARIMAX + calendar and XGBoost all beat it by 20–25% (Diebold–Mariano p ≤ 0.025) but are **not** significantly different from each other (pairwise p ≥ 0.22).
* Using future voltage / reactive power / intensity gives a 97% "improvement" because `Global_intensity` is almost a rescaled copy of the target (r = 0.999). Those runs are **conditional forecasts**, labelled as such everywhere.
* SARIMA's 80% and 95% prediction intervals covered 85.1% and 95.2% of test hours.

## Project aim

Forecast short-term household electricity demand and evaluate whether more complex models improve on simple benchmarks. The analysis answers:

1. Which benchmark model is strongest, and what does this reveal about household electricity demand?
2. Does SARIMAX improve on the strongest benchmark?
3. Does the feature-based model improve when lag, rolling, time and measured variables are added?
4. Does the foundation model outperform the simpler models?
5. Which covariates are genuinely known at the forecast origin?
6. Which model is recommended for practical household power forecasting, and why?

## Forecasting design

| Item | Choice |
| --- | --- |
| Target | `Global_active_power` (kW), hourly mean of the minute readings |
| Horizon | 24 hours (`horizon = 24`), forecast issued at midnight |
| Training | 16 Dec 2006 – 28 Oct 2010 |
| Validation | 29 Oct – 11 Nov 2010 (14 daily origins) — **all** model selection happens here |
| Test | 12 – 25 Nov 2010 (14 daily origins, 336 hours) — scoring only |
| Metrics | MAE, RMSE, MASE (scaled by in-sample daily seasonal naive), Bias; Diebold–Mariano tests |

The partial final day (26 Nov 2010) is dropped. Missing hours (421, in 8 gaps of up to 119 h) are linearly interpolated when ≤ 3 h long and otherwise filled from the same hour one week earlier.

## Models

| Class | Implementation | Notes |
| --- | --- | --- |
| Benchmarks | `models/benchmarks.py` | mean, naive, seasonal naive (lag 24 and 168), drift |
| SARIMA / SARIMAX | `models/sarimax.py` | AIC grid over p, q = 0–6 and d = 0–2 (147 models); d fixed from ADF/KPSS tests; non-converged fits excluded; seasonal (P,Q) chosen by AIC; fitted on the last 8 weeks, parameters fixed, Kalman filter updated each day |
| Feature model | `models/feature_models.py` | XGBoost, one **direct multi-horizon** model (rows = origin × lead); feature groups added cumulatively (calendar → target lags → rolling stats → lagged covariates → future covariates); hyper-parameters and feature set chosen on validation |
| Foundation model | `models/foundation.py` | Chronos-Bolt (`amazon/chronos-bolt-small`), zero-shot, target only (no covariates), 2,048-hour context, quantile forecasts. Optional TimeGPT function included |

Exogenous variables in SARIMAX:

* `sarimax_calendar` — weekly Fourier terms + weekend flag (known in advance → genuine forecast)
* `sarimax_measured_conditional` — `Global_reactive_power`, `Voltage`, `Global_intensity` realised values (→ conditional forecast)

Sub-metering variables are not used as covariates: they are components of the target.

## Repository structure

```text
household-power-forecasting/
├── README.md
├── requirements.txt
├── environment.yml
├── pyproject.toml
├── .gitignore
├── data/
│   ├── raw/            # downloaded zip + txt (git-ignored)
│   ├── interim/
│   └── processed/      # household_power_hourly.csv (git-ignored)
├── notebooks/
│   ├── 01_data_download_and_cleaning.ipynb
│   ├── 02_exploratory_analysis.ipynb      # decomposition, ADF/KPSS, ACF/PACF
│   ├── 03_benchmark_models.ipynb
│   ├── 04_sarimax_models.ipynb            # AIC grid, residual diagnostics, intervals
│   ├── 05_feature_based_models.ipynb      # ablation, importance
│   ├── 06_foundation_model.ipynb
│   └── 07_model_comparison.ipynb
├── src/household_power/
│   ├── config.py        # all paths, dates and settings
│   ├── data.py          # download, parse, resample, impute, split
│   ├── analysis.py      # stationarity tests, decomposition, Ljung-Box
│   ├── features.py      # calendar, Fourier, direct multi-horizon table
│   ├── evaluation.py    # MAE, RMSE, MASE, Bias, Diebold-Mariano, coverage
│   ├── plotting.py      # every figure
│   ├── pipeline.py      # stage functions + run_pipeline()
│   └── models/
│       ├── benchmarks.py
│       ├── sarimax.py
│       ├── feature_models.py
│       └── foundation.py
├── scripts/
│   ├── download_data.py
│   ├── make_features.py
│   ├── run_pipeline.py
│   └── evaluate_models.py
├── outputs/
│   ├── figures/
│   ├── forecasts/
│   ├── metrics/
│   └── model_objects/
└── tests/
    ├── test_benchmarks.py
    ├── test_data.py
    ├── test_evaluation.py
    └── test_features.py
```

## Installation

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .                   # optional: makes `household_power` importable everywhere
```

Tested with Python 3.13, pandas 3.0, statsmodels 0.15, scikit-learn 1.9, xgboost 3.4, matplotlib 3.11, torch 2.15 (CPU) and chronos-forecasting 2.3. A CPU is sufficient.

## Running the pipeline

```bash
python scripts/run_pipeline.py                 # full analysis (~12 min with cached AIC grid)
python scripts/run_pipeline.py --refit-grid    # also redo the 147-model SARIMA grid (~+12 min)
python scripts/run_pipeline.py --no-foundation # skip Chronos (no internet / no torch)
```

The pipeline:

1. Downloads the data (UCI, with a GitHub mirror of the same zip as fallback).
2. Parses the `Date` and `Time` columns into a timestamp.
3. Quantifies and imputes missing values.
4. Resamples the one-minute data to hourly means.
5. Runs EDA and stationarity tests (ADF, KPSS, ACF/PACF, MSTL).
6. Splits the data into training, validation and test periods.
7. Fits the benchmark models.
8. Selects and fits SARIMA / SARIMAX.
9. Builds features and fits XGBoost (with feature ablation and importance).
10. Calls Chronos-Bolt.
11. Evaluates all forecasts on the same test hours.
12. Saves forecasts, metrics and plots.

Other scripts: `scripts/download_data.py`, `scripts/make_features.py`, `scripts/evaluate_models.py` (re-scores saved forecasts).

### Foundation model

Chronos-Bolt weights (~190 MB) are downloaded from the Hugging Face Hub the first time stage 7 runs. Without internet access the stage is skipped with a message and every other result is unaffected. Re-run the pipeline once access is available to add the `chronos_bolt` rows, curves and interval coverage.

## Outputs

| File | Contents |
| --- | --- |
| `outputs/forecasts/all_forecasts.csv` | `actual`, `mean`, `naive`, `seasonal_naive_daily`, `seasonal_naive_weekly`, `drift`, `sarimax`, `feature_model`, `foundation_model` + every variant |
| `outputs/forecasts/prediction_intervals.csv` | 80% / 95% bounds for SARIMA(X) and Chronos |
| `outputs/metrics/model_comparison.csv` | `model`, `MAE`, `RMSE`, `MASE`, `Bias`, skill vs strongest benchmark, DM test |
| `outputs/metrics/model_comparison_validation.csv` | same metrics on the validation period |
| `outputs/metrics/stationarity_tests.csv` | ADF and KPSS for each differencing option |
| `outputs/metrics/sarima_aic_grid.csv` | AIC/BIC of all 147 SARIMA models |
| `outputs/metrics/xgboost_feature_ablation.csv` | MAE per cumulative feature group |
| `outputs/metrics/interval_coverage.csv` | empirical coverage of prediction intervals |
| `outputs/metrics/diebold_mariano_pairwise.csv` | pairwise significance tests |
| `outputs/figures/forecast_comparison.png` | every model's 24-h forecasts over the test period |
| `outputs/figures/final_24h_forecast.png` | last-day forecast with prediction intervals |
| `outputs/figures/error_diagnostics.png` | MAE by lead time, by day, error distribution |
| `outputs/figures/sarima_residual_diagnostics.png` | residual time plot, ACF, histogram, Q-Q |
| `outputs/figures/feature_importance.png` | XGBoost gain + grouped permutation importance |
| `outputs/figures/eda_*.png`, `sarima_aic_grid.png`, `feature_ablation.png`, `metric_comparison.png` | supporting figures |

## Data leakage safeguards

* Every lag and rolling feature is built from values **before** the forecast origin (tested in `tests/test_features.py` by corrupting future values and checking the features do not change).
* No scaling is fitted on the full dataset (tree models and SARIMA need none).
* Future measured covariates are used only in models explicitly labelled *conditional*.
* Benchmark choice, SARIMAX variant, XGBoost hyper-parameters and feature set are chosen on the validation period, never on the test set.
* The README-style one-step table (`lag_1` from the observed series) is reported separately: it is a 1-hour-ahead forecast (test MAE 0.341 kW) and is not comparable with the 24-hour models.

## Tests

```bash
pytest
```

16 tests check, among other things, that forecast lengths match the test period, that MASE is zero for a perfect forecast, that lag features do not use future target values, and that the processed dataset has no missing target values.

## Good practice followed

Reusable code lives in `src/`, notebooks explain and display, scripts are thin entry points, random seeds are fixed (`RANDOM_STATE = 42`), raw data are not committed, every advanced model is compared against the strongest benchmark, and whether each covariate is known at the forecast origin is stated explicitly.
