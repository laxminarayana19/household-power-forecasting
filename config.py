"""
Central configuration for the household power forecasting project.

Every script and notebook imports its paths, dates and modelling constants
from here, so the whole analysis can be changed in one place.
"""

from pathlib import Path

# ------------------------------------------------------------------
# Reproducibility
# ------------------------------------------------------------------
RANDOM_STATE = 42

# ------------------------------------------------------------------
# Paths (all relative to the repository root)
# ------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
INTERIM_DIR = DATA_DIR / "interim"
PROCESSED_DIR = DATA_DIR / "processed"

OUTPUT_DIR = PROJECT_ROOT / "outputs"
FIGURE_DIR = OUTPUT_DIR / "figures"
FORECAST_DIR = OUTPUT_DIR / "forecasts"
METRICS_DIR = OUTPUT_DIR / "metrics"
MODEL_DIR = OUTPUT_DIR / "model_objects"

ALL_DIRS = [RAW_DIR, INTERIM_DIR, PROCESSED_DIR,
            FIGURE_DIR, FORECAST_DIR, METRICS_DIR, MODEL_DIR]

# ------------------------------------------------------------------
# Data source
# ------------------------------------------------------------------
# Official UCI download. A GitHub mirror of the *same* zip file is used
# as a fallback if the UCI server is unavailable.
DATA_URLS = [
    "https://archive.ics.uci.edu/static/public/235/"
    "individual+household+electric+power+consumption.zip",
    "https://raw.githubusercontent.com/jbrownlee/Datasets/master/"
    "household_power_consumption.zip",
]
ZIP_PATH = RAW_DIR / "household_power_consumption.zip"
TXT_PATH = RAW_DIR / "household_power_consumption.txt"
HOURLY_PATH = PROCESSED_DIR / "household_power_hourly.csv"

# ------------------------------------------------------------------
# Variables
# ------------------------------------------------------------------
TARGET = "Global_active_power"
MEASURED_COVARIATES = ["Global_reactive_power", "Voltage", "Global_intensity"]
SUB_METERING = ["Sub_metering_1", "Sub_metering_2", "Sub_metering_3"]

# ------------------------------------------------------------------
# Forecasting design
# ------------------------------------------------------------------
FREQ = "h"                 # hourly averages
HORIZON = 24               # 24-hour-ahead (day-ahead) forecast
DAILY_PERIOD = 24          # same hour yesterday
WEEKLY_PERIOD = 168        # same hour last week

TEST_DAYS = 14             # final 14 complete days = test period
VAL_DAYS = 14              # the 14 days before that = validation period

# The raw file stops at 21:02 on 26/11/2010, so the last *complete* day
# is 25/11/2010. All data after this timestamp are dropped.
LAST_TIMESTAMP = "2010-11-25 23:00:00"

# Gaps of up to this many hours are linearly interpolated; longer gaps
# are filled with the value from the same hour one week earlier.
MAX_INTERPOLATE_HOURS = 3

# ------------------------------------------------------------------
# SARIMA settings
# ------------------------------------------------------------------
SARIMA_P_RANGE = range(0, 7)        # p = 0..6
SARIMA_D_RANGE = range(0, 3)        # d = 0..2
SARIMA_Q_RANGE = range(0, 7)        # q = 0..6
SARIMA_SEASONAL_D = 1               # one seasonal (lag-24) difference
SARIMA_SEASONAL_PQ = [(0, 0), (1, 0), (0, 1), (1, 1)]
SARIMA_FIT_WEEKS = 8                # length of fitting window (weeks)
SARIMA_MAXITER = 200

# ------------------------------------------------------------------
# Feature model settings
# ------------------------------------------------------------------
XGB_PARAM_GRID = [
    {"max_depth": 4, "min_child_weight": 5},
    {"max_depth": 6, "min_child_weight": 5},
    {"max_depth": 8, "min_child_weight": 10},
]
XGB_LEARNING_RATE = 0.05
XGB_MAX_ROUNDS = 2000
XGB_EARLY_STOPPING = 100
# Training origins are taken every XGB_ORIGIN_STRIDE hours (x 24 leads per
# origin). Consecutive origins are almost duplicates, so a stride of 2
# halves training time with no measurable loss of accuracy.
XGB_ORIGIN_STRIDE = 2

# ------------------------------------------------------------------
# Foundation model settings
# ------------------------------------------------------------------
CHRONOS_MODEL = "amazon/chronos-bolt-small"
CHRONOS_CONTEXT = 2048              # hours of history given to the model
CHRONOS_QUANTILES = [0.1, 0.5, 0.9]

# Prediction-interval level used to compare SARIMA and Chronos intervals
INTERVAL_LEVEL = 0.80


def ensure_dirs():
    """Create every output/data directory if it does not already exist."""
    for path in ALL_DIRS:
        path.mkdir(parents=True, exist_ok=True)
