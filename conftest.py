"""Shared fixtures: a small synthetic hourly series with daily/weekly cycles."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from household_power import config as cfg  # noqa: E402


@pytest.fixture
def hourly_df():
    rng = np.random.default_rng(0)
    idx = pd.date_range("2010-01-04", periods=24 * 7 * 6, freq="h")
    hour = idx.hour.values
    dow = idx.dayofweek.values
    y = 1 + 0.8 * np.sin(2 * np.pi * hour / 24) + 0.3 * (dow >= 5) + rng.normal(0, 0.1, len(idx))
    df = pd.DataFrame({cfg.TARGET: y}, index=idx)
    df["Global_reactive_power"] = 0.1 + rng.normal(0, 0.01, len(idx))
    df["Voltage"] = 240 + rng.normal(0, 1, len(idx))
    df["Global_intensity"] = df[cfg.TARGET] * 4.2
    return df
