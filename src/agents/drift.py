"""Drift statistics used by the Drift Agent (pure functions, no I/O).

DATA drift   - are the live inputs (last 7 days) distributed like the training
               features? Measured with the Population Stability Index (PSI);
               the Kolmogorov-Smirnov statistic is stored alongside for context.
               PSI < 0.10 no shift, 0.10-0.25 moderate, > 0.25 significant.

               The reference is *seasonally matched*: only training-period rows
               within +/- 21 days of today's day-of-year are used. Without this,
               every December would "drift" from a history that is mostly
               summer, and the agent would retrain forever on a false alarm.

MODEL drift  - is the champion currently making larger errors than it did on
               validation? Measured as  recent RMSE / validation RMSE  over the
               last 7 days of matured forecasts in the Forecast Ledger
               (wind direction uses circular RMSE in degrees, matching how the
               champion was scored). Ratio > 1.5 is drift.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from src.agents import config
from src.preprocessing.target_engineering import wind_direction_degrees

EPSILON = 1e-4

# metric -> feature columns whose live distribution is compared with training
DATA_DRIFT_COLUMNS = {
    "aqi": ["aqi_mean"],
    "temperature": ["temperature"],
    "precipitation": ["precipitation"],
    "rain_probability": ["precipitation_probability"],
    "humidity": ["humidity"],
    "uv_index": ["uv_index"],
    "wind_speed": ["wind_speed"],
    "wind_direction": ["wind_sine", "wind_cosine"],
}


