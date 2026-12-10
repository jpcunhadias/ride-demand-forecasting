"""Shared constants for the training pipeline and the serving API."""

import os
from pathlib import Path
from typing import Any

# NYC administrative boundary, as fetched once via `osmnx.geocode_to_gdf`
# in the notebook (see notebooks/ride_demand_forecasting.ipynb). Hardcoded
# here so the API can reject out-of-area coordinates without a live OSM
# network call.
NYC_LAT_MIN = 40.4766
NYC_LAT_MAX = 40.9176
NYC_LNG_MIN = -74.2588
NYC_LNG_MAX = -73.7002

# Chosen on the 2016 data's raw pickup coordinates, where the silhouette score peaked at
# 20 (see the notebook's "Validating the Number of Pickup Zones" section). On TLC data
# no score picks a count: with 263 zone centre points instead of raw coordinates the
# silhouette only rises with k (`ride-demand-validate-k`), and error as a share of rides
# rises with it too, as it must when the same rides are split more finely
# (`ride-demand-backtest --zones`). 20 is kept as the resolution the service offers; at
# that count the quietest zone still has about 0.5% of pickups.
N_PICKUP_ZONES = 20
RANDOM_STATE = 42

# `day_of_week` (0 = Monday) is what lets the model say anything a per-zone-hour average
# couldn't: without it, every input is fixed for a given zone and hour.
FEATURE_ORDER = [
    "pickup_zone",
    "hour",
    "day_of_week",
    "avg_ride_duration_min",
    "avg_ride_distance",
]
# TLC timestamps are New York local time, so "today" for a request with no date is too.
SERVICE_TIMEZONE = "America/New_York"

# The best of 30 random configurations from `ride-demand-tune --end-month 2026-08`,
# scored on March-August 2026 with a 12-month window: WAPE 16.88%, against 17.20% for
# the notebook's 2016 values it replaces. The ten best trials are within 0.06 points of
# each other, and all of them are large - what they share is enough capacity to give
# every zone, hour and weekday its own value.
LGBM_PARAMS: dict[str, Any] = {
    "n_estimators": 499,
    "num_leaves": 204,
    "learning_rate": 0.07316546103890087,
    "subsample": 0.882066151450534,
    "subsample_freq": 1,
    "colsample_bytree": 0.9122916124087872,
}

# NYC TLC yellow taxi trip records (one Parquet file per month, published roughly two
# months in arrears) and the taxi zone boundary file, both served from the TLC's public
# CDN - see https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page
TLC_BASE_URL = os.environ.get("RDF_TLC_BASE_URL", "https://d37ci6vzurychx.cloudfront.net")
TLC_DATA_DIR = Path(os.environ.get("RDF_TLC_DATA_DIR", "data/raw/tlc"))
# How far back `ride-demand-ingest` looks when no start month is given: a 12-month
# training window plus the publication lag.
TLC_DEFAULT_LOOKBACK_MONTHS = 14

# Plausibility limits for a trip's measurements, in the TLC's own units. A value outside
# them is treated as missing rather than as a reason to drop the trip (see
# `data.load_tlc_trips`). Chosen from the August 2026 file, where 97.6% of trips last
# 1-180 minutes, 95.7% cover 0.1-60 miles, and the 99.9th percentile speed is 50 mph.
TLC_MIN_DURATION_MIN = 1
TLC_MAX_DURATION_MIN = 180
TLC_MIN_DISTANCE_MILES = 0.1
TLC_MAX_DISTANCE_MILES = 60
TLC_MAX_SPEED_MPH = 70
# A day whose total falls below this share of the month's median day is treated as a
# reporting gap, not as a quiet day. Set well below real demand shocks - the 2016
# blizzard in the notebook still reached about a fifth of a normal day.
TLC_MIN_DAILY_SHARE_OF_MEDIAN = 0.05

# Each training run uses the most recent months up to this many. Of 1, 3, 6, 12 and 24
# months, 12 had the lowest error on March-August 2026 at every zone count tried
# (`ride-demand-backtest --end-month 2026-08`).
TLC_TRAIN_WINDOW_MONTHS = 12
# Trip data arrives about two months late, so a model is always serving predictions at
# least that far past the end of its training data. Evaluation leaves the same distance
# between the last training month and the test month.
TLC_EVAL_GAP_MONTHS = 2

# What `ride-demand-backtest` compares by default: these training-window lengths, each
# scored on the same most recent test months.
TLC_BACKTEST_WINDOWS = (3, 6, 12, 24)
TLC_BACKTEST_TEST_MONTHS = 6
# How many random hyperparameter sets `ride-demand-tune` tries by default.
TUNE_TRIALS = 30
# The pickup-zone counts `ride-demand-validate-k` tries by default.
PICKUP_ZONE_CANDIDATES = tuple(range(5, 65, 5))

MODEL_PATH = Path(os.environ.get("RDF_MODEL_PATH", "models/model.joblib"))
# Evaluation metrics of the latest training run, as a small JSON file DVC can compare
# across runs (`dvc metrics diff`).
METRICS_PATH = Path(os.environ.get("RDF_METRICS_PATH", "models/metrics.json"))
MLFLOW_EXPERIMENT = os.environ.get("RDF_MLFLOW_EXPERIMENT", "ride-demand-forecasting")
# The registered model whose promoted version the API serves when MLflow is configured.
MLFLOW_MODEL_NAME = os.environ.get("RDF_MLFLOW_MODEL_NAME", "ride-demand-forecasting")
# A newly trained model replaces the one in service unless its error (WAPE) on the same
# month, with the same data to learn from, is more than this much higher, relatively.
# A margin rather than "must be better", so that noise alone never blocks an update.
PROMOTION_TOLERANCE = float(os.environ.get("RDF_PROMOTION_TOLERANCE", "0.05"))
# How long the API may spend fetching the promoted model at startup before giving up
# and serving the model file instead.
DEFAULT_REGISTRY_LOAD_TIMEOUT_S = 30.0
try:
    REGISTRY_LOAD_TIMEOUT_S = float(
        os.environ.get("RDF_REGISTRY_LOAD_TIMEOUT_S", DEFAULT_REGISTRY_LOAD_TIMEOUT_S)
    )
except ValueError:
    REGISTRY_LOAD_TIMEOUT_S = DEFAULT_REGISTRY_LOAD_TIMEOUT_S
# The outcome of the latest promotion decision, for DVC and for people.
PROMOTION_PATH = Path(os.environ.get("RDF_PROMOTION_PATH", "models/promotion.json"))

# If the loaded artifact is older than this, the service logs a warning at startup -
# a cheap, passive signal that a retrain may be overdue. Doesn't block startup or
# serving; there's no scheduled retraining pipeline yet to act on it automatically.
MODEL_STALENESS_WARNING_DAYS = int(os.environ.get("RDF_MODEL_STALENESS_WARNING_DAYS", "30"))
