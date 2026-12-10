# Ride Demand Forecasting

![Python 3.13](https://img.shields.io/badge/python-3.13-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)
![uv](https://img.shields.io/badge/managed%20with-uv-de5fe9)

A ride-demand forecasting case study for a ride-hailing platform: EDA,
zone clustering, a per-zone, per-hour demand model served by a FastAPI
service and compared against naive baselines, a deployment strategy, and
an A/B test design to evaluate it in production.

The API takes a zone, an hour and an optional date. The served model is
trained on the latest 12 months of NYC TLC yellow taxi data (through October
2026) and uses the day of week. On two held-out months its error is 39%
below a plain zone × hour average, and equal to a zone × hour × weekday
average to within 0.1 rides: it has learned a weekday profile per zone and
hour, and does not beat one ([Baselines](#baselines)).

This started as a data-science take-home exercise for a ride-hailing
company, built against ride data they provided for a specific city.
Reusing a company's exact interview prompt and dataset publicly isn't
appropriate, so this is a full rebuild: the same methodology, applied
honestly end-to-end to public data. The notebook uses the Kaggle
["New York City Taxi Trip Duration"](https://www.kaggle.com/c/nyc-taxi-trip-duration/data)
dataset (1.46M trips from 2016, raw pickup/dropoff coordinates + timestamps
— the same shape as the original data). The service has since moved to the
[TLC's monthly yellow taxi trip records](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page),
which are current and keep arriving. One structural difference: the
original dataset included a monetary `ride_value` field; the Kaggle one
doesn't include fares, so `ride_duration_min` stands in as the analogous
per-ride signal throughout.

## Contents

- [Key finding: the naive split silently broke the evaluation](#key-finding-the-naive-split-silently-broke-the-evaluation)
- [What the notebook covers](#what-the-notebook-covers)
- [The production service](#the-production-service)
- [Baselines](#baselines)
- [Stack](#stack)
- [Quick start](#quick-start)
- [Running the service](#running-the-service)
- [Project structure](#project-structure)
- [Status](#status)
- [Limitations](#limitations)

## Key finding: the naive split silently broke the evaluation

The modeling unit is `(pickup_zone, hour)`, aggregated with a straightforward
80/20 **train/test split by row count** — following the original
methodology exactly. That split looked fine until the evaluation numbers
didn't add up: raw `ride_count` (rides summed per zone-hour over the whole
split) averaged **2,429** on the training set but only **607** on the test
set — a 4x gap, for what should be the same underlying demand pattern.

The cause: ride volume is roughly uniform per day, so an 80/20 split *by
row count* isn't an 80/20 split *by time*. Train ends up covering 145
days, test only 38 — so a zone-hour's raw ride count is being compared
across two completely different-length windows. Training and evaluating
directly on that raw sum would have made the model's error look far worse
than it actually was, for a reason that has nothing to do with the model.

**Fix:** aggregate into `avg_daily_ride_count` (`ride_count / n_days` for
that split) instead of a raw sum — the actual daily rate, which is also
the quantity that matters for driver guidance in the first place ("how
many rides typically happen in this zone during this hour"). After the
fix, train and test means both land around 16 rides/day, and the notebook
model evaluates to:

| Metric | Value |
|---|---:|
| MAE | 3.24 rides/day |
| RMSE | 5.09 rides/day |

**These notebook numbers are leaky and are not the project's result.** The
cell scores the model with average trip duration and distance taken from
the test window itself, and with pickup zones fit on train and test rows
together. The production service removes both leaks; its honest,
day-level numbers and the baselines they are measured against are in
[Baselines](#baselines). The full reasoning for the averaging fix is in the notebook's
["Note: why `avg_daily_ride_count`, not raw `ride_count`"](notebooks/ride_demand_forecasting.ipynb)
cell. (The production service, below, sidesteps this split-window issue
entirely by training on day-level rows instead of one pre-averaged number
per zone-hour — see its own, differently-scaled metric.)

## What the notebook covers

[`notebooks/ride_demand_forecasting.ipynb`](notebooks/ride_demand_forecasting.ipynb),
run end-to-end against the real dataset (not copy-pasted conclusions):

- **Data quality** — zero exact duplicates, zero non-positive durations
  (this is real production data, unlike the original's synthetic dataset,
  which had ~4,564 duplicate rows).
- **Temporal EDA** — ride volume peaks at 6 PM and troughs at 5 AM (a 6x
  gap); Friday is busiest, Monday quietest; mean trip duration peaks in
  the afternoon (~17–19 min around 2–4 PM), consistent with traffic
  congestion rather than any pricing effect. The daily series has one
  sharp crash — January 23, 2016, down to ~1,600 rides from a normal
  7,000–9,500 — that lines up exactly with Winter Storm Jonas ("Snowzilla"),
  a real external demand shock the current feature set can't see coming.
- **Spatial cleanup** — IQR-based outlier detection flags 4–6% of rows per
  coordinate (too aggressive for geospatial data, exactly as in the
  original analysis); switching to an OSM administrative-boundary check
  (via `osmnx`) finds only **0.09%** genuine geo-outliers — GPS glitches
  landing near Sacramento, CA and out over the Atlantic — remarkably close
  to the original's 0.11%, on a totally different city and dataset. Unlike
  the original (where only drop-off coordinates had glitches), this
  dataset has them in pickup coordinates too, so the cleaning filter checks
  all four coordinates rather than just drop-off.
- **Zone clustering** — KMeans on pickup/dropoff coordinates, with `k`
  validated via elbow/silhouette analysis (silhouette peaks at **k=20**,
  half the original `k=40` visual guess). Pickup demand is fairly spread
  out (busiest single zone: 8.6% of rides; top 10 zones: ~71.5%), and
  drop-offs concentrate around Manhattan's commercial cores without the
  single dominant hub the original synthetic data showed.
- **Baseline model** — XGBoost regressor predicting `avg_daily_ride_count`
  per `(pickup_zone, hour)` from zone, hour, average trip duration, and
  average ride distance.
- **Model validation** — hyperparameter-tunes that baseline (via
  `RandomizedSearchCV` + `TimeSeriesSplit`) and compares it against a
  similarly-tuned LightGBM on a richer day-level dataset (tuned LightGBM
  wins narrowly: MAE 4.626 vs. XGBoost's 4.627), then goes further with a
  notebook-only research extension adding recency features (last
  observed count, trailing rolling mean) and two time-series baselines
  (naive rolling-mean, Holt-Winters ETS). That extension reports ~20% lower
  MAE (3.688 vs. 4.626), but it adds `day_of_week` together with the lag
  and rolling features, so the gain is confounded: a plain zone × hour ×
  weekday average with no lags already reached MAE 3.597 on the service's
  2016 test split, against 4.558 for the model served at the time. Most of
  that gain is day of week, which needs a date input, not a stateful
  service — and is what the service's model now uses.
- **Weather & holiday features** — a second notebook-only extension,
  motivated by the Winter Storm Jonas crash above. Adding daily weather
  (Open-Meteo) plus a US federal holiday flag makes the model *worse*
  under the chronological split (MAE 4.626 → 5.189), and the notebook
  diagnoses why: the test window (late May–June) has zero snow days, so
  the split can't reward learning a snow effect. A random-day split used
  purely as a diagnostic still shows a smaller negative effect, and the
  hyperparameters weren't re-tuned for the larger feature set, so weather
  is left undecided rather than rejected. The holiday flag alone gives a
  small improvement (MAE 4.626 → 4.580) that isn't confounded the same
  way, though it rests on a single holiday in the test window.
- **Deployment & driver guidance strategy** — how this would run in
  production (Airflow, Docker, FastAPI, a model registry, Grafana
  monitoring), and how drivers would see it in the app.
- **A/B test design** — population, randomization unit, metrics
  (idle time, acceptance rate, time to pickup, earnings/hour, fulfillment
  rate), and validity considerations for evaluating it against a control
  group.

## The production service

> **Two datasets, two scales.** The notebook and the key finding above use
> the 2016 Kaggle sample, about 16 rides per zone, hour and day. The service
> is trained on the full TLC yellow taxi records, about 280. Its errors are
> an order of magnitude larger in rides and are not comparable with the
> notebook's: compare percentages, not rides.

[`src/ride_demand_forecasting/`](src/ride_demand_forecasting/) ports the
notebook's data/feature/model logic into a real package backing a FastAPI
service, with fixes and improvements that only matter once you're actually
serving predictions (the notebook itself is left untouched as the Phase-1
exploratory record):

- **Spatial leakage**: the notebook fits its pickup-zone KMeans on
  train+test coordinates combined. [`train.py`](src/ride_demand_forecasting/train.py)
  fits it on the **training window only**, then assigns zones to the test
  month with the already-fitted model. TLC records carry taxi zone IDs
  rather than coordinates, so it clusters the 263 taxi zone centre points,
  weighted by how many pickups each had.
- **Circular features**: the notebook trains on `avg_ride_duration_min` /
  `avg_ride_distance` as if they were known ahead of time — but those are
  outcomes of rides that haven't happened yet, so a real caller can't
  supply them for a future prediction window. The training pipeline instead
  builds a `(pickup_zone, hour) -> historical avg duration/distance` lookup
  from training data, and the service uses that internally — the API only
  needs `pickup_zone` (or raw `lat`/`lng`, mapped to a zone via the
  persisted KMeans model), `hour` and, optionally, `date`.
- **Day of week**: the model's inputs are zone, hour, day of week and that
  zone-hour lookup. Day of week is the only one that varies within a zone
  and hour. Without it the model could only reproduce the zone × hour mean,
  which is exactly what the first served model did
  ([Before the retrain](#before-the-retrain)).
- **Day-level training rows**: rather than one pre-averaged number per
  zone-hour for the whole split (a few hundred rows total), training uses
  one row per `(pickup_zone, hour, date)` — 175,200 rows for 20 zones and
  12 months, each a real (noisier) daily observation, zero-filled so a
  zone-hour with no pickups counts as zero demand. This also sidesteps the
  train/test window-length mismatch described in the Key Finding above:
  with no aggregation-over-a-variable-length-window step, there's nothing
  left for it to bias.
- **Evaluated the way it is used**: the TLC publishes about two months
  late, so the service is always predicting at least that far past its
  data. Every score below comes from a model trained on a window ending two
  months before the month it is tested on.
- **Settings re-checked on TLC data**: window length, zone count and
  hyperparameters were chosen on March–August 2026 only, which leaves
  September and October unseen for the reported score
  ([How the settings were chosen](#how-the-settings-were-chosen)).

Trip distance comes straight from the TLC records, so the notebook's
geodesic and mapping stack (`geopy`, `osmnx`, `geopandas`, `contextily`) and
`xgboost` stay notebook-only. The production pipeline evaluates to:

| Metric | Value |
|---|---:|
| MAE | 45.5 rides per zone, hour and day (95% interval 42.6–48.7) |
| RMSE | 81.3 rides |
| WAPE (absolute error as a share of all rides) | 16.3% |

Measured on September and October 2026 (61 days, 29,280 rows), each month
predicted by a model trained on the 12 months ending two months before it.
The committed model is the same procedure refit on November 2025–October
2026 (45.4 million pickups), so these numbers describe the procedure, not
that exact file: there is no later month to test it on yet.
[`models/metrics.json`](models/metrics.json) holds training's own
evaluation, which covers October only (MAE 43.96, WAPE 15.1%).

That model is committed at [`models/model.joblib`](models/model.joblib)
(KMeans + `OrdinalEncoder` + tuned `LGBMRegressor` + the zone-hour profile
lookup + the taxi-zone-to-pickup-zone map), so the API works right after
cloning — no data download is needed to serve predictions, only to
retrain.

### API

- `GET /health` — also says which model is served: `model_source` is
  `registry` (the version promoted in MLflow, with its `model_version`) or
  `file` (`models/model.joblib`)
- `POST /predict` — body is either `{"pickup_zone": int, "hour": int}` or
  `{"lat": float, "lng": float, "hour": int}`, with an optional
  `"date": "YYYY-MM-DD"` (default: today in New York, since TLC times are
  New York local time). The response repeats the date it predicted for.
- `GET /rankings?hour=18&top_n=10` — zones ranked by predicted demand for
  that hour (optionally `&date=YYYY-MM-DD`), for the driver-guidance use
  case described below

The date now changes the answer. With the committed model, the Midtown
point in the examples below (`lat` 40.75, `lng` -73.98, pickup zone 19) at
18:00 is 1,196 rides on Monday 14 December 2026 and 1,298 on Saturday the
19th; zone 2 (East Village, Union Square, Gramercy) goes from 567 to 851.

### Baselines

`uv run ride-demand-baselines` scores the model and every baseline on the
same rows — one per pickup zone, hour and date of September and October
2026, 29,280 rows — with the same zones. The averages use the same 12
training months as the model.

| Predictor | MAE | 95% interval | RMSE | WAPE |
|---|---:|---:|---:|---:|
| Model (LightGBM: zone, hour, day of week) | 45.47 | 42.59–48.72 | 81.27 | 16.3% |
| Zone × hour mean | 74.53 | 70.00–79.83 | 145.00 | 26.8% |
| **Zone × hour × weekday mean** | **45.37** | 42.48–48.61 | **81.22** | **16.3%** |
| Zone × hour × weekday mean, last training month only | 63.48 | 58.74–68.53 | 118.20 | 22.8% |
| *Seasonal naive (same zone and hour, 7 days earlier)* | 41.70 | 37.23–46.40 | 82.99 | 15.0% |
| *Persistence (same zone and hour, 1 day earlier)* | 65.26 | 57.84–72.94 | 146.13 | 23.4% |

The two rows in italics look back into the two months the TLC has not
published yet when a prediction is made, so the service could not compute
them. They show what fresher data would be worth, not what the model
should already be beating. Intervals are a day-block bootstrap: 2,000
resamples of the 61 test days.

What the table says:

- **Day of week does what it was added for.** The model's MAE is 39% below
  the zone × hour mean (29.1 rides lower; 95% interval of the difference
  25.0–33.3).
- **The model does not beat a weekday average.** It is 0.11 rides higher
  (0.08–0.13), which is 0.2%. Its inputs are zone, hour and weekday, so a
  value per zone, hour and weekday is the most it can learn, and it has
  learned that: row by row its prediction differs from the average by 1.7
  rides on average and 12 at most, on a mean count of 278. The no-ML average
  would serve the same forecasts.
- **Fresher data is not a clear win either.** Seasonal naive is 8% lower in
  MAE on these two months, but the interval of the difference (−8.3 to
  +1.4) includes zero, its RMSE is higher, and on the six selection months
  it was the other way round (44.2 against 42.1 for the model). It wins
  when the level of demand shifts, as in October (33.6 against 44.0), and
  loses when it doesn't.

Where the error is, from the same predictions broken down
(`baselines.compare_baselines` returns them row by row):

- **Level.** Nothing in the model's inputs says whether demand is rising.
  Over the two months it predicted 6.7% fewer rides than happened, and 10%
  fewer in October.
- **Holidays.** Labor Day (Monday 7 September) is the worst day at 42%
  WAPE, the five days before it are at 23–30%, and Halloween is at 26%. The
  median day is at 15%.
- **Quiet zones.** The 13 busiest pickup zones, with 91% of rides, are at
  11–20% WAPE. The two quietest, each with under 0.5% of rides, are at
  81–90%.
- **Time of day.** 11–14% from 10:00 to 18:00, 22–24% from midnight to
  06:00.

### How the settings were chosen

All on test months March–August 2026 (`--end-month 2026-08`), each with a
two-month gap after its training window. WAPE, lower is better:

| Training window (20 zones) | 1 month | 3 | 6 | **12** | 24 |
|---|---:|---:|---:|---:|---:|
| `ride-demand-backtest` | 19.20% | 18.49% | 17.25% | **16.88%** | 17.19% |

| Pickup zones (12-month window) | 10 | **20** | 30 | 40 |
|---|---:|---:|---:|---:|
| `ride-demand-backtest --zones` | 15.49% | **16.88%** | 17.63% | 18.28% |

- **Window: 12 months.** It was also the best at 10, 30 and 40 zones when
  the full grid was run before tuning.
- **Zones: 20, kept as a product choice.** No score picks a count on TLC
  data. Error as a share of rides rises with the count, as it must when the
  same rides are split more finely. The silhouette score
  (`ride-demand-validate-k`) only rises with it too, because the points
  being clustered are 263 zone centres rather than raw coordinates. At 20
  the quietest zone still has about 0.5% of pickups; at 40 it has 0.1%.
- **Hyperparameters: best of 30 random configurations**
  (`ride-demand-tune`), WAPE 16.88% against 17.20% for the notebook's 2016
  values. The ten best trials are within 0.06 points of each other and all
  are large models. On these six months the weekday average scores 16.65%,
  so tuning narrowed the gap to it without closing it.

The tables use the final hyperparameters. Window and zone count were first
chosen with the notebook's values, then the hyperparameters were tuned at
that window; neither table changed its order afterwards.

### Before the retrain

The first served model was trained on the first 145 days of the 2016 Kaggle
data, on zone and hour only. On its 38-day test split (18,240 rows) it
scored MAE 4.558, the same as the zone × hour training mean to three
decimals, and it stayed within 0.03 rides of that mean on every row. A
zone × hour × weekday average scored 3.597, 21% better. That result is why
the API takes a date and the model now uses day of week. The retrain closes
that gap; it does not reverse it. The 2016 model is in the git history of
`models/model.joblib`.

## Stack

`uv`-managed.

- **Service** (default install): pandas, NumPy, scikit-learn, LightGBM,
  FastAPI, Uvicorn, Pydantic, joblib.
- **MLOps** (also in the default install, used only when configured):
  `mlflow-skinny` for experiment tracking and the model registry, active
  when `MLFLOW_TRACKING_URI` is set; DVC with S3 support for the pipeline
  and data versioning.
- **Local stack** (`docker-compose.yml`): SeaweedFS as S3-compatible
  object storage, Postgres 16, an MLflow tracking server and the API.
- **Notebook only** (`uv sync --extra notebook`): XGBoost (the untuned
  baseline and the tuning comparison point), GeoPandas, `osmnx` +
  `contextily` (OSM boundaries and basemaps), `geopy` (geodesic distance),
  `statsmodels` (Holt-Winters ETS baseline), matplotlib/seaborn, Jupyter.

## Quick start

No Kaggle API credentials are required — this uses a manual download:

1. Download `train.csv` from Kaggle's
   [New York City Taxi Trip Duration](https://www.kaggle.com/c/nyc-taxi-trip-duration/data)
   dataset (sign-in required, free).
2. Place it at `data/raw/train.csv`.
3. ```bash
   uv sync --extra notebook
   uv run jupyter lab   # open notebooks/ride_demand_forecasting.ipynb,
                        # select the "ride-demand-forecasting" kernel
   ```

Re-running top to bottom takes a few minutes — most of it is a row-wise
geodesic distance calculation over ~1.4M rides and a couple of OSM/basemap
network calls.

## Running the service

A trained artifact is already committed, so this works without downloading
any data:

```bash
uv sync
uv run uvicorn ride_demand_forecasting.api.main:app --reload
```

```bash
curl -X POST localhost:8000/predict -H 'Content-Type: application/json' \
  -d '{"pickup_zone": 5, "hour": 18}'

curl -X POST localhost:8000/predict -H 'Content-Type: application/json' \
  -d '{"lat": 40.75, "lng": -73.98, "hour": 18, "date": "2026-12-19"}'

curl 'localhost:8000/rankings?hour=18&top_n=10'
```

Or with Docker:

```bash
docker build -t ride-demand-forecasting .
docker run -p 8000:8000 ride-demand-forecasting
```

Retraining uses current NYC TLC trip data, not the Kaggle file:

```bash
uv run ride-demand-ingest  # downloads the monthly files not yet in data/raw/tlc
uv run ride-demand-train   # trains on the latest 12 months, writes models/model.joblib
```

> **This replaces the documented model.** The example outputs in this
> README come from the committed model, trained on November 2025–October
> 2026. To experiment without replacing it, point `RDF_MODEL_PATH` at
> another file. Pickup zone numbers also change with a retrain: the zones
> are clustered again on each training window, so zone 5 of one model is
> not zone 5 of the next.

Ingestion fetches about 60 MB per month and only what is missing, so it is
safe to re-run; `--start` and `--end` (as `YYYY-MM`) choose the range. The
TLC publishes about two months late, so the newest months are reported as
not published yet. Training evaluates with the same two-month gap between
its data and the test month, and skips evaluation when there isn't enough
history for that.

Checks that justify the pipeline's settings and its reported score, each
run on recent TLC months:

```bash
uv run ride-demand-backtest    # training-window lengths and zone counts
uv run ride-demand-validate-k  # number of pickup zones on the latest window
uv run ride-demand-tune        # random search over LightGBM hyperparameters
uv run ride-demand-baselines   # the model against naive baselines, with intervals
```

Each takes `--end-month YYYY-MM` and ignores the months after it. Choosing
settings with a cutoff a few months back keeps the newest months unseen for
the baselines table. To reproduce the numbers in this README:

```bash
uv run ride-demand-ingest --start 2024-02 --end 2026-10   # 33 months, about 2 GB
uv run ride-demand-backtest --windows 1 3 6 12 24 --end-month 2026-08
uv run ride-demand-backtest --windows 12 --zones 10 20 30 40 --end-month 2026-08
uv run ride-demand-tune --end-month 2026-08               # about half an hour; the
                                                          # adopted set is now "current"
uv run ride-demand-baselines --end-month 2026-10
```

### Tracking, promotion and the local stack

None of this is needed to serve or retrain; without `MLFLOW_TRACKING_URI`
training logs nothing and the API serves the model file.

```bash
docker compose up -d                  # SeaweedFS, Postgres, MLflow (port 5001), API
cp .env.example .env
uv run --env-file .env dvc repro      # ingest -> train -> promote, whatever is out of date
uv run --env-file .env ride-demand-promote --list         # registered versions
uv run --env-file .env ride-demand-promote --version 3    # roll back or override
```

With `MLFLOW_TRACKING_URI` set, `ride-demand-train` logs each run to MLflow.
`ride-demand-promote` registers the new model and moves the registry's
`champion` alias to it unless its error (WAPE) is more than
`RDF_PROMOTION_TOLERANCE` (5%) higher than the current model's. Both are
scored on the newest month, each trained on data up to the same month, so
the rule compares the pipeline rather than how recent the data is. The
decision is written to `models/promotion.json`.

At startup the API loads the `champion` version from the registry. If
MLflow is not configured, unreachable, slower than
`RDF_REGISTRY_LOAD_TIMEOUT_S` or has nothing promoted, it serves
`models/model.joblib` instead; `/health` says which. It reads the registry
at startup only, so restart it after a promotion
(`docker compose restart api`).

`dvc.yaml` runs ingest, train and promote as stages, and `dvc push` /
`dvc pull` sync `data/raw/tlc` with the remote in `.dvc/config`
(`s3://ride-demand-forecasting/dvc`; set the endpoint per machine in
`.dvc/config.local`). Every port in the compose stack is bound to
127.0.0.1 by default and its credentials are local-only placeholders:
change both in `.env` before reaching it from another machine.

Configuration is via environment variables:

| Variable | Default | Purpose |
|---|---|---|
| `RDF_MODEL_PATH` | `models/model.joblib` | Artifact the API loads and the training CLI writes |
| `RDF_TLC_DATA_DIR` | `data/raw/tlc` | Where monthly trip files are downloaded to and read from |
| `RDF_MODEL_STALENESS_WARNING_DAYS` | `30` | Artifact age above which the API logs a warning at startup |
| `MLFLOW_TRACKING_URI` | unset | MLflow server for tracking, promotion and the API's registry lookup; unset turns all three off |
| `RDF_PROMOTION_TOLERANCE` | `0.05` | How much higher (relative WAPE) a new model's error may be and still be promoted |
| `RDF_REGISTRY_LOAD_TIMEOUT_S` | `30` | How long the API waits for the registry at startup before serving the file |
| `RDF_MLFLOW_EXPERIMENT`, `RDF_MLFLOW_MODEL_NAME` | `ride-demand-forecasting` | MLflow experiment and registered model names |
| `RDF_METRICS_PATH`, `RDF_PROMOTION_PATH` | `models/metrics.json`, `models/promotion.json` | Latest evaluation metrics and promotion decision, for DVC |

The staleness check is passive — it logs, and never blocks startup or
requests. The committed artifact was trained on 2026-12-09 on data through
October 2026. Retraining is a manual step, so it passes the default
threshold a month later and stays past it until the next retrain. Raise the
variable to silence it.

## Project structure

```
.
├── data/
│   ├── raw/          # train.csv (Kaggle, for the notebook) and tlc/ (monthly
│   │                 # files, for training) — both gitignored
│   └── processed/    # agg_train.csv / agg_test.csv, generated by the notebook
├── models/
│   ├── model.joblib  # committed, trained artifact backing the API
│   └── metrics.json  # its training run's evaluation
├── notebooks/
│   └── ride_demand_forecasting.ipynb
├── src/ride_demand_forecasting/
│   ├── data.py, features.py, clustering.py   # pipeline building blocks
│   ├── ingest.py                             # downloads monthly TLC trip files
│   ├── zones.py                              # TLC zone IDs to centre points
│   ├── train.py                              # training entry point
│   ├── validation.py                         # backtest, validate-k and tune commands
│   ├── baselines.py                          # the model against naive baselines
│   ├── tracking.py, registry.py              # MLflow runs and the model registry
│   ├── promote.py                            # the promotion rule and command
│   ├── inference.py                          # loads the artifact, serves predictions
│   └── api/                                  # FastAPI app
├── tests/
├── docker/mlflow/    # image for the compose stack's MLflow server
├── docker-compose.yml
├── dvc.yaml          # ingest -> train -> promote
├── .env.example
├── Dockerfile
└── .github/workflows/ci.yml
```

## Status

| Phase | Scope | Status |
|---|---|---|
| 1 | EDA, zone clustering, baseline XGBoost demand model, deployment strategy, A/B test design | Done |
| 2 | Productionized service — FastAPI, Docker, tests, CI | Done |
| 3 | Notebook research extensions — recency features, time-series baselines, weather/holiday | Done |
| 4 | Move the service to current monthly TLC data | Done — ingestion, rolling-window training, settings re-checked on TLC data, model trained through October 2026 and committed; MLflow tracking, registry promotion and a DVC pipeline in place |
| — | A `date` input with day of week | Done — 39% below the zone × hour mean, level with the weekday average |
| — | Register and promote the committed model on a running MLflow stack | Next — it was trained without an MLflow server, so the registry has no version of it |
| — | Inputs a weekday average cannot use: demand level, holidays | Open — where the remaining error is (see [Baselines](#baselines)) |
| — | Stateful serving for recency features | Deferred — needs a state store the service doesn't have yet |
| — | Weather at serving time, real-time streaming | Not planned — see Limitations |

## Limitations

- **Public data as a structural analog, not the original dataset** — same
  shape (timestamped pickups and dropoffs), different city, and no fare
  data in the notebook (trip duration stands in for ride value throughout —
  see the note at the top of the notebook). The service's data is yellow
  taxis only: street hails, concentrated in Manhattan and at the airports.
  App-based ride-hailing trips are published separately by the TLC and are
  not in it.
- **The model is a learned weekday average** — it matches a zone × hour ×
  weekday mean to within 0.2% and does not beat it
  ([Baselines](#baselines)). LightGBM adds nothing here that the average
  doesn't already give; it will only earn its place with inputs the average
  cannot use.
- **No sense of level** — nothing tells the model whether demand is rising
  or which season it is. It under-predicted September–October 2026 by 6.7%
  in total. The notebook's recency extension points the same way, but lags
  need a stateful service and data fresher than the TLC's two-month delay.
- **Holidays are the worst days** — Labor Day 2026 scores 42% WAPE against
  a median day's 15%. The API already takes the `date` a holiday flag would
  need; the flag is not built. The notebook's evidence for it was thin (one
  holiday in its test window); this is one more holiday, not a study.
- **Quiet zones are forecast badly** — the two quietest of the 20 pickup
  zones, each under 0.5% of rides, are at 81–90% WAPE. Rankings between
  busy zones are the reliable part.
- **Zone numbers are not stable** — pickup zones are clustered again at
  every retrain, so a zone number means something only for one model. A
  client should send coordinates, or re-read the zones after a retrain.
- **Two held-out months** — the reported score covers September and October
  2026. Other seasons were only seen while choosing settings (March–August
  2026, WAPE 16.9% after tuning), where July and August were the hardest
  months.
- **Weather stays out of the service** — the notebook's weather result is
  negative but confounded (one blizzard, all of it in the training window),
  and using weather for real would need a live forecast dependency.
- **Batch retraining only** — no scheduled retraining/CD pipeline yet (the
  notebook's deployment strategy section sketches an Airflow-based one);
  `dvc repro` (ingest → train → promote) is a manual step for now, and the
  committed model has not been through the registry.
- **The notebook rests on ~6 months of 2016 data** — January to June only,
  so its EDA and model comparisons say nothing about other seasons; its
  ~5-week test window is drawn from that same span.

## License

[MIT](LICENSE)
