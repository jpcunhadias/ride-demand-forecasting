"""How the model compares with predictors that need no model at all.

Every predictor is scored on the same rows - one per (pickup zone, hour, date) of each
test month - with the same zones, fit on the training window that ends `gap_months`
before the test month, as in training's own evaluation.

Two kinds of baseline are kept apart, because only the first is a fair opponent:

- averages over the training window, which use exactly what the model is given;
- seasonal naive and persistence, which look back 7 days and 1 day. Trip data arrives
  about two months late, so the service could not compute these. They show what fresher
  data would be worth, not what the model should already be beating.
"""

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from ride_demand_forecasting.config import (
    N_PICKUP_ZONES,
    RANDOM_STATE,
    TLC_DATA_DIR,
    TLC_EVAL_GAP_MONTHS,
    TLC_TRAIN_WINDOW_MONTHS,
)
from ride_demand_forecasting.features import zone_hour_daily_counts
from ride_demand_forecasting.ingest import CENTROIDS_FILENAME, trip_path
from ride_demand_forecasting.train import features_and_target, fit, load_months, window_on_disk
from ride_demand_forecasting.validation import LOG_FORMAT, add_end_month_argument, months_on_disk

logger = logging.getLogger(__name__)

MODEL = "Model"
ZONE_HOUR_MEAN = "Zone x hour mean"
WEEKDAY_MEAN = "Zone x hour x weekday mean"
RECENT_WEEKDAY_MEAN = "Zone x hour x weekday mean, last training month"
SEASONAL_NAIVE = "Seasonal naive (7 days earlier)"
PERSISTENCE = "Persistence (1 day earlier)"
# Predictors that need data from inside the publication lag.
NEEDS_FRESH_DATA = (SEASONAL_NAIVE, PERSISTENCE)

DEFAULT_TEST_MONTHS = 2
DEFAULT_BOOTSTRAP_SAMPLES = 2000
KEYS = ["pickup_zone", "hour"]


def _group_mean(counts: pd.DataFrame, by: list[str], rows: pd.DataFrame) -> np.ndarray:
    """The mean ride count per `by` group of `counts`, looked up for each of `rows`."""
    means = counts.groupby(by)["ride_count"].mean().rename("prediction").reset_index()
    return rows[by].merge(means, on=by, how="left")["prediction"].to_numpy()


def _lagged(counts: pd.DataFrame, rows: pd.DataFrame, days: int) -> np.ndarray:
    """The ride count of the same zone and hour `days` earlier, for each of `rows`."""
    earlier = counts.set_index([*KEYS, "date"])["ride_count"]
    wanted = pd.MultiIndex.from_arrays(
        [rows["pickup_zone"], rows["hour"], rows["date"] - pd.Timedelta(days=days)]
    )
    return earlier.reindex(wanted).to_numpy(dtype=float)


def predict_test_month(
    test_month: pd.Period,
    train_months: list[pd.Period],
    data_dir: Path,
    zone_centroids: pd.DataFrame,
    loaded: dict[pd.Period, pd.DataFrame],
    n_zones: int,
) -> pd.DataFrame:
    """One row per (pickup zone, hour, date) of `test_month`, with the actual ride count
    and a column per predictor.

    The two look-back baselines are left out when the month before `test_month` isn't on
    disk, since its first days would have nothing to look back to.
    """
    train_data = load_months(train_months, data_dir, zone_centroids, loaded)
    test_data = load_months([test_month], data_dir, zone_centroids, loaded)
    fitted = fit(train_data, zone_centroids, n_zones)
    zone_map, zones = fitted["zone_map"], fitted["zones"]

    def counts(location_daily: pd.DataFrame) -> pd.DataFrame:
        daily = zone_hour_daily_counts(location_daily, zone_map, zones)
        daily["day_of_week"] = daily["date"].dt.dayofweek
        return daily

    rows = counts(test_data)
    X_test, y_test = features_and_target(test_data, fitted)
    # Both come from the same zero-filled table, so they line up row for row.
    assert np.array_equal(rows["ride_count"].to_numpy(), y_test.to_numpy())
    rows[MODEL] = fitted["model"].predict(X_test)

    train_counts = counts(train_data)
    weekday_keys = [*KEYS, "day_of_week"]
    rows[ZONE_HOUR_MEAN] = _group_mean(train_counts, KEYS, rows)
    rows[WEEKDAY_MEAN] = _group_mean(train_counts, weekday_keys, rows)
    last_train_month = counts(load_months(train_months[-1:], data_dir, zone_centroids, loaded))
    rows[RECENT_WEEKDAY_MEAN] = _group_mean(last_train_month, weekday_keys, rows)

    previous_month = test_month - 1
    if trip_path(previous_month, data_dir).exists():
        previous = load_months([previous_month], data_dir, zone_centroids, loaded)
        recent = counts(pd.concat([previous, test_data], ignore_index=True))
        rows[SEASONAL_NAIVE] = _lagged(recent, rows, days=7)
        rows[PERSISTENCE] = _lagged(recent, rows, days=1)
    else:
        logger.info(
            "%s is not on disk - leaving out the look-back baselines for %s",
            previous_month,
            test_month,
        )
    return rows.assign(test_month=str(test_month))


def score_predictors(
    predictions: pd.DataFrame,
    n_bootstrap: int = DEFAULT_BOOTSTRAP_SAMPLES,
    seed: int = RANDOM_STATE,
) -> pd.DataFrame:
    """MAE, RMSE and WAPE of every predictor over all rows of `predictions`, with a 95%
    interval for the MAE and for how much higher it is than the model's.

    The intervals come from resampling whole test days, since the errors of one day's
    zone-hours move together. A difference whose interval excludes zero is one the test
    days agree on.
    """
    excluded = {*KEYS, "date", "day_of_week", "ride_count", "test_month"}
    predictors = [column for column in predictions.columns if column not in excluded]
    actual = predictions["ride_count"].to_numpy(dtype=float)
    errors = predictions[predictors].to_numpy(dtype=float) - actual[:, None]

    # Every day has the same number of rows, so the mean of the days' MAEs is the MAE.
    day = predictions["date"].to_numpy()
    day_mae = pd.DataFrame(np.abs(errors), columns=predictors).groupby(day).mean()
    rng = np.random.default_rng(seed)
    resampled = rng.integers(0, len(day_mae), size=(n_bootstrap, len(day_mae)))
    boot_mae = day_mae.to_numpy()[resampled].mean(axis=1)
    boot_diff = boot_mae - boot_mae[:, [predictors.index(MODEL)]]

    mae_low, mae_high = np.percentile(boot_mae, [2.5, 97.5], axis=0)
    diff_low, diff_high = np.percentile(boot_diff, [2.5, 97.5], axis=0)
    mae = np.abs(errors).mean(axis=0)
    return pd.DataFrame(
        {
            "predictor": predictors,
            "mae": mae,
            "mae_low": mae_low,
            "mae_high": mae_high,
            "rmse": np.sqrt((errors**2).mean(axis=0)),
            "wape": np.abs(errors).sum(axis=0) / actual.sum(),
            "mae_vs_model": mae - mae[predictors.index(MODEL)],
            "mae_vs_model_low": diff_low,
            "mae_vs_model_high": diff_high,
        }
    )


def compare_baselines(
    data_dir: str | Path = TLC_DATA_DIR,
    n_test_months: int = DEFAULT_TEST_MONTHS,
    end_month: pd.Period | None = None,
    window_months: int = TLC_TRAIN_WINDOW_MONTHS,
    gap_months: int = TLC_EVAL_GAP_MONTHS,
    n_zones: int = N_PICKUP_ZONES,
) -> pd.DataFrame:
    """Predictions of the model and every baseline for each of the most recent test
    months, stacked. See `predict_test_month` for the columns.

    A predictor that couldn't be computed for every test month is dropped, so that all
    of them are scored on exactly the same rows.
    """
    data_dir = Path(data_dir)
    available = months_on_disk(data_dir, end_month)
    zone_centroids = pd.read_csv(data_dir / CENTROIDS_FILENAME)
    loaded: dict[pd.Period, pd.DataFrame] = {}

    months = []
    for test_month in available[-n_test_months:]:
        train_months = window_on_disk(test_month - gap_months, window_months, available)
        if not train_months:
            logger.info("Skipping %s: nothing on disk to train on before it", test_month)
            continue
        months.append(
            predict_test_month(test_month, train_months, data_dir, zone_centroids, loaded, n_zones)
        )
    if not months:
        raise ValueError(
            f"No test month has data {gap_months} months before it, so nothing can be compared. "
            "Ingest more months with `ride-demand-ingest --start YYYY-MM`."
        )
    predictions = pd.concat(months, ignore_index=True)
    incomplete = [
        name
        for name in NEEDS_FRESH_DATA
        if name in predictions.columns and predictions[name].isna().any()
    ]
    return predictions.drop(columns=incomplete)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format=LOG_FORMAT)
    parser = argparse.ArgumentParser(
        description="Compare the model with naive baselines on recent test months."
    )
    parser.add_argument(
        "--test-months",
        type=int,
        default=DEFAULT_TEST_MONTHS,
        help="how many of the most recent months to test on (default: %(default)s)",
    )
    add_end_month_argument(parser)
    args = parser.parse_args()

    try:
        predictions = compare_baselines(n_test_months=args.test_months, end_month=args.end_month)
    except ValueError as error:
        raise SystemExit(str(error)) from error

    for test_month, month_predictions in predictions.groupby("test_month"):
        print(f"{test_month} ({month_predictions['date'].nunique()} days)")
        table = score_predictors(month_predictions)[["predictor", "mae", "rmse", "wape"]]
        print(table.to_string(index=False, float_format="%.4f"))
        print()
    n_days = predictions.groupby("test_month")["date"].nunique().sum()
    print(f"All test months ({len(predictions)} rows, {n_days} days)")
    print(score_predictors(predictions).to_string(index=False, float_format="%.4f"))
    fresh = [name for name in NEEDS_FRESH_DATA if name in predictions.columns]
    if fresh:
        print(
            f"\n{' and '.join(fresh)} use trips from inside the publication lag, "
            "which the service does not have."
        )


if __name__ == "__main__":
    main()
