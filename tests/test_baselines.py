from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ride_demand_forecasting.baselines import (
    MODEL,
    PERSISTENCE,
    RECENT_WEEKDAY_MEAN,
    SEASONAL_NAIVE,
    WEEKDAY_MEAN,
    ZONE_HOUR_MEAN,
    compare_baselines,
    score_predictors,
)
from ride_demand_forecasting.validation import backtest, summarize_backtest

ALL_PREDICTORS = [
    MODEL,
    ZONE_HOUR_MEAN,
    WEEKDAY_MEAN,
    RECENT_WEEKDAY_MEAN,
    SEASONAL_NAIVE,
    PERSISTENCE,
]


@pytest.fixture(scope="module")
def predictions(tlc_data_dir: Path) -> pd.DataFrame:
    # Five months on disk (2026-04..08): 2026-07 is tested with a window ending
    # 2026-05, and 2026-08 with one ending 2026-06.
    return compare_baselines(data_dir=tlc_data_dir, n_test_months=2, window_months=2, n_zones=5)


@pytest.fixture(scope="module")
def scores(predictions: pd.DataFrame) -> pd.DataFrame:
    return score_predictors(predictions, n_bootstrap=200).set_index("predictor")


def test_every_predictor_is_scored_on_every_test_row(
    predictions: pd.DataFrame, scores: pd.DataFrame
) -> None:
    assert predictions["test_month"].unique().tolist() == ["2026-07", "2026-08"]
    # 5 zones x 24 hours x 62 days of July and August.
    assert len(predictions) == 5 * 24 * 62
    assert predictions[ALL_PREDICTORS].notna().all().all()
    assert scores.index.tolist() == ALL_PREDICTORS


def test_model_scores_match_the_backtest(tlc_data_dir: Path, scores: pd.DataFrame) -> None:
    # Same folds, zones and model, so the two commands must agree. The months are the
    # same length, so the mean of their MAEs is the MAE over all rows.
    backtested = summarize_backtest(
        backtest(data_dir=tlc_data_dir, windows=(2,), zone_counts=(5,), n_test_months=2)
    ).iloc[0]

    assert scores.loc[MODEL, "mae"] == pytest.approx(backtested["mae"])


def test_weekday_average_beats_the_plain_one_when_weekends_differ(scores: pd.DataFrame) -> None:
    # The synthetic data has twice as many trips on weekend days.
    assert scores.loc[WEEKDAY_MEAN, "mae"] < scores.loc[ZONE_HOUR_MEAN, "mae"]
    assert scores.loc[MODEL, "mae"] < scores.loc[ZONE_HOUR_MEAN, "mae"]
    # ... and the test days agree on it: the interval of the difference excludes zero.
    assert scores.loc[ZONE_HOUR_MEAN, "mae_vs_model_low"] > 0


def test_intervals_surround_the_point_estimates(scores: pd.DataFrame) -> None:
    assert (scores["mae_low"] <= scores["mae"]).all()
    assert (scores["mae"] <= scores["mae_high"]).all()
    assert scores.loc[MODEL, ["mae_vs_model", "mae_vs_model_low", "mae_vs_model_high"]].eq(0).all()


def test_look_back_baselines_read_the_right_day() -> None:
    # One zone-hour whose count is the day of the month, so a look-back is easy to check.
    dates = pd.date_range("2026-08-01", "2026-08-10", freq="D")
    rows = pd.DataFrame(
        {
            "pickup_zone": 0,
            "hour": 8,
            "date": dates,
            "ride_count": dates.day,
            MODEL: dates.day,
            PERSISTENCE: dates.day - 1,
        }
    )

    scores = score_predictors(rows, n_bootstrap=50).set_index("predictor")

    assert scores.loc[MODEL, "mae"] == 0
    assert scores.loc[PERSISTENCE, "mae"] == 1
    assert scores.loc[PERSISTENCE, "rmse"] == 1
    assert scores.loc[PERSISTENCE, "wape"] == pytest.approx(10 / dates.day.to_numpy().sum())


def test_persistence_and_seasonal_naive_are_the_earlier_counts(predictions: pd.DataFrame) -> None:
    series = predictions.set_index(["pickup_zone", "hour", "date"])
    zone_hour = series.xs((0, 12), level=("pickup_zone", "hour")).sort_index()

    # Within the two test months, a row's look-back is another row's actual count.
    assert np.array_equal(zone_hour[PERSISTENCE].to_numpy()[1:], zone_hour["ride_count"][:-1])
    assert np.array_equal(zone_hour[SEASONAL_NAIVE].to_numpy()[7:], zone_hour["ride_count"][:-7])


def test_look_back_baselines_are_dropped_without_the_month_before(
    tmp_path: Path, make_tlc_data_dir
) -> None:
    # 2026-07 is missing, so August's first days have nothing to look back to.
    data_dir = make_tlc_data_dir(tmp_path / "tlc", ["2026-05", "2026-06", "2026-08"])

    predictions = compare_baselines(data_dir=data_dir, n_test_months=1, window_months=2, n_zones=5)

    assert SEASONAL_NAIVE not in predictions.columns
    assert PERSISTENCE not in predictions.columns
    assert predictions[[MODEL, WEEKDAY_MEAN]].notna().all().all()


def test_end_month_hides_later_months(tlc_data_dir: Path) -> None:
    predictions = compare_baselines(
        data_dir=tlc_data_dir,
        n_test_months=1,
        end_month=pd.Period("2026-07", freq="M"),
        window_months=2,
        n_zones=5,
    )

    assert predictions["test_month"].unique().tolist() == ["2026-07"]


def test_compare_baselines_fails_clearly_without_enough_history(
    tmp_path: Path, make_tlc_data_dir
) -> None:
    data_dir = make_tlc_data_dir(tmp_path / "tlc", ["2026-08"])

    with pytest.raises(ValueError, match="nothing can be compared"):
        compare_baselines(data_dir=data_dir, n_test_months=1, n_zones=5)
