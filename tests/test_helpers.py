import datetime as dt

import polars as pl
import pytest

from models.utils import helpers


def _runs(n_burn_in, n_after):
    n = n_burn_in + n_after
    return pl.DataFrame(
        {
            "timestamp": pl.datetime_range(
                dt.datetime(2024, 1, 1, 7),
                dt.datetime(2024, 1, 1, 7) + dt.timedelta(days=n - 1),
                "1d",
                eager=True,
            ),
            "burn_in": [True] * n_burn_in + [False] * n_after,
        }
    )


def test_first_cutoff_is_month_end_after_min_runs_past_burn_in():
    # burn-in Jan 1 - Mar 30 (90 days); the 50th later run is on May 18
    assert helpers.first_cutoff(_runs(90, 60), min_runs=50) == "2024-05-31"


def test_first_cutoff_raises_without_enough_runs():
    with pytest.raises(ValueError, match="after burn-in"):
        helpers.first_cutoff(_runs(90, 10), min_runs=50)


def test_label_ids_start_after_six_weeks():
    df = helpers.add_label_id_to_df(_runs(0, 50))
    labels = df["label_id"].to_list()
    assert labels[:44] == [0] * 44  # first day + 43 days
    assert labels[44:47] == [1, 2, 3]


def test_month_end_label_ids_pick_closest_run():
    df = helpers.add_label_id_to_df(_runs(0, 150))
    out = helpers.find_month_end_label_ids(df, start="2024-03-31", end="2024-05-15")
    # runs at 07:00 each day: closest to midnight of a month-end is that day's run
    dates = list(out.values())
    assert dates == [dt.date(2024, 3, 31), dt.date(2024, 4, 30), dt.date(2024, 5, 15)]
    by_date = dict(zip(df["timestamp"].dt.date(), df["label_id"], strict=True))
    assert list(out) == [by_date[d] for d in dates]
