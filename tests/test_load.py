import datetime as dt

import numpy as np
import polars as pl
import pytest

from data.curate import metrics


def test_training_load_matches_trainingpeaks_recursion():
    out = metrics.training_load(np.array([100.0, 0.0]), tc=42, seed=0.0)
    assert out[0] == pytest.approx(100 / 42)
    assert out[1] == pytest.approx(100 / 42 * (1 - 1 / 42))


def test_training_load_seeded_level_is_steady_for_constant_load():
    out = metrics.training_load(np.full(10, 50.0), tc=42, seed=50.0)
    np.testing.assert_allclose(out, 50.0)


def test_threshold_uses_latest_row_on_or_before_date():
    thresholds = pl.DataFrame(
        {
            "date": [dt.date(2024, 1, 1), dt.date(2024, 6, 1)],
            "threshold_kmh": [13.0, 15.0],
        }
    )
    dates = pl.Series([dt.date(2023, 12, 1), dt.date(2024, 5, 31), dt.date(2024, 6, 1)])
    out = metrics._threshold_kmh_by_date(dates, thresholds)
    assert out.to_list() == [13.0, 13.0, 15.0]


# The spike sits after the seed window: CTL/ATL are seeded with the mean of the
# first 42 days, so loads inside that window do reach earlier days. Those days
# are flagged burn_in and kept out of modelling.
SPIKE_DAY = 60


def _metrics(n_days=80, spike_day=SPIKE_DAY, spike_rtss=500.0):
    dates = [dt.date(2025, 1, 1) + dt.timedelta(days=i) for i in range(n_days)]
    rtss = [spike_rtss if i == spike_day else 50.0 for i in range(n_days)]
    return pl.DataFrame({"date": dates, "rTSS": rtss, "distance_km": 10.0, "EF": 0.024})


def _no_other():
    return pl.DataFrame(schema={"date": pl.Date, "hrTSS": pl.Float64})


@pytest.mark.parametrize("col", ["CTL", "ATL", "FORM", "Volume"])
def test_morning_load_excludes_the_run_itself(col):
    """A run's own load must not leak into its features."""
    spike_day = SPIKE_DAY
    out = {}
    for rtss in (500.0, 50.0):
        m = _metrics(spike_rtss=rtss)
        if col == "Volume":
            m = m.with_columns(
                distance_km=pl.when(pl.int_range(pl.len()) == spike_day)
                .then(rtss)
                .otherwise(10.0)
            )
        load = metrics.daily_load(m, _no_other())
        out[rtss] = metrics.add_morning_load(m, load)[col].to_list()
    assert out[500.0][: spike_day + 1] == out[50.0][: spike_day + 1]
    assert out[500.0][spike_day + 1] != out[50.0][spike_day + 1]


def test_form_is_yesterdays_ctl_minus_atl():
    load = metrics.daily_load(_metrics(), _no_other())
    diff = (load["CTL"] - load["ATL"]).shift(1)
    assert load["FORM"].to_list()[1:] == pytest.approx(diff.to_list()[1:])


def test_spike_day_is_after_burn_in_seed_window():
    assert SPIKE_DAY >= metrics.SEED_DAYS


def test_seeding_avoids_zero_start():
    load = metrics.daily_load(_metrics(spike_rtss=50.0), _no_other())
    assert load["CTL"][0] == pytest.approx(50.0)


def test_other_sports_count_only_in_total_load():
    other = pl.DataFrame({"date": [dt.date(2025, 1, 10)], "hrTSS": [200.0]})
    plain = metrics.daily_load(_metrics(spike_rtss=50.0), _no_other())
    mixed = metrics.daily_load(_metrics(spike_rtss=50.0), other)
    assert plain["CTL"].to_list() == mixed["CTL"].to_list()
    assert mixed["CTL_all"][9] > plain["CTL_all"][9]
