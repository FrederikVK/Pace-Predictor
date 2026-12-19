"""New pipeline vs the old pandas outputs (tests/golden/, local only).

Differences are expected only from the deliberate fixes in the data-prep plan:
raw instead of smoothed distance, single instead of double smoothing, and a dated
threshold. Comparing at the old constant threshold isolates the first two.
"""

from pathlib import Path

import polars as pl
import pytest

from data import config

pytestmark = pytest.mark.slow

GOLDEN = Path("tests/golden/running_to_metrics.parquet")


@pytest.fixture(scope="module")
def joined():
    if not GOLDEN.exists() or not config.RUN_METRICS.exists():
        pytest.skip("golden snapshot or curated run_metrics not present")
    old = pl.read_parquet(GOLDEN).with_columns(pl.col("activity_id").cast(pl.Int64))
    new = pl.read_parquet(config.RUN_METRICS)
    return old.join(new, on="activity_id", suffix="_new")


def test_nearly_all_old_runs_are_kept(joined):
    old_n = pl.read_parquet(GOLDEN).height
    assert joined.height >= 0.97 * old_n  # dropped: runs < 1 km, implausible speeds


def test_duration_unchanged(joined):
    diff = (joined["duration_seconds_new"] - joined["duration_seconds"]).abs()
    # a few seconds can move where pauses split the 1 s grid
    assert diff.max() <= 5
    assert (diff == 0).mean() > 0.99


def test_distance_only_slightly_longer(joined):
    rel = joined["distance_km_new"] / joined["distance_km"] - 1
    assert 0 <= rel.median() < 0.01


def test_rtss_at_old_threshold_within_smoothing_effect(joined):
    rtss_old_thr = (
        joined["rTSS_new"]
        * (
            joined["threshold_speed_new"]
            if "threshold_speed_new" in joined.columns
            else joined["threshold_speed"] / config.FTP
        )
        ** 2
    )
    rel = rtss_old_thr / joined["rTSS"] - 1
    assert 0 <= rel.median() < 0.01
    assert rel.abs().quantile(0.99) < 0.10
