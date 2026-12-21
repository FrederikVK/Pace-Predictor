"""New pipeline vs the old pandas outputs (tests/golden/, local only).

Differences are expected only from the deliberate fixes in the data-prep plan:
raw instead of smoothed distance, single instead of double smoothing, a dated
threshold, and grade adjustment from the DEM. Comparing at the old constant
threshold, without grade adjustment, isolates the first two.
"""

from pathlib import Path

import polars as pl
import pytest

from data import config, io
from data.curate import metrics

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
    # The old pipeline had no grade adjustment, so it is switched off here
    if not config.STREAMS_1S.exists():
        pytest.skip("curated streams_1s not present")
    flat = metrics.run_metrics(
        pl.read_parquet(config.STREAMS_1S).with_columns(gap_factor=pl.lit(1.0)),
        pl.read_parquet(config.RUNS),
        io.read_threshold_csv(),
    ).select("activity_id", rtss_flat="rTSS", threshold_flat="threshold_speed")
    df = joined.join(flat, on="activity_id", how="inner")
    assert df.height == joined.height
    rtss_old_thr = df["rtss_flat"] * (df["threshold_flat"] / config.FTP) ** 2
    rel = rtss_old_thr / df["rTSS"] - 1
    assert 0 <= rel.median() < 0.01
    assert rel.abs().quantile(0.99) < 0.10


def test_grade_adjustment_is_small_on_mostly_flat_runs(joined):
    # normalized speed relative to the old one; a DEM error would blow this up
    rel = joined["normalized_speed_new"] / joined["normalized_speed"] - 1
    assert rel.median() == pytest.approx(0, abs=0.02)
