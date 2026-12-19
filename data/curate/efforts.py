"""Limit-curve points (best efforts) and speed-at-HR measurements (steady segments)."""

import polars as pl

from data import config, schemas


def best_efforts(
    streams_1s: pl.DataFrame, runs: pl.DataFrame, durations_s=None
) -> pl.DataFrame:
    """Fastest window of each duration per run, with HR and grade over that window.

    A window only counts if it is fully covered by the 1 s grid (no pause inside).
    """
    durations_s = durations_s or config.BEST_EFFORT_DURATIONS_S
    usable = runs.filter("usable").select("activity_id", "date", "hr_source")
    base = (
        streams_1s.lazy()
        .join(usable.lazy(), on="activity_id", how="semi")
        .sort("activity_id", "timestamp")
    )
    parts = []
    for d in durations_s:
        w = f"{d}s"
        part = (
            base.with_columns(
                v=pl.col("speed")
                .rolling_mean_by("timestamp", window_size=w)
                .over("activity_id"),
                hr=pl.col("heart_rate")
                .rolling_mean_by("timestamp", window_size=w)
                .over("activity_id"),
                g=pl.col("grade")
                .rolling_mean_by("timestamp", window_size=w)
                .over("activity_id"),
                n=pl.col("timestamp")
                .is_not_null()
                .cast(pl.Int32)
                .rolling_sum_by("timestamp", window_size=w)
                .over("activity_id"),
            )
            .filter(pl.col("n") == d)
            .sort("v", descending=True)
            .group_by("activity_id")
            .first()
            .select(
                "activity_id",
                duration_s=pl.lit(d, pl.Int64),
                speed_kmh=pl.col("v") * 3.6,
                heart_rate=pl.col("hr"),
                start_offset_s=pl.col("elapsed_s") - d + 1,
                grade=pl.col("g"),
            )
        )
        parts.append(part)
    out = pl.concat(parts).collect().join(usable, on="activity_id", how="inner")
    return schemas.conform(out, schemas.BEST_EFFORTS).sort("activity_id", "duration_s")


def steady_segments(streams_1s: pl.DataFrame, runs: pl.DataFrame) -> pl.DataFrame:
    """Non-overlapping 3-min windows after the first 8 min with steady speed."""
    seg = config.STEADY_SEGMENT_S
    usable = runs.filter("usable").select("activity_id", "date", "hr_source")
    out = (
        streams_1s.lazy()
        .join(usable.lazy().select("activity_id"), on="activity_id", how="semi")
        .filter(pl.col("elapsed_s") >= config.STEADY_SKIP_FIRST_S)
        .with_columns(bucket=(pl.col("elapsed_s") - config.STEADY_SKIP_FIRST_S) // seg)
        .group_by("activity_id", "segment", "bucket")
        .agg(
            start_offset_s=pl.col("elapsed_s").min(),
            duration_s=pl.len().cast(pl.Int64),
            speed=pl.col("speed").mean(),
            speed_sd=pl.col("speed").std(),
            heart_rate=pl.col("heart_rate").mean(),
            hr_null=pl.col("heart_rate").is_null().any(),
            grade=pl.col("grade").mean(),
        )
        .filter((pl.col("duration_s") == seg) & ~pl.col("hr_null"))
        .with_columns(
            speed_cv=pl.col("speed_sd") / pl.col("speed"),
            speed_kmh=pl.col("speed") * 3.6,
        )
        .filter(pl.col("speed_cv") < config.STEADY_MAX_SPEED_CV)
        .collect()
        .join(usable, on="activity_id", how="inner")
    )
    return schemas.conform(out, schemas.STEADY_SEGMENTS).sort(
        "activity_id", "start_offset_s"
    )
