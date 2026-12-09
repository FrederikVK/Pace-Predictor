"""curated/runs.parquet: running activities with data-quality flags."""

import polars as pl

from data import config, schemas

LOCK_MIN_SPEED = 2.2  # m/s; cadence lock is only meaningful while running
MAX_ACCEL = 4.0  # m/s^2; faster speed changes are GPS spikes


def running_activities(activities: pl.DataFrame) -> pl.DataFrame:
    return activities.filter(pl.col("activity_type").is_in(config.RUNNING_TYPES))


def stream_quality(streams: pl.DataFrame) -> pl.DataFrame:
    """Per-run HR and GPS quality from original-resolution streams."""
    return (
        streams.lazy()
        .sort("activity_id", "timestamp")
        .with_columns(
            _dt=pl.col("timestamp").diff().dt.total_seconds().over("activity_id"),
            _dv=pl.col("speed").diff().abs().over("activity_id"),
        )
        .group_by("activity_id")
        .agg(
            hr_missing_share=pl.col("heart_rate").is_null().mean(),
            hr_cadence_lock=(
                ((pl.col("heart_rate") - pl.col("cadence")).abs() <= 2)
                .filter(
                    (pl.col("speed") > LOCK_MIN_SPEED)
                    & pl.col("heart_rate").is_not_null()
                )
                .mean()
            ),
            gps_spike_share=(
                (pl.col("_dv") / pl.col("_dt").clip(1, None)) > MAX_ACCEL
            ).mean(),
        )
        .collect()
    )


def best_60s(streams_1s: pl.DataFrame) -> pl.DataFrame:
    return (
        streams_1s.lazy()
        .sort("activity_id", "timestamp")
        .with_columns(
            v60=pl.col("speed")
            .rolling_mean_by("timestamp", window_size="60s")
            .over("activity_id"),
            n60=pl.col("timestamp")
            .is_not_null()
            .cast(pl.Int32)
            .rolling_sum_by("timestamp", window_size="60s")
            .over("activity_id"),
        )
        .filter(pl.col("n60") == 60)
        .group_by("activity_id")
        .agg(best_60s_kmh=pl.col("v60").max() * 3.6)
        .collect()
    )


def build_runs(
    activities: pl.DataFrame, streams: pl.DataFrame, streams_1s: pl.DataFrame
) -> pl.DataFrame:
    runs = running_activities(activities)
    df = (
        runs.join(stream_quality(streams), on="activity_id", how="left")
        .join(best_60s(streams_1s), on="activity_id", how="left")
        .with_columns(
            date=pl.col("start_time_local").dt.date(),
            distance_km=pl.col("distance_m") / 1000,
            avg_speed_kmh=pl.col("avg_speed") * 3.6,
            max_speed_kmh=pl.col("max_speed") * 3.6,
            is_running=pl.lit(True),
        )
        .with_columns(
            implausible_speed=(pl.col("avg_speed_kmh") > 20)
            | (pl.col("best_60s_kmh") > config.MAX_RUN_SPEED_KMH),
            hr_missing=pl.col("avg_hr").is_null()
            | (pl.col("hr_missing_share").fill_null(1) > 0.5),
        )
        .with_columns(
            hr_dropout=~pl.col("hr_missing") & (pl.col("hr_missing_share") > 0.1),
            usable=pl.col("is_running")
            & ~pl.col("implausible_speed").fill_null(False)
            & (pl.col("distance_km") >= 1)
            & pl.col(
                "best_60s_kmh"
            ).is_not_null(),  # has at least a minute of stream data
        )
    )
    return schemas.conform(df, schemas.RUNS).sort("start_time_gmt")
