"""curated/runs.parquet: running activities with data-quality flags."""

import polars as pl

from data import config, elevation, schemas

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


def dem_elevation_gain(streams: pl.DataFrame) -> pl.DataFrame:
    """Climb per run from the DEM profile, counting rises of at least 2 m."""
    rows = []
    for (activity_id,), g in streams.sort("activity_id", "timestamp").group_by(
        "activity_id", maintain_order=True
    ):
        profile = elevation.smooth_by_distance(
            g["distance"].to_numpy(), g["dem_altitude"].to_numpy()
        )
        rows.append((activity_id, elevation.hysteresis_gain(profile)))
    return pl.DataFrame(
        rows,
        schema={"activity_id": pl.Int64, "dem_elevation_gain": pl.Float64},
        orient="row",
    ).with_columns(pl.col("dem_elevation_gain").fill_nan(None))


def build_runs(
    activities: pl.DataFrame, streams: pl.DataFrame, streams_1s: pl.DataFrame
) -> pl.DataFrame:
    runs = running_activities(activities)
    df = (
        runs.join(stream_quality(streams), on="activity_id", how="left")
        .join(best_60s(streams_1s), on="activity_id", how="left")
        .join(dem_elevation_gain(streams), on="activity_id", how="left")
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
    return schemas.conform(assign_sessions(df), schemas.RUNS).sort("start_time_gmt")


def assign_sessions(runs: pl.DataFrame) -> pl.DataFrame:
    """Group runs less than SESSION_GAP_S apart into sessions.

    All running activities count (also sub-1 km warm-ups), so a short jog between
    two parts doesn't split the session.
    """
    end = pl.col("start_time_gmt") + pl.duration(
        milliseconds=(pl.col("duration_s").fill_null(0) * 1000).cast(pl.Int64)
    )
    return (
        runs.sort("start_time_gmt")
        .with_columns(
            _gap_s=(pl.col("start_time_gmt") - end.shift(1)).dt.total_seconds()
        )
        .with_columns(
            session_id=pl.when(
                pl.col("_gap_s").is_null() | (pl.col("_gap_s") > config.SESSION_GAP_S)
            )
            .then(pl.col("activity_id"))
            .forward_fill()
        )
        .with_columns(
            session_part=(pl.int_range(pl.len()).over("session_id") + 1).cast(pl.Int32)
        )
        .drop("_gap_s")
    )
