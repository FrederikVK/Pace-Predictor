"""One reading of CS per run: pulse runs below 0.90 HRmax, and maximal efforts found by RPE and finishing pulse."""

import numpy as np
import polars as pl

from models.cs_kalman import settings


def pulse_readings(
    segments: pl.DataFrame, hr_adj: pl.Series, alpha: float
) -> pl.DataFrame:
    """y = mean over the run's segments of log v_GAP - log(HR_adj/HRmax - alpha); equals log CS - log(phi - alpha) + noise."""
    return (
        segments.with_columns(hr_adj)
        .filter(pl.col("hr_adj") / settings.HR_MAX < settings.HR_OBS_MAX)
        .with_columns(
            y=pl.col("gap_ms").log()
            - (pl.col("hr_adj") / settings.HR_MAX - alpha).log()
        )
        .group_by("activity_id")
        .agg(
            date=pl.col("date").first(),
            y=pl.col("y").mean(),
            src=pl.col("hr_source").first(),
        )
        .with_columns(
            kind=pl.lit("pulse"),
            dist_m=pl.lit(None, pl.Float64),
            time_s=pl.lit(None, pl.Float64),
        )
    )


def snap_distance(dist_m: float, track: bool) -> float:
    """GPS distance snapped to a standard track or road distance when close enough."""
    std = np.array(settings.TRACK_DISTANCES_M if track else settings.ROAD_DISTANCES_M)
    k = int(np.argmin(np.abs(std / dist_m - 1)))
    tol = settings.TRACK_SNAP if track else settings.ROAD_SNAP
    return float(std[k]) if abs(std[k] / dist_m - 1) < tol else dist_m


def end_pulse(streams: pl.DataFrame) -> pl.DataFrame:
    """Mean pulse fraction over the last 60 s of each activity."""
    return (
        streams.sort("activity_id", "timestamp")
        .with_columns(
            left=(
                pl.col("timestamp").max().over("activity_id") - pl.col("timestamp")
            ).dt.total_seconds()
        )
        .filter(pl.col("left") <= 60)
        .group_by("activity_id")
        .agg(end_hr=pl.col("heart_rate").mean() / settings.HR_MAX)
    )


def is_max_effort(rpe: pl.Expr, end_hr: pl.Expr, duration_s: pl.Expr) -> pl.Expr:
    """RPE >= 9 with a finishing pulse that confirms it, or RPE 8 / no RPE with a high finishing pulse (up to 45 min)."""
    short = duration_s <= settings.SHORT_MAX_S
    return ((rpe >= 9) & (end_hr >= settings.END_HR_RPE9)) | (
        short
        & (
            ((rpe == 8) & (end_hr >= settings.END_HR_RPE8))
            | (rpe.is_null() & (end_hr >= settings.END_HR_NO_RPE))
        )
    )


def max_efforts(
    runs: pl.DataFrame, streams: pl.DataFrame, exclude_ids: list[int]
) -> pl.DataFrame:
    """Maximal efforts with their (snapped) distance and time. No race labels are used."""
    r = runs.filter(
        pl.col("usable"),
        pl.col("duration_s").is_between(settings.MAX_MIN_S, settings.MAX_MAX_S),
        ~pl.col("activity_id").is_in(exclude_ids),
    )
    r = r.join(
        end_pulse(
            streams.filter(pl.col("activity_id").is_in(r["activity_id"].implode()))
        ),
        on="activity_id",
    )
    r = r.filter(is_max_effort(pl.col("rpe"), pl.col("end_hr"), pl.col("duration_s")))
    dist = [
        snap_distance(x["distance_km"] * 1000, x["activity_type"] == "track_running")
        for x in r.iter_rows(named=True)
    ]
    return r.select(
        "activity_id",
        "date",
        y=pl.lit(None, pl.Float64),
        src=pl.lit("-"),
        kind=pl.lit("max"),
        dist_m=pl.Series(dist, dtype=pl.Float64),
        time_s=pl.col("duration_s").cast(pl.Float64),
    )
