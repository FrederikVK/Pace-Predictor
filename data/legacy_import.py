"""Bridge for activities that exist only in the old processed/ files.

Until every activity has been re-downloaded into raw/, staging is filled from
data/local_db/processed/ for the rest. Those activities have no GPS positions
and no sensor info (hr_source "unknown"). Delete this module and processed/
once the raw backfill is complete.
"""

import polars as pl

from data import config, io, schemas

logger = config.logger


def _available() -> bool:
    return (
        config.LEGACY_PROCESSED_META.exists()
        and config.LEGACY_PROCESSED_RECORDS.exists()
    )


def stage_legacy_records(exclude_ids: set[int]) -> int:
    """Write staging/records/<id>.parquet for legacy activities not yet staged."""
    if not _available():
        return 0
    config.STAGING_RECORDS_DIR.mkdir(parents=True, exist_ok=True)
    records = (
        pl.scan_parquet(config.LEGACY_PROCESSED_RECORDS)
        .with_columns(pl.col("activity_id").cast(pl.Int64))
        .filter(~pl.col("activity_id").is_in(list(exclude_ids)))
        .with_columns(
            pl.col("timestamp").cast(schemas.DT),
            lat=pl.lit(None, pl.Float64),
            lon=pl.lit(None, pl.Float64),
        )
        .collect()
    )
    written = 0
    for (activity_id,), part in records.partition_by(
        "activity_id", as_dict=True
    ).items():
        out = config.STAGING_RECORDS_DIR / f"{activity_id}.parquet"
        if out.exists():
            continue
        io.write_parquet(part, out, schemas.RECORDS, sort_by=["timestamp"])
        written += 1
    if written:
        logger.info(
            f"Staging: imported {written} activities from legacy processed/ data"
        )
    return written


def legacy_activities(exclude_ids: set[int]) -> pl.DataFrame:
    if not _available():
        return pl.DataFrame(schema=schemas.ACTIVITIES)
    meta = (
        pl.read_parquet(config.LEGACY_PROCESSED_META)
        .with_columns(pl.col("activity_id").cast(pl.Int64))
        .filter(~pl.col("activity_id").is_in(list(exclude_ids)))
        .unique("activity_id", keep="last")
    )
    df = meta.select(
        "activity_id",
        activity_name=pl.col("activityName"),
        activity_type=pl.col("activityType.typeKey"),
        start_time_gmt=pl.col("startTimeGMT").str.to_datetime(
            config.DATE_FORMAT, strict=False
        ),
        start_time_local=pl.col("startTimeLocal").str.to_datetime(
            config.DATE_FORMAT, strict=False
        ),
        distance_m=pl.col("distance"),
        duration_s=pl.col("duration"),
        avg_speed=pl.col("averageSpeed"),
        max_speed=pl.col("maxSpeed"),
        avg_hr=pl.col("averageHR"),
        max_hr=pl.col("maxHR"),
        elevation_gain=pl.col("elevationGain"),
        elevation_loss=pl.col("elevationLoss"),
        hr_source=pl.lit("unknown"),
        hr_sensors=pl.lit(""),
        source=pl.lit("legacy"),
    )
    return schemas.conform(df, schemas.ACTIVITIES)
