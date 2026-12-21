"""Running streams: cleaning, DEM altitude, 1 s resampling, smoothing, grade."""

import numpy as np
import polars as pl

from data import config, elevation, io, schemas

ALT_RANGE_M = (-100.0, 5000.0)
ALT_MAX_JUMP_M_PER_S = 3.0  # barometric glitches (e.g. -273 m) jump far more
ALT_MAX_FROM_MEDIAN_M = 300.0  # sustained glitches (e.g. 1,990 m on a flat run)
# Short spikes, also right after an already-removed point (where the jump check
# has nothing to compare with). Real climbs stay well within this over 30 s.
ALT_MAX_FROM_LOCAL_MEDIAN_M = 30.0


def clean_records(records: pl.LazyFrame, running_ids: list[int]) -> pl.LazyFrame:
    """Running records at original resolution, cleaned (no rows dropped except GPS junk).

    - speed above MAX_RUN_SPEED_KMH -> null (GPS error), interpolated later
    - altitude outside a plausible range, far from the run's median, or jumping
      implausibly -> null (never filled with 0, which created fake climbs)
    - cadence converted from FIT strides/min to steps/min
    """
    max_speed = config.MAX_RUN_SPEED_KMH / 3.6
    lo, hi = ALT_RANGE_M
    return (
        records.filter(pl.col("activity_id").is_in(running_ids))
        .sort("activity_id", "timestamp")
        .unique(["activity_id", "timestamp"], keep="first", maintain_order=True)
        .with_columns(
            speed=pl.when(pl.col("speed") <= max_speed).then(pl.col("speed")),
            cadence=pl.col("cadence") * 2,
            altitude=pl.when(pl.col("altitude").is_between(lo, hi)).then(
                pl.col("altitude")
            ),
        )
        .with_columns(
            altitude=pl.when(
                (
                    pl.col("altitude") - pl.col("altitude").median().over("activity_id")
                ).abs()
                <= ALT_MAX_FROM_MEDIAN_M
            ).then(pl.col("altitude"))
        )
        .with_columns(
            _dt=pl.col("timestamp").diff().dt.total_seconds().over("activity_id"),
            _dalt=pl.col("altitude").diff().abs().over("activity_id"),
        )
        .with_columns(
            altitude=pl.when(
                pl.col("_dalt").is_null()
                | (
                    pl.col("_dalt")
                    <= ALT_MAX_JUMP_M_PER_S * pl.col("_dt").clip(1, None)
                )
            ).then(pl.col("altitude"))
        )
        .with_columns(
            _med=pl.col("altitude")
            .rolling_median_by("timestamp", window_size="30s")
            .over("activity_id")
        )
        .with_columns(
            altitude=pl.when(
                pl.col("_med").is_null()
                | (
                    (pl.col("altitude") - pl.col("_med")).abs()
                    <= ALT_MAX_FROM_LOCAL_MEDIAN_M
                )
            ).then(pl.col("altitude"))
        )
        .drop("_dt", "_dalt", "_med")
    )


def add_dem_altitude(streams: pl.DataFrame) -> pl.DataFrame:
    """Add dem_altitude (DEM at each GPS position, bridge/spike-repaired)."""
    if not elevation.has_dem() or streams["lat"].is_null().all():
        return streams.with_columns(dem_altitude=pl.lit(None, pl.Float64))
    raw = elevation.sample_dem(streams["lat"].to_numpy(), streams["lon"].to_numpy())
    streams = streams.with_columns(dem_raw=pl.Series(raw))

    def repair(g: pl.DataFrame) -> pl.DataFrame:
        baro = elevation.smooth_by_distance(
            g["distance"].to_numpy(), g["altitude"].to_numpy(), 60
        )
        dem = elevation.repair_artifacts(
            g["distance"].to_numpy(), g["dem_raw"].to_numpy(), baro
        )
        return g.with_columns(dem_altitude=pl.Series(dem).fill_nan(None))

    return (
        streams.group_by("activity_id", maintain_order=True)
        .map_groups(repair)
        .drop("dem_raw")
    )


def resample_1s(streams: pl.LazyFrame) -> pl.LazyFrame:
    """Resample to a 1 s grid within segments (pauses > SEGMENT_GAP_S split them).

    Signals are interpolated by time within a segment only, never across a pause.
    """
    signals = ["distance", "speed", "heart_rate", "cadence", "altitude", "dem_altitude"]
    s = streams.sort("activity_id", "timestamp").with_columns(
        segment=(pl.col("timestamp").diff().dt.total_seconds() > config.SEGMENT_GAP_S)
        .fill_null(False)
        .cum_sum()
        .over("activity_id")
        .cast(pl.UInt32)
    )
    grid = (
        s.group_by("activity_id", "segment")
        .agg(start=pl.col("timestamp").min(), end=pl.col("timestamp").max())
        .with_columns(timestamp=pl.datetime_ranges("start", "end", "1s"))
        .explode("timestamp")
        .drop("start", "end")
    )
    return (
        grid.join(s.drop("segment"), on=["activity_id", "timestamp"], how="left")
        .sort("activity_id", "timestamp")
        .with_columns(
            [
                pl.col(c).interpolate_by("timestamp").over("activity_id", "segment")
                for c in signals
            ]
        )
        .with_columns(
            elapsed_s=(
                pl.col("timestamp") - pl.col("timestamp").min().over("activity_id")
            )
            .dt.total_seconds()
            .cast(pl.Int64),
            speed_30s=pl.col("speed")
            .rolling_mean_by("timestamp", window_size=config.SMOOTH_WINDOW)
            .over("activity_id", "segment"),
            heart_rate_30s=pl.col("heart_rate")
            .rolling_mean_by("timestamp", window_size=config.SMOOTH_WINDOW)
            .over("activity_id", "segment"),
        )
    )


def add_grade(streams_1s: pl.DataFrame, window_m: float = 40) -> pl.DataFrame:
    """Grade from dem_altitude over distance, and the Minetti GAP factor."""
    if streams_1s["dem_altitude"].is_null().all():
        return streams_1s.with_columns(
            grade=pl.lit(None, pl.Float64), gap_factor=pl.lit(1.0)
        )

    def per_activity(g: pl.DataFrame) -> pl.DataFrame:
        dem = g["dem_altitude"].to_numpy()
        if np.isnan(dem.astype(float)).all():
            grade = np.full(len(g), np.nan)
        else:
            d = g["distance"].to_numpy()
            grade = elevation.grade_by_distance(
                d, elevation.smooth_by_distance(d, dem, window_m), window_m
            )
        return g.with_columns(grade=pl.Series(grade, dtype=pl.Float64).fill_nan(None))

    out = streams_1s.group_by("activity_id", maintain_order=True).map_groups(
        per_activity
    )
    return out.with_columns(
        gap_factor=pl.when(pl.col("grade").is_not_null())
        .then(
            pl.col("grade").map_batches(
                lambda s: pl.Series(elevation.minetti_gap_factor(s.to_numpy()))
            )
        )
        .otherwise(1.0)
    )


def build_streams(records: pl.LazyFrame, running_ids: list[int]) -> pl.DataFrame:
    """Cleaned running records with dem_altitude, no GPS."""
    df = clean_records(records, running_ids).collect()
    df = add_dem_altitude(df)
    return schemas.conform(df, schemas.STREAMS)


def write_streams(streams: pl.DataFrame) -> None:
    """Write streams.parquet (public) with dem_altitude split off to a local file."""
    keys = ["activity_id", "timestamp"]
    io.write_parquet(streams.drop("dem_altitude"), config.STREAMS, sort_by=keys)
    io.write_parquet(
        streams.select(*keys, "dem_altitude"), config.STREAMS_DEM, sort_by=keys
    )


def read_streams() -> pl.DataFrame:
    """The streams as built; dem_altitude is null without the local DEM file."""
    streams = pl.read_parquet(config.STREAMS).drop("dem_altitude", strict=False)
    if config.STREAMS_DEM.exists():
        dem = pl.read_parquet(config.STREAMS_DEM)
        streams = streams.join(
            dem, on=["activity_id", "timestamp"], how="left", validate="1:1"
        )
    else:
        config.logger.warning(
            "No streams_dem.parquet: speeds and load are not grade-adjusted"
        )
        streams = streams.with_columns(dem_altitude=pl.lit(None, pl.Float64))
    return schemas.conform(streams, schemas.STREAMS)


def build_streams_1s(streams: pl.DataFrame) -> pl.DataFrame:
    df = resample_1s(streams.lazy()).collect()
    df = add_grade(df)
    return schemas.conform(df, schemas.STREAMS_1S)
