"""Race results (manual labels joined with run data)."""

import polars as pl

from data import schemas

# A watch distance more than this much longer than the race means GPS over-measured
# (e.g. Berlin: 42.70 km for 42.195 km); the activity duration is then the race time.
GPS_OVERMEASURE = 1.01


def race_results(labels: pl.DataFrame, runs: pl.DataFrame) -> pl.DataFrame:
    df = labels.join(
        runs.select(
            "activity_id",
            "date",
            "distance_km",
            "duration_s",
            "avg_speed_kmh",
            "avg_hr",
            "hr_source",
        ),
        on="activity_id",
        how="left",
    ).with_columns(
        race_time_s=pl.when(
            pl.col("distance_km") > pl.col("race_distance_km") * GPS_OVERMEASURE
        )
        .then(pl.col("duration_s"))
        .otherwise(
            pl.col("duration_s") * pl.col("race_distance_km") / pl.col("distance_km")
        )
    )
    return schemas.conform(df, schemas.RACE_RESULTS).sort("date")
