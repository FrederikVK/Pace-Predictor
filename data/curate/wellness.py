"""Daily wellness and Garmin's race predictions from raw/wellness/ JSON.

Every wellness value is keyed to the morning it is known (`date`): a run on day
d joins the row for d, which holds the previous day's resting HR, stress and
steps, plus this morning's body battery and last night's sleep.
"""

import json
from pathlib import Path

import polars as pl

from data import config, io, schemas

logger = config.logger


def _load(endpoint: str) -> list[tuple[str, object]]:
    d = config.RAW_WELLNESS_DIR / endpoint
    if not d.exists():
        return []
    return [(p.stem, json.loads(p.read_text())) for p in sorted(Path(d).glob("*.json"))]


def parse_stats(items) -> pl.DataFrame:
    rows = []
    for name, s in items:
        if not isinstance(s, dict) or not s:
            continue
        rows.append(
            {
                "calendar_date": s.get("calendarDate") or name,
                "resting_hr": s.get("restingHeartRate"),
                "min_hr": s.get("minHeartRate"),
                "body_battery_wake": s.get("bodyBatteryAtWakeTime"),
                "body_battery_lowest": s.get("bodyBatteryLowestValue"),
                "sleep_s": s.get("sleepingSeconds"),
                "stress_avg": s.get("averageStressLevel"),
                "steps": s.get("totalSteps"),
            }
        )
    schema = {"calendar_date": pl.String} | {
        k: pl.Float64
        for k in [
            "resting_hr",
            "min_hr",
            "body_battery_wake",
            "body_battery_lowest",
            "sleep_s",
            "stress_avg",
            "steps",
        ]
    }
    df = pl.DataFrame(rows, schema=schema)
    lo, hi = config.RESTING_HR_VALID_BPM
    hr_ok = pl.col("resting_hr").is_between(lo, hi) & (
        pl.col("resting_hr") - pl.col("min_hr") <= config.RESTING_HR_MAX_ABOVE_MIN_BPM
    )
    hr_based = ["resting_hr", "stress_avg", "body_battery_wake", "body_battery_lowest"]
    df = df.with_columns(
        date=pl.col("calendar_date").str.to_date(),
        # stress -1/-2 are Garmin's "not enough data" codes
        stress_avg=pl.when(pl.col("stress_avg") >= 0).then("stress_avg"),
        hr_valid=hr_ok.fill_null(False),
    )
    # Wrist HR was off outside runs: HR-derived values come from the runs alone
    df = df.with_columns(pl.when("hr_valid").then(pl.col(c)).alias(c) for c in hr_based)
    return df.drop("calendar_date", "min_hr").sort("date")


def resting_hr_7d() -> pl.Expr:
    """Mean of the valid resting HRs in the 7 days ending on each date."""
    return (
        pl.col("resting_hr")
        .rolling_mean_by(
            "date", window_size="7d", min_samples=config.RESTING_HR_7D_MIN_DAYS
        )
        .alias("resting_hr_7d")
    )


def parse_vo2max(items) -> pl.DataFrame:
    rows = []
    for _, data in items:
        for entry in data if isinstance(data, list) else [data]:
            g = (entry or {}).get("generic") or {}
            if g.get("vo2MaxPreciseValue") is not None:
                rows.append(
                    {
                        "date": g["calendarDate"],
                        "vo2max": float(g["vo2MaxPreciseValue"]),
                    }
                )
    df = pl.DataFrame(rows, schema={"date": pl.String, "vo2max": pl.Float64})
    return (
        df.with_columns(pl.col("date").str.to_date())
        .unique("date", keep="last")
        .sort("date")
    )


def parse_race_predictions(items) -> pl.DataFrame:
    rows = []
    for _, data in items:  # files in name order: later files win for the same day
        for p in data if isinstance(data, list) else [data]:
            if p and p.get("calendarDate"):
                rows.append(
                    {
                        "date": p["calendarDate"],
                        "time_5k_s": p.get("time5K"),
                        "time_10k_s": p.get("time10K"),
                        "time_half_s": p.get("timeHalfMarathon"),
                        "time_full_s": p.get("timeMarathon"),
                    }
                )
    schema = {"date": pl.String} | {
        k: pl.Float64 for k in ["time_5k_s", "time_10k_s", "time_half_s", "time_full_s"]
    }
    df = pl.DataFrame(rows, schema=schema)
    return df.with_columns(pl.col("date").str.to_date(), source=pl.lit("api")).unique(
        "date", keep="last"
    )


def daily_wellness(stats: pl.DataFrame, vo2max: pl.DataFrame) -> pl.DataFrame:
    if stats.height == 0:
        return pl.DataFrame(schema=schemas.DAILY_WELLNESS)
    stats = stats.sort("date").with_columns(resting_hr_7d())
    prev = stats.select(
        date=pl.col("date") + pl.duration(days=1),
        resting_hr_prev_day="resting_hr",
        resting_hr_7d_prev_day="resting_hr_7d",
        body_battery_lowest_prev_day="body_battery_lowest",
        stress_avg_prev_day="stress_avg",
        steps_prev_day="steps",
    )
    today = stats.select("date", "body_battery_wake", "sleep_s")
    days = pl.DataFrame(
        {
            "date": pl.date_range(
                stats["date"].min(), stats["date"].max(), "1d", eager=True
            )
        }
    )
    df = (
        days.join(today, on="date", how="left")
        .join(prev, on="date", how="left")
        .sort("date")
    )
    if vo2max.height:
        df = df.join_asof(vo2max.sort("date"), on="date", strategy="backward")
    else:
        df = df.with_columns(vo2max=pl.lit(None, pl.Float64))
    return schemas.conform(df, schemas.DAILY_WELLNESS)


def garmin_predictions(api: pl.DataFrame, manual: pl.DataFrame) -> pl.DataFrame:
    """API daily values, plus manual month-end values for days the API lacks."""
    manual = manual.join(api.select("date"), on="date", how="anti")
    return schemas.conform(
        pl.concat([api, manual], how="diagonal_relaxed"), schemas.GARMIN_PREDICTIONS
    ).sort("date")


def build() -> tuple[pl.DataFrame, pl.DataFrame]:
    stats = parse_stats(_load("stats"))
    if stats.height:
        io.write_parquet(
            stats, config.STAGING_WELLNESS_DIR / "stats.parquet", sort_by=["date"]
        )
    wellness = daily_wellness(stats, parse_vo2max(_load("max_metrics")))
    preds = garmin_predictions(
        parse_race_predictions(_load("race_predictions")),
        io.read_garmin_predictions_csv(),
    )
    return wellness, preds
