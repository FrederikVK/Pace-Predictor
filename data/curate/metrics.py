"""Per-run load metrics (rTSS, IF, EF, VI) and daily training load (CTL/ATL/FORM).

Fixes relative to the old pipeline (plans/data-prep-polars.md, "Load metrics"):
- normalized speed uses a single 30 s rolling mean of the raw 1 s speed
  (it was smoothed twice), grade-adjusted where a DEM exists
- threshold speed comes from manual/threshold.csv, dated, not a constant
- CTL/ATL are seeded with the mean daily load of the first 42 days, not 0
- the EF trend is an EWM over run days only, starting from the first value
- other sports add hrTSS to a separate total load (CTL_all/ATL_all)
- distance is the raw cumulative distance, not the smoothed one
"""

import datetime as dt

import numpy as np
import polars as pl

from data import config, schemas

CTL_DAYS, ATL_DAYS = 42, 7
SEED_DAYS = CTL_DAYS
BURN_IN_DAYS = 90
VOLUME_DAYS = 31


def training_load(daily: np.ndarray, tc: float, seed: float) -> np.ndarray:
    """TrainingPeaks-style EWM: today = yesterday + (load - yesterday) / tc."""
    out = np.empty(len(daily))
    level = seed
    for i, x in enumerate(daily):
        level += (x - level) / tc
        out[i] = level
    return out


def _threshold_kmh_by_date(dates: pl.Series, thresholds: pl.DataFrame) -> pl.Series:
    """Threshold in effect on each date (the latest row on or before it).

    Dates before the first row use the first row; without a file, config.FTP.
    """
    if thresholds.height == 0:
        return pl.Series([config.FTP * 3.6] * len(dates), dtype=pl.Float64)
    lookup = pl.DataFrame({"date": dates}).with_row_index("_i").sort("date")
    joined = lookup.join_asof(
        thresholds.select("date", "threshold_kmh").sort("date"),
        on="date",
        strategy="backward",
    )
    joined = joined.with_columns(
        pl.col("threshold_kmh").fill_null(thresholds["threshold_kmh"][0])
    )
    return joined.sort("_i")["threshold_kmh"]


def run_metrics(
    streams_1s: pl.DataFrame, runs: pl.DataFrame, thresholds: pl.DataFrame
) -> pl.DataFrame:
    usable = runs.filter("usable").select(
        "activity_id", "date", "start_time_gmt", "hr_source", "rpe", "session_id"
    )
    per_run = (
        streams_1s.lazy()
        .join(usable.lazy().select("activity_id"), on="activity_id", how="semi")
        .sort("activity_id", "timestamp")
        .with_columns(gap_speed=pl.col("speed") * pl.col("gap_factor"))
        .with_columns(
            gap_30s=pl.col("gap_speed")
            .rolling_mean_by("timestamp", window_size="30s")
            .over("activity_id", "segment")
        )
        .group_by("activity_id")
        .agg(
            duration_seconds=pl.len().cast(pl.Int64),
            distance=pl.col("distance").max(),
            avg_speed=pl.col("speed").mean(),
            avg_heart_rate=pl.col("heart_rate").mean(),
            normalized_speed=(pl.col("gap_30s") ** 4).mean() ** 0.25,
            grade_adjusted=pl.col("grade").is_not_null().any(),
        )
        .collect()
    )
    df = usable.join(per_run, on="activity_id", how="inner").sort("start_time_gmt")
    threshold = _threshold_kmh_by_date(df["date"], thresholds) / 3.6
    df = (
        df.with_columns(threshold_speed=threshold)
        .with_columns(
            timestamp=pl.col("start_time_gmt"),
            distance_km=pl.col("distance") / 1000,
            avg_speed_km_pr_hour=pl.col("avg_speed") * 3.6,
            IF=pl.col("normalized_speed") / pl.col("threshold_speed"),
        )
        .with_columns(
            rTSS=pl.col("duration_seconds") * pl.col("IF") ** 2 * 100 / 3600,
            EF=pl.col("normalized_speed") / pl.col("avg_heart_rate"),
            VI=pl.col("normalized_speed") / pl.col("avg_speed"),
        )
    )
    return df


def add_session_roles(m: pl.DataFrame) -> pl.DataFrame:
    """Role of each run in its session, and rTSS of earlier runs the same day.

    main: IF within SESSION_MAIN_IF_GAP of the reference, the most intense run
    with rTSS >= SESSION_MAIN_SHARE x the session's highest (so a substantial run
    is always main, and short hard reps are too). Other runs before the first
    main part are warm-ups, after the last one cool-downs, in between recovery.
    A single-run session is main.
    """
    candidate = pl.col("rTSS") >= config.SESSION_MAIN_SHARE * pl.col("rTSS").max().over(
        "session_id"
    )
    ref_if = pl.col("IF").filter(candidate).max().over("session_id")
    is_main = pl.col("IF") >= ref_if - config.SESSION_MAIN_IF_GAP
    first_main = pl.col("timestamp").filter(is_main).min().over("session_id")
    last_main = pl.col("timestamp").filter(is_main).max().over("session_id")
    return m.sort("timestamp").with_columns(
        role=pl.when(is_main)
        .then(pl.lit("main"))
        .when(pl.col("timestamp") < first_main)
        .then(pl.lit("warmup"))
        .when(pl.col("timestamp") > last_main)
        .then(pl.lit("cooldown"))
        .otherwise(pl.lit("recovery")),
        load_today_before=pl.col("rTSS").cum_sum().over("date") - pl.col("rTSS"),
    )


def other_sports_hrtss(
    activities: pl.DataFrame, resting_hr: pl.DataFrame | None = None
) -> pl.DataFrame:
    """hrTSS per non-running activity with HR: hours x IF^2 x 100, where
    IF = (avg HR - resting HR) / (LTHR - resting HR) (heart-rate reserve)."""
    other = activities.filter(
        ~pl.col("activity_type").is_in(config.RUNNING_TYPES)
        & pl.col("avg_hr").is_not_null()
        & (pl.col("duration_s") > 0)
    ).with_columns(date=pl.col("start_time_local").dt.date())
    if resting_hr is not None and resting_hr.height:
        other = other.join(
            resting_hr.select("date", rhr="resting_hr_prev_day"), on="date", how="left"
        )
        other = other.with_columns(pl.col("rhr").fill_null(config.RESTING_HR))
    else:
        other = other.with_columns(rhr=pl.lit(float(config.RESTING_HR)))
    if_hr = ((pl.col("avg_hr") - pl.col("rhr")) / (config.LTHR - pl.col("rhr"))).clip(
        0, 1.5
    )
    return other.select(
        "date",
        "activity_id",
        "activity_type",
        hrTSS=pl.col("duration_s") / 3600 * if_hr**2 * 100,
    )


def daily_load(
    metrics: pl.DataFrame, other: pl.DataFrame, end: dt.date | None = None
) -> pl.DataFrame:
    start = metrics["date"].min()
    end = end or max(
        metrics["date"].max(), other["date"].max() if other.height else start
    )
    days = pl.DataFrame({"date": pl.date_range(start, end, "1d", eager=True)})
    runs_by_day = metrics.group_by("date").agg(
        run_rtss=pl.col("rTSS").sum(),
        run_km=pl.col("distance_km").sum(),
        EF=pl.col("EF").max(),
    )
    other_by_day = other.group_by("date").agg(other_hrtss=pl.col("hrTSS").sum())
    d = (
        days.join(runs_by_day, on="date", how="left")
        .join(other_by_day, on="date", how="left")
        .sort("date")
        .with_columns(pl.col("run_rtss", "run_km", "other_hrtss").fill_null(0.0))
    )
    run = d["run_rtss"].to_numpy()
    total = run + d["other_hrtss"].to_numpy()
    n = min(SEED_DAYS, len(d))
    ctl = training_load(run, CTL_DAYS, run[:n].mean())
    atl = training_load(run, ATL_DAYS, run[:n].mean())
    ctl_all = training_load(total, CTL_DAYS, total[:n].mean())
    atl_all = training_load(total, ATL_DAYS, total[:n].mean())
    ef_tl = (
        d["EF"]
        .ewm_mean(alpha=1 / ATL_DAYS, adjust=False, ignore_nulls=True)
        .forward_fill()
        # ewm_mean on a series with nulls keeps nulls on non-run days; carry the last value
    )
    return d.with_columns(
        CTL=pl.Series(ctl),
        ATL=pl.Series(atl),
        CTL_all=pl.Series(ctl_all),
        ATL_all=pl.Series(atl_all),
        EF_tl=ef_tl,
        Volume=pl.col("run_km").rolling_sum(VOLUME_DAYS, min_samples=1) / VOLUME_DAYS,
        burn_in=pl.col("date") < start + dt.timedelta(days=BURN_IN_DAYS),
    ).with_columns(
        # TrainingPeaks TSB: yesterday's CTL - ATL
        FORM=(pl.col("CTL") - pl.col("ATL")).shift(1),
        FORM_all=(pl.col("CTL_all") - pl.col("ATL_all")).shift(1),
    )


def add_morning_load(metrics: pl.DataFrame, load: pl.DataFrame) -> pl.DataFrame:
    """Training history as known on the morning of each run (no same-day leakage)."""
    prev = load.select(
        date=pl.col("date") + pl.duration(days=1),
        CTL=pl.col("CTL"),
        ATL=pl.col("ATL"),
        Volume=pl.col("Volume"),
        EF_tl=pl.col("EF_tl"),
        CTL_all=pl.col("CTL_all"),
        ATL_all=pl.col("ATL_all"),
    )
    # FORM is already yesterday's CTL - ATL; burn_in is a property of the day
    form = load.select("date", "FORM", "burn_in")
    return metrics.join(prev, on="date", how="left", maintain_order="left").join(
        form, on="date", how="left", maintain_order="left"
    )


def build(
    streams_1s, runs, activities, thresholds, resting_hr=None
) -> tuple[pl.DataFrame, pl.DataFrame]:
    m = add_session_roles(run_metrics(streams_1s, runs, thresholds))
    load = daily_load(m, other_sports_hrtss(activities, resting_hr))
    m = add_morning_load(m, load)
    return (
        schemas.conform(m, schemas.RUN_METRICS).sort("timestamp"),
        schemas.conform(load, schemas.DAILY_LOAD),
    )
