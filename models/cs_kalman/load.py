"""Training load: pulse-TSS per day from runs and other sports, and its 42-day average per week."""

import datetime as dt

import numpy as np
import polars as pl

from models.cs_kalman import settings


def load_runs(runs: pl.DataFrame) -> pl.DataFrame:
    """Runs that count towards load: usable ones, plus any other run with a pulse.

    A run flagged for GPS trouble or as too short still loaded the body; without a pulse
    there is no way to tell how much, so those are left out.
    """
    return runs.filter(pl.col("usable") | pl.col("avg_hr").is_not_null())


def resting_hr(wellness: pl.DataFrame | None) -> pl.DataFrame:
    """Resting HR per date: the previous day's value, as other sports use it in daily_load."""
    if wellness is None or not wellness.height:
        return pl.DataFrame(schema={"date": pl.Date, "rhr": pl.Float64})
    return wellness.select("date", rhr="resting_hr_prev_day").drop_nulls()


def run_pulse_tss(
    runs: pl.DataFrame, streams: pl.DataFrame, rest: pl.DataFrame
) -> pl.DataFrame:
    """Pulse-TSS per run: hours * mean(IF^2) * 100, IF = (HR - rest) / (LTHR - rest).

    The mean of IF^2 is time-weighted over the samples with a pulse, so hard parts count
    more than in IF^2 of the average pulse. Resting HR is that day's (``rest``), else
    HR_REST. A run with no pulse samples uses its average pulse, or the median one.
    """
    med = runs["avg_hr"].median()
    r = runs.select("activity_id", "date", "duration_s", "avg_hr").join(
        rest, on="date", how="left"
    )
    r = r.with_columns(pl.col("rhr").fill_null(settings.HR_REST))

    def intensity(hr: pl.Expr) -> pl.Expr:
        return ((hr - pl.col("rhr")) / (settings.LTHR - pl.col("rhr"))).clip(0, 1.5)

    samples = (
        streams.filter(pl.col("activity_id").is_in(r["activity_id"].implode()))
        .sort("activity_id", "timestamp")
        .with_columns(
            dt=pl.col("timestamp")
            .diff()
            .dt.total_seconds()
            .over("activity_id")
            .clip(0, settings.MAX_SAMPLE_GAP_S)
            .fill_null(0)
        )
        .filter(pl.col("heart_rate").is_not_null())
        .join(r.select("activity_id", "rhr"), on="activity_id")
        .group_by("activity_id")
        .agg(
            if2=(intensity(pl.col("heart_rate")) ** 2 * pl.col("dt")).sum()
            / pl.col("dt").sum()
        )
        .filter(pl.col("if2").is_finite())
    )
    return (
        r.join(samples, on="activity_id", how="left")
        .with_columns(
            if2=pl.col("if2").fill_null(intensity(pl.col("avg_hr").fill_null(med)) ** 2)
        )
        .select("date", tss=pl.col("duration_s") / 3600 * pl.col("if2") * 100)
    )


def daily_load(
    runs: pl.DataFrame,
    streams: pl.DataFrame,
    rest: pl.DataFrame,
    daily: pl.DataFrame,
) -> pl.DataFrame:
    """Pulse-TSS per calendar day: runs plus other sports (``other_hrtss`` from daily_load).

    Every day from the first to the last of either table is present (the EWM steps one day
    per row), so runs outside daily_load's dates still count.
    """
    run_day = (
        run_pulse_tss(runs, streams, rest).group_by("date").agg(pl.col("tss").sum())
    )
    first = min(daily["date"].min(), run_day["date"].min())
    last = max(daily["date"].max(), run_day["date"].max())
    days = pl.DataFrame({"date": pl.date_range(first, last, "1d", eager=True)})
    return (
        days.join(daily.select("date", "other_hrtss"), on="date", how="left")
        .join(run_day, on="date", how="left")
        .fill_null(0.0)
        .sort("date")
        .select("date", load=pl.col("tss") + pl.col("other_hrtss"))
    )


def ewm(x: np.ndarray, tau: float) -> np.ndarray:
    """Exponential average with time constant tau (days), started at the mean of the first 42 days."""
    out = np.empty(len(x))
    level = float(np.mean(x[:42])) if len(x) else 0.0
    for i, v in enumerate(x):
        level += (v - level) / tau
        out[i] = level
    return out


def daily_fitness(load: pl.DataFrame) -> pl.DataFrame:
    """42-day load at the end of each calendar day."""
    return load.select(
        "date",
        fitness=pl.Series(
            ewm(load["load"].to_numpy().astype(float), settings.LOAD_TAU_D)
        ),
    )


def weekly_fitness(fitness: pl.DataFrame, start: dt.date, n_weeks: int) -> np.ndarray:
    """42-day load averaged within each model week (week 0 starts at ``start``)."""
    f = fitness["fitness"].to_numpy()
    w = (fitness["date"] - start).dt.total_days().to_numpy() // 7
    ok = (w >= 0) & (w < n_weeks)
    n = np.bincount(w[ok], minlength=n_weeks)
    return np.bincount(w[ok], f[ok], minlength=n_weeks) / np.maximum(n, 1)


def fitness_on(fitness: pl.DataFrame, day: dt.date) -> float:
    """42-day load at the end of the last day up to and including ``day``."""
    return float(fitness.filter(pl.col("date") <= day)["fitness"][-1])
