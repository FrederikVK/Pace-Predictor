"""Training load: pulse-TSS per day from runs and other sports, and its 42-day average per week."""

import datetime as dt

import numpy as np
import polars as pl

from models.cs_kalman import settings


def run_pulse_tss(runs: pl.DataFrame) -> pl.DataFrame:
    """Pulse-TSS per run from average pulse: hours * IF^2 * 100, IF = (HR - rest)/(LTHR - rest)."""
    med = runs["avg_hr"].median()
    intensity = (
        (pl.col("avg_hr").fill_null(med) - settings.HR_REST)
        / (settings.LTHR - settings.HR_REST)
    ).clip(0, 1.5)
    return runs.select("date", tss=pl.col("duration_s") / 3600 * intensity**2 * 100)


def daily_load(runs: pl.DataFrame, daily: pl.DataFrame) -> pl.DataFrame:
    """Pulse-TSS per calendar day: runs plus other sports (``other_hrtss`` from daily_load)."""
    run_day = run_pulse_tss(runs).group_by("date").agg(pl.col("tss").sum())
    return (
        daily.select("date", "other_hrtss")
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


def weekly_fitness(load: pl.DataFrame, start: dt.date, n_weeks: int) -> np.ndarray:
    """42-day load averaged within each model week (week 0 starts at ``start``)."""
    f = ewm(load["load"].to_numpy().astype(float), settings.LOAD_TAU_D)
    w = (load["date"] - start).dt.total_days().to_numpy() // 7
    ok = (w >= 0) & (w < n_weeks)
    n = np.bincount(w[ok], minlength=n_weeks)
    return np.bincount(w[ok], f[ok], minlength=n_weeks) / np.maximum(n, 1)
