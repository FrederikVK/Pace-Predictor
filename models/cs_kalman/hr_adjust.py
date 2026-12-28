"""Pulse correction: what the pulse would have been at the same speed on a standard day.

Standard day: 10 degC, 20 min into the run, easy running before, average fatigue (ATL), chest strap.
The corrections are fitted on steady segments with the pulse line of each 28-day block,
v_GAP = beta_block * ((HR - X @ gamma) / HRmax - alpha), so the block absorbs changes in form.
CTL is left out on purpose: its effect on the pulse is the change in form we want to measure.
"""

import datetime as dt

import numpy as np
import polars as pl
from scipy.optimize import minimize

from data.elevation import minetti_gap_factor
from models.cs_kalman import settings

COVARIATES = ("heat", "cold", "duration", "prior_10min", "hard_before", "atl", "wrist")


def segment_context(segments: pl.DataFrame, streams: pl.DataFrame) -> pl.DataFrame:
    """Add mean pulse fraction in the 10 min before each segment, and hard minutes before it."""
    by_run = {k[0]: g for k, g in segments.with_row_index("i").group_by("activity_id")}
    n = segments.height
    prior, hard = np.full(n, np.nan), np.full(n, np.nan)
    st = streams.filter(pl.col("activity_id").is_in(list(by_run))).sort(
        "activity_id", "timestamp"
    )
    for k, g in st.group_by("activity_id"):
        t = (
            (g["timestamp"] - g["timestamp"][0])
            .dt.total_seconds()
            .to_numpy()
            .astype(float)
        )
        h = g["heart_rate"].to_numpy().astype(float) / settings.HR_MAX
        dt_s = np.clip(np.diff(t, prepend=t[0]), 0, 10)  # samples come every 1-6 s
        hard_cum = np.cumsum(dt_s * np.nan_to_num(h >= settings.HARD_HR)) / 60
        seg = by_run[k[0]]
        for i, s0 in zip(
            seg["i"].to_numpy(), seg["start_offset_s"].to_numpy(), strict=True
        ):
            m = (t >= s0 - 600) & (t < s0) & np.isfinite(h)
            if dt_s[m].sum() > 60:
                prior[i] = np.average(h[m], weights=np.maximum(dt_s[m], 1e-9))
            j = np.searchsorted(t, s0) - 1
            hard[i] = hard_cum[j] if j >= 0 else 0.0
    return segments.with_columns(
        prior_10min_frac=pl.Series(prior), hard_before_min=pl.Series(hard)
    )


def segment_table(
    segments: pl.DataFrame,
    runs: pl.DataFrame,
    metrics: pl.DataFrame,
    streams: pl.DataFrame,
) -> pl.DataFrame:
    """Steady segments with GAP speed, the raw inputs to the covariates, and run weight."""
    d = (
        segments.join(
            runs.select("activity_id", "temp_c", "hr_cadence_lock", "usable"),
            on="activity_id",
        )
        .join(metrics.select("activity_id", "ATL_all"), on="activity_id")
        .filter(
            pl.col("usable"),
            pl.col("hr_cadence_lock").fill_null(0) <= settings.CADENCE_LOCK_MAX,
            (pl.col("heart_rate") / settings.HR_MAX).is_between(
                settings.HR_LOW, settings.HR_HIGH
            ),
            pl.col("temp_c").is_not_null(),
            pl.col("ATL_all").is_not_null(),
        )
        .sort("activity_id", "start_offset_s")
    )
    d = segment_context(d, streams).filter(pl.col("prior_10min_frac").is_not_nan())
    gap = (
        d["speed_kmh"].to_numpy()
        / 3.6
        * minetti_gap_factor(d["grade"].fill_null(0).to_numpy())
    )
    return d.with_columns(
        gap_ms=pl.Series(gap), w=1 / pl.len().over("activity_id").sqrt()
    )


def reference(d: pl.DataFrame) -> dict:
    """Centre values for the covariates, taken from the segments the fit sees."""
    return {
        "prior_med": float(np.median(d["prior_10min_frac"].to_numpy())),
        "atl_mean": float(d["ATL_all"].mean()),
    }


def add_covariates(d: pl.DataFrame, ref: dict) -> pl.DataFrame:
    """The covariates in COVARIATES, scaled so one unit is a natural step."""
    return d.with_columns(
        heat=(pl.col("temp_c") - 18).clip(lower_bound=0),
        cold=(-pl.col("temp_c")).clip(lower_bound=0),
        duration=((pl.col("start_offset_s") + pl.col("duration_s") / 2) / 60 - 20) / 10,
        prior_10min=(pl.col("prior_10min_frac") - ref["prior_med"]) / 0.05,
        hard_before=pl.col("hard_before_min") / 10,
        atl=(pl.col("ATL_all") - ref["atl_mean"]) / 10,
        wrist=(pl.col("hr_source") == "wrist").cast(pl.Float64),
    )


def with_blocks(d: pl.DataFrame) -> pl.DataFrame:
    """28-day blocks counted from the first segment; blocks with under 15 segments are dropped."""
    start = d["date"].min()
    return (
        d.with_columns(
            block=(pl.col("date") - start).dt.total_days() // settings.BLOCK_DAYS
        )
        .filter(pl.len().over("block") >= 15)
        .with_columns(block=pl.col("block").rank("dense").cast(pl.Int64) - 1)
    )


def fit_corrections(segments: pl.DataFrame, cutoff: dt.date | None = None) -> dict:
    """Fit alpha and the corrections gamma (bpm per unit of each covariate).

    Only segments dated before ``cutoff`` are used, centre values included, so a backtest
    origin never sees the pulse of later runs.
    """
    train = segments if cutoff is None else segments.filter(pl.col("date") < cutoff)
    ref = reference(train)
    d = with_blocks(add_covariates(train, ref))
    hr, v, w = d["heart_rate"].to_numpy(), d["gap_ms"].to_numpy(), d["w"].to_numpy()
    x = d.select(COVARIATES).to_numpy()
    b = d["block"].to_numpy()
    nb = int(b.max()) + 1
    sw = np.maximum(np.bincount(b, w, nb), 1e-12)

    def sse(p):
        frac = (hr - x @ p[1:]) / settings.HR_MAX - p[0]
        if (frac <= 0.01).any():
            return 1e12
        r = np.log(v) - np.log(frac)
        e = r - (np.bincount(b, w * r, nb) / sw)[b]
        return float(np.sum(w * e**2))

    o = minimize(
        sse,
        np.r_[0.17, np.zeros(x.shape[1])],
        method="Powell",
        options={"xtol": 1e-6, "ftol": 1e-12, "maxiter": 20000},
    )
    return {
        "alpha": float(o.x[0]),
        "gamma": dict(zip(COVARIATES, o.x[1:].tolist(), strict=True)),
        "ref": ref,
    }


def adjusted_hr(d: pl.DataFrame, fit: dict) -> pl.Series:
    """Pulse corrected to the standard day."""
    g = np.array([fit["gamma"][c] for c in COVARIATES])
    x = add_covariates(d, fit["ref"]).select(COVARIATES).to_numpy()
    return pl.Series("hr_adj", d["heart_rate"].to_numpy() - x @ g)
