"""Fit the CS Kalman model and produce its outputs."""

import datetime as dt
import math
from dataclasses import dataclass

import numpy as np
import polars as pl
from scipy.optimize import minimize

from data import config as data_config
from models.cs_kalman import curve, hr_adjust, kalman, load, observations, settings

PARAMS = (
    "a",
    "b",
    "k0",
    "kw",
    "kt",
    "log_sd_pulse",
    "log_sd_form",
    "logit_rho",
    "log_d_prime",
    "log_fatigue",
    "logit_outlier",
)
START = {
    "a": math.log(1000 / 230),
    "b": 0.035,
    "k0": 0.43,
    "kw": 0.02,
    "kt": -0.025,
    "log_sd_pulse": math.log(0.04),
    "log_sd_form": math.log(0.012),
    "logit_rho": 1.3,
    "log_d_prime": math.log(210),
    "log_fatigue": math.log(0.35),
    "logit_outlier": -3.0,
}


@dataclass
class Inputs:
    obs: pl.DataFrame  # sorted by date: kind, y (pulse), src, dist_m, time_s
    start: dt.date  # monday-free: week 0 starts on the first reading's date
    n_weeks: int
    fitness: np.ndarray  # 42-day pulse-TSS per week
    pulse_fit: dict  # alpha and gamma from hr_adjust

    def __post_init__(self):
        o = self.obs
        days = (o["date"] - self.start).dt.total_days().to_numpy()
        self.week = days // 7
        self.is_max = (o["kind"] == "max").to_numpy()
        self.y = o["y"].fill_null(0.0).to_numpy()
        self.wrist = (o["src"] == "wrist").to_numpy().astype(float)
        self.years = (days - 365) / 365.0
        self.dist = o["dist_m"].fill_null(1.0).to_numpy()
        self.time = o["time_s"].fill_null(1.0).to_numpy()
        self.load_z = (self.fitness - settings.LOAD_CENTER) / settings.LOAD_SCALE


def build_inputs() -> Inputs:
    """Read the curated tables and build everything the model needs."""
    runs = pl.read_parquet(data_config.RUNS)
    streams = pl.read_parquet(
        data_config.STREAMS, columns=["activity_id", "timestamp", "heart_rate"]
    )
    segments = pl.read_parquet(data_config.STEADY_SEGMENTS)
    metrics = pl.read_parquet(data_config.RUN_METRICS)
    daily = pl.read_parquet(data_config.DAILY_LOAD)
    exclude = (
        pl.read_parquet(data_config.RACE_RESULTS)
        .filter(pl.col("label") == "exclude")["activity_id"]
        .to_list()
    )  # data-quality flag only

    seg = hr_adjust.segment_table(segments, runs, metrics, streams)
    fit = hr_adjust.fit_corrections(seg)
    pulse = observations.pulse_readings(
        seg, hr_adjust.adjusted_hr(seg, fit), fit["alpha"]
    )
    best = observations.max_efforts(runs, streams, exclude)
    cols = ["activity_id", "date", "kind", "y", "src", "dist_m", "time_s"]
    obs = pl.concat([pulse.select(cols), best.select(cols)]).sort("date", "kind")
    start = obs["date"].min()
    n_weeks = int((obs["date"].max() - start).days // 7) + 1
    fitness = load.weekly_fitness(
        load.daily_load(runs.filter(pl.col("usable")), daily), start, n_weeks
    )
    return Inputs(obs=obs, start=start, n_weeks=n_weeks, fitness=fitness, pulse_fit=fit)


def unpack(theta: np.ndarray) -> dict:
    p = dict(zip(PARAMS, theta, strict=True))
    return {
        "a": p["a"],
        "b": p["b"],
        "k0": p["k0"],
        "kw": p["kw"],
        "kt": p["kt"],
        "sd_pulse": math.exp(p["log_sd_pulse"]),
        "sd_form": math.exp(p["log_sd_form"]),
        "rho": 1 / (1 + math.exp(-p["logit_rho"])),
        "d_prime": math.exp(p["log_d_prime"]),
        "fatigue": math.exp(p["log_fatigue"]),
        "outlier": 1 / (1 + math.exp(-p["logit_outlier"])),
    }


def _readings(q: dict, x: Inputs) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mu = q["a"] + q["b"] * x.load_z
    cs_eff = (x.dist - q["d_prime"]) / x.time + q["fatigue"] * np.log(
        np.maximum(x.time / settings.T_STAR_S, 1.0)
    )
    y_max = np.log(np.maximum(cs_eff, 0.5))
    z = (
        np.where(x.is_max, y_max, x.y + q["k0"] + q["kw"] * x.wrist + q["kt"] * x.years)
        - mu[x.week]
    )
    r = np.where(x.is_max, settings.MAX_EFFORT_SD**2, q["sd_pulse"] ** 2)
    return mu, z, r


def run_filter(
    theta: np.ndarray, x: Inputs, upto: int | None = None
) -> tuple[dict, np.ndarray, dict]:
    q = unpack(theta)
    mu, z, r = _readings(q, x)
    out = kalman.kalman_filter(
        x.week,
        z,
        r,
        ~x.is_max,
        q["rho"],
        q["sd_form"],
        q["outlier"],
        settings.OUTLIER_SCALE,
        x.n_weeks,
        upto,
    )
    return q, mu, out


def neg_log_posterior(theta: np.ndarray, x: Inputs, upto: int | None = None) -> float:
    """Minus (predictive log likelihood + weak, generic priors)."""
    q, _, out = run_filter(theta, x, upto)
    sel = x.week < (x.n_weeks if upto is None else upto)
    v = -np.nansum(out["ll"][sel])
    p = dict(zip(PARAMS, theta, strict=True))
    v += (
        0.5
        * (
            (p["log_d_prime"] - math.log(settings.D_PRIME_PRIOR[0]))
            / settings.D_PRIME_PRIOR[1]
        )
        ** 2
    )
    v += (
        0.5
        * (
            (p["log_fatigue"] - math.log(settings.FATIGUE_PRIOR[0]))
            / settings.FATIGUE_PRIOR[1]
        )
        ** 2
    )
    v += (
        0.5 * ((q["b"] - 0.03) / 0.03) ** 2
        + 0.5 * ((p["logit_rho"] - 1.0) / 1.5) ** 2
        + 0.5 * (q["kt"] / 0.05) ** 2
    )
    v += 0.5 * ((p["logit_outlier"] + 3) / 2) ** 2
    return float(v) if np.isfinite(v) else 1e12


def fit(x: Inputs, upto: int | None = None) -> np.ndarray:
    theta = np.array([START[k] for k in PARAMS])
    o = minimize(neg_log_posterior, theta, args=(x, upto), method="L-BFGS-B")
    o = minimize(
        neg_log_posterior,
        o.x,
        args=(x, upto),
        method="Nelder-Mead",
        options={"maxiter": 6000, "xatol": 1e-5, "fatol": 1e-6},
    )
    return o.x


def states(theta: np.ndarray, x: Inputs) -> dict:
    """log CS per week: smoothed (all data), filtered and predicted (real time), and the training part mu."""
    q, mu, out = run_filter(theta, x)
    us, ps = kalman.rts_smoother(out, q["rho"])
    return {
        "q": q,
        "mu": mu,
        "smooth": mu + us,
        "smooth_var": ps,
        "filtered": mu + out["uf"],
        "filtered_var": out["Pf"],
        "predicted": mu + out["up"],
        "predicted_var": out["Pp"],
        "u": us,
    }


def weekly_table(s: dict, x: Inputs) -> pl.DataFrame:
    z = 1.645
    sd = np.sqrt(s["smooth_var"])
    pace = lambda lx: 1000 / np.exp(lx)  # noqa: E731
    return pl.DataFrame(
        {
            "week": [x.start + dt.timedelta(days=7 * w) for w in range(x.n_weeks)],
            "cs_pace_s": pace(s["smooth"]),
            "cs_fast_s": pace(s["smooth"] + z * sd),
            "cs_slow_s": pace(s["smooth"] - z * sd),
            "cs_realtime_s": pace(s["predicted"]),
            "cs_training_s": pace(s["mu"]),
            "form_dev_pct": 100 * s["u"],
            "fitness_tss": x.fitness,
            "uncert_pct": 100 * z * sd,
        }
    )


RACES = (
    ("1500 m", 1500.0),
    ("Mile", 1609.34),
    ("3000 m", 3000.0),
    ("5 km", 5000.0),
    ("10 km", 10000.0),
    ("Half marathon", 21097.5),
    ("Marathon", 42195.0),
)


def race_table(s: dict) -> pl.DataFrame:
    """Race times from the latest filtered state. Beyond ~40 min they are a potential, not a forecast."""
    q, lx, sd = s["q"], s["filtered"][-1], math.sqrt(s["filtered_var"][-1])
    rows = []
    for name, d in RACES:
        t = lambda v, d=d: curve.race_time(d, math.exp(v), q["d_prime"], q["fatigue"])  # noqa: E731
        rows.append(
            {
                "distance": name,
                "meters": d,
                "time_s": t(lx),
                "fast_s": t(lx + 1.645 * sd),
                "slow_s": t(lx - 1.645 * sd),
                "kind": "potential" if d > 15000 else "forecast",
            }
        )
    return pl.DataFrame(rows)


def forecast(s: dict, x: Inputs, daily_load: float, weeks: int) -> pl.DataFrame:
    """CS if the daily load is held at ``daily_load`` pulse-TSS for ``weeks`` weeks (load 42-day average, u forgotten)."""
    q = s["q"]
    f0, u0, p0 = x.fitness[-1], s["filtered"][-1] - s["mu"][-1], s["filtered_var"][-1]
    rows = []
    for h in range(weeks + 1):
        f = daily_load + (f0 - daily_load) * (1 - 1 / settings.LOAD_TAU_D) ** (7 * h)
        lx = (
            q["a"]
            + q["b"] * (f - settings.LOAD_CENTER) / settings.LOAD_SCALE
            + q["rho"] ** h * u0
        )
        var = q["rho"] ** (2 * h) * p0 + q["sd_form"] ** 2 * (
            1 - q["rho"] ** (2 * h)
        ) / (1 - q["rho"] ** 2)
        rows.append(
            {
                "weeks": h,
                "fitness_tss": f,
                "cs_pace_s": 1000 / math.exp(lx),
                "sd_log": math.sqrt(var),
                "t5k_s": curve.race_time(
                    5000, math.exp(lx), q["d_prime"], q["fatigue"]
                ),
            }
        )
    return pl.DataFrame(rows)


def max_effort_table(s: dict, x: Inputs) -> pl.DataFrame:
    q = s["q"]
    o = x.obs.filter(pl.col("kind") == "max")
    w = x.week[x.is_max]
    cs = [
        curve.cs_from_effort(d, t, q["d_prime"], q["fatigue"])
        for d, t in zip(o["dist_m"], o["time_s"], strict=True)
    ]
    return o.select("date", "dist_m", "time_s").with_columns(
        cs_effort_s=1000 / pl.Series(cs),
        cs_model_s=pl.Series(1000 / np.exp(s["smooth"][w])),
        diff_pct=pl.Series(100 * (np.log(cs) - s["smooth"][w])),
    )


def params_table(theta: np.ndarray, s: dict) -> pl.DataFrame:
    q = s["q"]
    rows = {
        "a": q["a"],
        "b_per_10_tss": q["b"],
        "rho": q["rho"],
        "half_life_weeks": math.log(0.5) / math.log(q["rho"]),
        "sd_form": q["sd_form"],
        "d_prime_m": q["d_prime"],
        "fatigue_ms": q["fatigue"],
        "sd_pulse": q["sd_pulse"],
        "wrist_offset": q["kw"],
        "drift_per_year": q["kt"],
        "outlier_share": q["outlier"],
    }
    return pl.DataFrame(
        {"param": list(rows), "value": [float(v) for v in rows.values()]}
    )


def backtest(x: Inputs, first_week: int = 56, step: int = 4, horizon: int = 12) -> dict:
    """Honest test: refit on weeks before each origin, then score the next readings.

    Returns the mean predictive log density per reading in the ``step`` weeks after each origin,
    and the mean absolute error (%) of the weekly median reading 1..horizon weeks ahead.
    """
    ll, errs, theta = [], {h: [] for h in range(1, horizon + 1)}, None
    for o in range(first_week, x.n_weeks - 2, step):
        theta = fit(x, upto=o)
        _, _, out = run_filter(theta, x)
        ll.append(out["ll"][(x.week >= o) & (x.week < o + step)])
        q, mu, outf = run_filter(theta, x, upto=o)
        _, z, _ = _readings(q, x)
        for h in errs:
            m = x.week == o - 1 + h
            if m.any():
                errs[h].append(100 * float(np.median(outf["pm"][m] - z[m])))
    return {
        "log_density": float(np.nanmean(np.concatenate(ll))),
        "mae_pct": {h: float(np.mean(np.abs(v))) for h, v in errs.items() if v},
    }
