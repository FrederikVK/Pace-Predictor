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
    pulse_fit: dict  # alpha, gamma and centre values from hr_adjust
    fitness_now: float | None = None  # 42-day load at the end of the last known day

    def __post_init__(self):
        pulse_y = self.obs.filter(pl.col("kind") == "pulse")["y"]
        if not pulse_y.is_finite().all() or not np.isfinite(self.fitness).all():
            raise ValueError("pulse readings and fitness must be finite")
        if self.fitness_now is None:
            self.fitness_now = float(self.fitness[-1])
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


@dataclass
class Data:
    """The parts of the inputs that do not depend on the pulse fit."""

    segments: pl.DataFrame  # steady segments, raw (from hr_adjust.segment_table)
    max_efforts: pl.DataFrame
    fitness: pl.DataFrame  # date, 42-day load at the end of the day


def load_data() -> Data:
    """Read the curated tables (streams_1s and daily_wellness are local only)."""
    runs = pl.read_parquet(data_config.RUNS)
    streams = pl.read_parquet(
        data_config.STREAMS, columns=["activity_id", "timestamp", "heart_rate"]
    )
    streams_1s = pl.scan_parquet(data_config.STREAMS_1S).select(
        "activity_id", "elapsed_s", "speed", "gap_factor"
    )
    segments = pl.read_parquet(data_config.STEADY_SEGMENTS)
    metrics = pl.read_parquet(data_config.RUN_METRICS)
    daily = pl.read_parquet(data_config.DAILY_LOAD)
    wellness = (
        pl.read_parquet(data_config.DAILY_WELLNESS)
        if data_config.DAILY_WELLNESS.exists()
        else None
    )  # private, local only
    exclude = (
        pl.read_parquet(data_config.RACE_RESULTS)
        .filter(pl.col("label") == "exclude")["activity_id"]
        .to_list()
    )  # data-quality flag only
    return Data(
        segments=hr_adjust.segment_table(segments, runs, metrics, streams),
        max_efforts=observations.max_efforts(runs, streams, streams_1s, exclude),
        fitness=load.daily_fitness(
            load.daily_load(
                load.load_runs(runs), streams, load.resting_hr(wellness), daily
            )
        ),
    )


def build_inputs(
    data: Data | None = None,
    cutoff: dt.date | None = None,
    frame: tuple[dt.date, int] | None = None,
) -> Inputs:
    """Everything the model needs.

    With ``cutoff`` (for a backtest) the pulse correction is fitted on segments before it,
    and from the cutoff on the 42-day load is held at its last known value. ``frame`` fixes
    week 0 and the number of weeks, so a backtest's weeks line up with the full fit.
    """
    data = data or load_data()
    fit = hr_adjust.fit_corrections(data.segments, cutoff)
    pulse = observations.pulse_readings(
        data.segments, hr_adjust.adjusted_hr(data.segments, fit), fit["alpha"]
    )
    cols = ["activity_id", "date", "kind", "y", "src", "dist_m", "time_s"]
    obs = pl.concat([pulse.select(cols), data.max_efforts.select(cols)]).sort(
        "date", "kind"
    )
    if frame is None:
        start = obs["date"].min()
        n_weeks = int((obs["date"].max() - start).days // 7) + 1
    else:
        start, n_weeks = frame
        obs = obs.filter(
            pl.col("date").is_between(start, start + dt.timedelta(days=7 * n_weeks - 1))
        )
    fitness = load.weekly_fitness(data.fitness, start, n_weeks)
    if cutoff is None:
        fitness_now = float(data.fitness["fitness"][-1])
    else:
        fitness_now = load.fitness_on(data.fitness, cutoff - dt.timedelta(days=1))
        fitness[max((cutoff - start).days // 7, 0) :] = fitness_now
    return Inputs(
        obs=obs,
        start=start,
        n_weeks=n_weeks,
        fitness=fitness,
        pulse_fit=fit,
        fitness_now=fitness_now,
    )


def unpack(theta: np.ndarray) -> dict:
    """Model parameters from the unconstrained vector, clipped to +-THETA_BOUND first so the
    transforms cannot overflow or round rho and the outlier share to exactly 1."""
    theta = np.clip(theta, -settings.THETA_BOUND, settings.THETA_BOUND)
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


def effort_log_cs(dist: np.ndarray, time: np.ndarray, q: dict) -> np.ndarray:
    """log CS implied by maximal efforts.

    Below EFFORT_CS_LOG_MIN (far below any real CS, e.g. when a trial D' passes the
    distance) log is continued by its tangent line, so the value stays finite and the
    gradient never vanishes.
    """
    cs = (np.asarray(dist) - q["d_prime"]) / np.asarray(time) + q["fatigue"] * np.log(
        np.maximum(np.asarray(time) / settings.T_STAR_S, 1.0)
    )
    c0 = settings.EFFORT_CS_LOG_MIN
    return np.where(cs >= c0, np.log(np.maximum(cs, c0)), math.log(c0) + (cs - c0) / c0)


def _readings(q: dict, x: Inputs) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mu = q["a"] + q["b"] * x.load_z
    y_max = effort_log_cs(x.dist, x.time, q)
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
    try:
        q, _, out = run_filter(theta, x, upto)
    except (
        ArithmeticError,
        ValueError,
    ):  # a numerical failure at an extreme trial point
        return 1e12
    sel = x.week < (x.n_weeks if upto is None else upto)
    v = -np.sum(out["ll"][sel])  # any NaN makes v non-finite and is penalized below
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


def fit(
    x: Inputs,
    upto: int | None = None,
    theta0: np.ndarray | None = None,
    polish: bool = True,
) -> np.ndarray:
    """Posterior mode: L-BFGS-B from ``theta0`` (default START), then a Nelder-Mead polish."""
    theta = np.array([START[k] for k in PARAMS]) if theta0 is None else theta0
    o = minimize(neg_log_posterior, theta, args=(x, upto), method="L-BFGS-B")
    if not polish:
        return o.x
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
    f0, u0, p0 = x.fitness_now, s["filtered"][-1] - s["mu"][-1], s["filtered_var"][-1]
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
    lcs = effort_log_cs(o["dist_m"].to_numpy(), o["time_s"].to_numpy(), q)
    return o.select("date", "dist_m", "time_s").with_columns(
        cs_effort_s=pl.Series(1000 / np.exp(lcs)),
        cs_model_s=pl.Series(1000 / np.exp(s["smooth"][w])),
        diff_pct=pl.Series(100 * (lcs - s["smooth"][w])),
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


def backtest(
    x: Inputs,
    data: Data | None = None,
    first_week: int = 56,
    step: int = 4,
    horizon: int = 12,
) -> dict:
    """Out-of-sample test: at each origin, refit on data before it, then score what follows.

    Per origin the pulse correction and the model are refitted on earlier data only, and
    the 42-day load is held at its value on the day before the origin. Each fit starts from
    the previous origin's parameters (fitted on a subset of the same past) and skips the
    Nelder-Mead polish, which moves the log density by well under 0.01. Returns the number
    of origins, the mean predictive log density per reading in the ``step`` weeks after
    each origin, and the mean absolute error (%) of the weekly median reading 1..horizon
    weeks ahead. With too few weeks for one origin, log_density is NaN and mae_pct empty.
    """
    origins = list(range(first_week, x.n_weeks - 2, step))
    if not origins:
        return {"origins": 0, "log_density": math.nan, "mae_pct": {}}
    data = data or load_data()
    ll, errs, theta = [], {h: [] for h in range(1, horizon + 1)}, None
    for o in origins:
        cutoff = x.start + dt.timedelta(days=7 * o)
        xo = build_inputs(data, cutoff=cutoff, frame=(x.start, x.n_weeks))
        theta = fit(xo, upto=o, theta0=theta, polish=False)
        _, _, out = run_filter(theta, xo)
        ll.append(out["ll"][(xo.week >= o) & (xo.week < o + step)])
        q, _, outf = run_filter(theta, xo, upto=o)
        _, z, _ = _readings(q, xo)
        for h in errs:
            m = xo.week == o - 1 + h
            if m.any():
                errs[h].append(100 * float(np.median(outf["pm"][m] - z[m])))
    return {
        "origins": len(origins),
        "log_density": float(np.mean(np.concatenate(ll))),
        "mae_pct": {h: float(np.mean(np.abs(v))) for h, v in errs.items() if v},
    }
