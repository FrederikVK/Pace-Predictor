import datetime as dt
import math

import numpy as np
import polars as pl
import pytest

from models.cs_kalman import (
    curve,
    hr_adjust,
    kalman,
    load,
    model,
    observations,
    settings,
)


def test_race_time_inverts_the_curve():
    cs, dp, a = 4.2, 200.0, 0.3
    for d in (1500, 5000, 10000, 21097.5, 42195):
        t = curve.race_time(d, cs, dp, a)
        assert curve.max_speed(t, cs, dp, a) * t == pytest.approx(d, rel=1e-6)
        assert curve.cs_from_effort(d, t, dp, a) == pytest.approx(cs, rel=1e-6)


def test_fatigue_only_beyond_thirty_minutes():
    assert curve.max_speed(600, 4.0, 200, 0.5) == pytest.approx(4.0 + 200 / 600)
    assert curve.max_speed(3600, 4.0, 200, 0.5) < 4.0 + 200 / 3600


def test_race_time_stays_on_the_rising_part_of_the_curve():
    cs, dp, a = 4.0, 200.0, 1.5  # distance peaks near 2.6 h
    peak = curve.longest_useful_time(cs, a)
    assert peak == pytest.approx(settings.T_STAR_S * math.exp(cs / a - 1))
    d_max = curve.max_speed(peak, cs, dp, a) * peak
    t = curve.race_time(0.95 * d_max, cs, dp, a)
    assert t < peak
    assert curve.max_speed(t, cs, dp, a) * t == pytest.approx(0.95 * d_max, rel=1e-6)
    assert curve.race_time(1.05 * d_max, cs, dp, a) == math.inf


def test_ewm_constant_and_time_constant():
    assert np.allclose(load.ewm(np.full(100, 30.0), 42), 30.0)
    x = np.r_[np.zeros(42), np.full(200, 10.0)]
    f = load.ewm(x, 42)
    assert f[41] == 0.0 and f[41 + 42] == pytest.approx(
        10 * (1 - (1 - 1 / 42) ** 42), rel=1e-9
    )


def _ar1(n_weeks=120, rho=0.8, su=0.02, sd=0.04, per_week=5, seed=0):
    rng = np.random.default_rng(seed)
    u = np.zeros(n_weeks)
    u[0] = rng.normal(0, su / math.sqrt(1 - rho**2))
    for w in range(1, n_weeks):
        u[w] = rho * u[w - 1] + rng.normal(0, su)
    week = np.repeat(np.arange(n_weeks), per_week)
    return u, week, u[week] + rng.normal(0, sd, len(week))


def test_filter_and_smoother_track_the_state():
    u, week, z = _ar1()
    r = np.full(len(z), 0.04**2)
    out = kalman.kalman_filter(
        week, z, r, np.zeros(len(z), bool), 0.8, 0.02, 0.0, 5.0, len(u)
    )
    us, ps = kalman.rts_smoother(out, 0.8)
    raw = np.array([z[week == w].mean() for w in range(len(u))])
    assert np.mean((us - u) ** 2) < np.mean((raw - u) ** 2)  # better than weekly means
    assert np.all(ps <= out["Pf"] + 1e-15)  # smoothing never adds uncertainty
    cover = np.mean(np.abs(us - u) < 1.645 * np.sqrt(ps))
    assert 0.8 < cover < 0.97


def test_compiled_filter_matches_plain_python():
    rng = np.random.default_rng(4)
    week = np.sort(rng.integers(0, 40, 200))
    z = rng.normal(0, 0.05, 200)
    r = rng.uniform(0.02, 0.06, 200) ** 2
    robust = rng.random(200) < 0.8
    args = (week, z, r, robust, 0.8, 0.02, 0.05, 5.0, 45, 30)
    out = kalman.kalman_filter(*args)
    ref = kalman._filter.py_func(*args)
    for got, want in zip(
        [out[k] for k in ("ll", "pm", "pv", "up", "Pp", "uf", "Pf")], ref, strict=True
    ):
        assert np.allclose(got, want, rtol=1e-12, atol=1e-15, equal_nan=True)
    us, ps = kalman.rts_smoother(out, 0.8)
    us_ref, ps_ref = kalman._smooth.py_func(
        out["uf"], out["Pf"], out["up"], out["Pp"], 0.8
    )
    assert np.allclose(us, us_ref) and np.allclose(ps, ps_ref)


def test_robust_noise_resists_an_outlier():
    week = np.array([0, 0, 0, 0, 0])
    z = np.array([0.0, 0.01, -0.01, 0.0, 0.6])  # last reading is way off
    r = np.full(5, 0.04**2)
    robust = np.ones(5, bool)
    plain = kalman.kalman_filter(week, z, r, robust, 0.8, 0.02, 0.0, 5.0, 1)
    mix = kalman.kalman_filter(week, z, r, robust, 0.8, 0.02, 0.01, 5.0, 1)
    assert abs(mix["uf"][0]) < abs(plain["uf"][0]) / 2
    assert mix["ll"][-1] > plain["ll"][-1]


def test_snap_distance():
    assert observations.snap_distance(1630, track=True) == pytest.approx(1609.34)
    assert observations.snap_distance(42702, track=False) == 42195
    assert (
        observations.snap_distance(15350, track=False) == 15350
    )  # no standard distance near


def test_max_effort_rule():
    df = pl.DataFrame(
        {
            "rpe": [10, 10, 8, 8, None, None, 8],
            "end_hr": [0.90, 0.80, 0.94, 0.92, 0.94, 0.94, 0.95],
            "duration_s": [2000, 2000, 330, 330, 640, 640, 4000],
        }
    )
    got = df.select(
        observations.is_max_effort(
            pl.col("rpe"), pl.col("end_hr"), pl.col("duration_s")
        )
    )[:, 0].to_list()
    assert got == [True, False, True, False, True, True, False]


def test_end_pulse_uses_the_last_minute():
    t0 = dt.datetime(2025, 1, 1)
    ts = [t0 + dt.timedelta(seconds=s) for s in range(0, 301, 5)]
    hr = [120.0] * (len(ts) - 12) + [180.0] * 12  # last 60 s at 180
    st = pl.DataFrame({"activity_id": [1] * len(ts), "timestamp": ts, "heart_rate": hr})
    e = observations.end_pulse(st)["end_hr"][0]
    assert e * settings.HR_MAX == pytest.approx((120 + 12 * 180) / 13)


def test_effort_profile_flags_uneven_sessions_and_adjusts_for_grade():
    def run(aid, speed, gap=1.0):
        n = len(speed)
        return pl.DataFrame(
            {
                "activity_id": [aid] * n,
                "elapsed_s": list(range(n)),
                "speed": speed,
                "gap_factor": [gap] * n,
            }
        )

    steady = [3.5] * 1200
    intervals = ([4.5] * 180 + [2.5] * 120) * 6
    st = pl.concat([run(1, steady), run(2, intervals), run(3, steady, 1.05)])
    p = observations.effort_profile(st).sort("activity_id")
    assert p["slow_share"].to_list() == pytest.approx([0.0, 0.4, 0.0])
    assert p["gap_ratio"].to_list() == pytest.approx([1.0, 1.0, 1.05])


def test_effort_log_cs_is_finite_and_sloped_below_d_prime():
    q = {"d_prime": 300.0, "fatigue": 0.35}
    t = np.full(4, 120.0)
    lcs = model.effort_log_cs(np.array([5000.0, 400.0, 250.0, 200.0]), t, q)
    assert np.isfinite(lcs).all()
    assert lcs[0] == pytest.approx(math.log(4700 / 120))
    assert lcs[1] > lcs[2] > lcs[3]  # no flat floor: a larger D' always costs more
    # value and slope match log at the switch point
    c0 = settings.EFFORT_CS_LOG_MIN
    d0 = 300 + c0 * 120
    at = model.effort_log_cs(np.array([d0 - 1e-3, d0 + 1e-3]), np.full(2, 120.0), q)
    assert at[0] == pytest.approx(math.log(c0), abs=1e-4)
    assert at[0] == pytest.approx(at[1], abs=1e-4)


def test_pulse_readings_drop_non_finite_values():
    seg = pl.DataFrame(
        {
            "activity_id": [1, 1, 2],
            "date": [dt.date(2025, 1, 1)] * 2 + [dt.date(2025, 1, 2)],
            "gap_ms": [3.5, 3.5, 3.5],
            "hr_source": ["external"] * 3,
        }
    )
    alpha = 0.2
    hr = pl.Series("hr_adj", [0.75, 0.1, 0.15]) * settings.HR_MAX  # last two <= alpha
    r = observations.pulse_readings(seg, hr, alpha)
    assert r["activity_id"].to_list() == [1]
    assert r["y"][0] == pytest.approx(math.log(3.5) - math.log(0.75 - alpha))


def test_extreme_parameters_are_penalized_not_raised():
    x, _, _ = _synthetic_inputs()
    theta = np.array([model.START[k] for k in model.PARAMS])
    for name, value in [
        ("logit_rho", 800.0),
        ("logit_outlier", 800.0),
        ("log_sd_form", 800.0),
    ]:
        t = theta.copy()
        t[model.PARAMS.index(name)] = value
        v = model.neg_log_posterior(t, x)
        assert np.isfinite(v)


def test_inputs_reject_non_finite_pulse_readings():
    x, _, _ = _synthetic_inputs()
    bad = x.obs.with_columns(
        y=pl.when(pl.int_range(pl.len()) == 3).then(float("nan")).otherwise("y")
    )
    with pytest.raises(ValueError):
        model.Inputs(
            obs=bad, start=x.start, n_weeks=x.n_weeks, fitness=x.fitness, pulse_fit={}
        )


def test_daily_load_covers_runs_outside_the_daily_table():
    day = dt.date(2025, 1, 1)
    daily = pl.DataFrame(
        {"date": [day, day + dt.timedelta(days=1)], "other_hrtss": [10.0, 0.0]}
    )
    runs = pl.DataFrame(
        {
            "activity_id": [1, 2],
            "date": [day - dt.timedelta(days=2), day + dt.timedelta(days=3)],
            "duration_s": [3600.0, 3600.0],
            "avg_hr": [140.0, 140.0],
        }
    )
    streams = pl.DataFrame(
        schema={
            "activity_id": pl.Int64,
            "timestamp": pl.Datetime("us"),
            "heart_rate": pl.Float64,
        }
    )
    rest = pl.DataFrame(schema={"date": pl.Date, "rhr": pl.Float64})
    d = load.daily_load(runs, streams, rest, daily)
    assert d["date"].to_list() == [day + dt.timedelta(days=k) for k in range(-2, 4)]
    assert (
        d["load"][0] > 0 and d["load"][-1] > 0 and d["load"][2] == pytest.approx(10.0)
    )


def test_load_counts_unusable_runs_with_a_pulse():
    runs = pl.DataFrame(
        {"usable": [True, False, False, True], "avg_hr": [150.0, 160.0, None, None]}
    )
    assert load.load_runs(runs)["avg_hr"].to_list() == [150.0, 160.0, None]


def test_pulse_tss_per_sample_with_daily_resting_hr():
    day1, day2 = dt.date(2025, 1, 1), dt.date(2025, 1, 2)
    t0 = dt.datetime(2025, 1, 1)
    n = 3600  # one sample a second for an hour
    lt, rest = settings.LTHR, 50.0
    hr_at = lambda f: rest + f * (lt - rest)  # noqa: E731
    steady = [hr_at(0.8)] * n
    intervals = [hr_at(0.6)] * (n // 2) + [hr_at(1.0)] * (n // 2)
    streams = pl.DataFrame(
        {
            "activity_id": [1] * n + [2] * n + [3] * n,
            "timestamp": [t0 + dt.timedelta(seconds=i) for i in range(n)] * 3,
            "heart_rate": steady + intervals + steady,
        }
    )
    runs = pl.DataFrame(
        {
            "activity_id": [1, 2, 3, 4],
            "date": [day1, day1, day2, day2],
            "duration_s": [3600.0] * 4,
            "avg_hr": [hr_at(0.8), hr_at(0.8), hr_at(0.8), hr_at(0.8)],
        }
    )
    rest_df = pl.DataFrame({"date": [day2], "rhr": [60.0]})
    tss = load.run_pulse_tss(runs, streams, rest_df)["tss"].to_list()
    assert tss[0] == pytest.approx(64, rel=1e-3)  # IF 0.8 for an hour
    assert tss[1] == pytest.approx(68, rel=1e-3)  # mean of 0.36 and 1.0, not 0.8^2
    # a higher resting HR that day means a lower IF for the same pulse
    if_day2 = (hr_at(0.8) - 60) / (lt - 60)
    assert tss[2] == pytest.approx(100 * if_day2**2, rel=1e-3)
    assert tss[3] == pytest.approx(tss[2])  # no samples: average pulse instead


def _segments(n_runs=50, seed=3):
    """Raw steady segments, as hr_adjust.segment_table returns them."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_runs):
        day = dt.date(2024, 1, 1) + dt.timedelta(days=4 * i)
        temp = float(rng.uniform(-5, 28))
        for k in range(10):
            v = float(rng.uniform(2.9, 4.0))
            frac = 0.17 + v / 6.2 + 0.002 * max(temp - 18, 0)
            rows.append(
                {
                    "activity_id": i,
                    "date": day,
                    "start_offset_s": 300 * k,
                    "duration_s": 240,
                    "heart_rate": settings.HR_MAX * frac + float(rng.normal(0, 2)),
                    "gap_ms": v,
                    "w": 1 / math.sqrt(10),
                    "temp_c": temp,
                    "prior_10min_frac": float(rng.uniform(0.7, 0.8)),
                    "hard_before_min": 0.0,
                    "ATL_all": float(rng.uniform(20, 60)),
                    "hr_source": "external",
                }
            )
    return pl.DataFrame(rows)


def test_pulse_fit_ignores_segments_after_the_cutoff():
    seg = _segments()
    cutoff = dt.date(2024, 5, 1)
    later = pl.col("date") >= cutoff
    changed = seg.with_columns(
        heart_rate=pl.when(later)
        .then(pl.col("heart_rate") + 20)
        .otherwise("heart_rate"),
        ATL_all=pl.when(later).then(pl.col("ATL_all") * 2).otherwise("ATL_all"),
    )
    assert hr_adjust.fit_corrections(seg, cutoff) == hr_adjust.fit_corrections(
        changed, cutoff
    )
    assert hr_adjust.fit_corrections(seg) != hr_adjust.fit_corrections(changed)


def test_inputs_before_a_cutoff_hold_the_load():
    seg = _segments()
    days = pl.date_range(dt.date(2023, 12, 1), dt.date(2024, 9, 1), eager=True)
    fitness = pl.DataFrame({"date": days, "fitness": np.linspace(20, 60, len(days))})
    efforts = pl.DataFrame(
        schema={
            "activity_id": pl.Int64,
            "date": pl.Date,
            "kind": pl.String,
            "y": pl.Float64,
            "src": pl.String,
            "dist_m": pl.Float64,
            "time_s": pl.Float64,
        }
    )
    data = model.Data(segments=seg, max_efforts=efforts, fitness=fitness)
    full = model.build_inputs(data)
    assert full.fitness_now == pytest.approx(60.0)
    o = 12
    cutoff = full.start + dt.timedelta(days=7 * o)
    x = model.build_inputs(data, cutoff=cutoff, frame=(full.start, full.n_weeks))
    held = load.fitness_on(fitness, cutoff - dt.timedelta(days=1))
    assert x.n_weeks == full.n_weeks and x.fitness_now == held
    assert np.allclose(x.fitness[:o], full.fitness[:o])
    assert np.all(x.fitness[o:] == held)


def _synthetic_inputs(seed=1):
    rng = np.random.default_rng(seed)
    n_weeks = 100
    fitness = 40 + 12 * np.sin(np.arange(n_weeks) / 9)
    true = {"a": math.log(4.3), "b": 0.04, "k0": 0.4}
    u, week, _ = _ar1(n_weeks, 0.8, 0.012, 0.0, 4, seed)
    lcs = true["a"] + true["b"] * (fitness - 40) / 10 + u
    start = dt.date(2024, 1, 1)
    y = lcs[week] - true["k0"] + rng.normal(0, 0.04, len(week))
    rows = [
        {
            "date": start + dt.timedelta(days=7 * int(w) + 2),
            "kind": "pulse",
            "y": float(v),
            "src": "chest",
            "dist_m": None,
            "time_s": None,
        }
        for w, v in zip(week, y, strict=True)
    ]
    for w in range(5, n_weeks, 12):  # a 5 km race now and then, from the true curve
        t = curve.race_time(5000, math.exp(lcs[w]), 200.0, 0.35)
        rows.append(
            {
                "date": start + dt.timedelta(days=7 * w + 5),
                "kind": "max",
                "y": None,
                "src": "-",
                "dist_m": 5000.0,
                "time_s": t,
            }
        )
    obs = pl.DataFrame(
        rows,
        schema={
            "date": pl.Date,
            "kind": pl.String,
            "y": pl.Float64,
            "src": pl.String,
            "dist_m": pl.Float64,
            "time_s": pl.Float64,
        },
    ).sort("date")
    return (
        model.Inputs(
            obs=obs, start=start, n_weeks=n_weeks, fitness=fitness, pulse_fit={}
        ),
        true,
        lcs,
    )


def test_model_recovers_level_and_load_effect():
    x, true, lcs = _synthetic_inputs()
    theta = model.fit(x)
    s = model.states(theta, x)
    assert s["q"]["b"] == pytest.approx(true["b"], abs=0.02)
    assert np.mean(np.abs(s["smooth"] - lcs)) < 0.02
    races = model.race_table(s)
    assert races["time_s"].is_sorted() and (races["fast_s"] < races["time_s"]).all()
    fc = model.forecast(s, x, daily_load=60.0, weeks=8)
    assert fc["cs_pace_s"][-1] < fc["cs_pace_s"][0]  # more load, faster
    x.fitness_now = 47.0
    assert model.forecast(s, x, daily_load=60.0, weeks=2)["fitness_tss"][0] == 47.0


def test_backtest_with_too_few_weeks_returns_nothing():
    x, _, _ = _synthetic_inputs()
    bt = model.backtest(x, first_week=x.n_weeks)
    assert bt["origins"] == 0 and math.isnan(bt["log_density"]) and bt["mae_pct"] == {}


@pytest.mark.slow
def test_full_pipeline_on_local_data():
    x = model.build_inputs()
    assert x.is_max.sum() >= 5 and (~x.is_max).sum() > 300
    s = model.states(model.fit(x), x)
    pace = 1000 / np.exp(s["smooth"])
    assert pace.min() > 180 and pace.max() < 330  # 3:00-5:30 per km
