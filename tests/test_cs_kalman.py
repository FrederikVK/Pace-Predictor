import datetime as dt
import math

import numpy as np
import polars as pl
import pytest

from models.cs_kalman import curve, kalman, load, model, observations, settings


def test_race_time_inverts_the_curve():
    cs, dp, a = 4.2, 200.0, 0.3
    for d in (1500, 5000, 10000, 21097.5, 42195):
        t = curve.race_time(d, cs, dp, a)
        assert curve.max_speed(t, cs, dp, a) * t == pytest.approx(d, rel=1e-6)
        assert curve.cs_from_effort(d, t, dp, a) == pytest.approx(cs, rel=1e-6)


def test_fatigue_only_beyond_thirty_minutes():
    assert curve.max_speed(600, 4.0, 200, 0.5) == pytest.approx(4.0 + 200 / 600)
    assert curve.max_speed(3600, 4.0, 200, 0.5) < 4.0 + 200 / 3600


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


@pytest.mark.slow
def test_full_pipeline_on_local_data():
    x = model.build_inputs()
    assert x.is_max.sum() >= 5 and (~x.is_max).sum() > 300
    s = model.states(model.fit(x), x)
    pace = 1000 / np.exp(s["smooth"])
    assert pace.min() > 180 and pace.max() < 330  # 3:00-5:30 per km
