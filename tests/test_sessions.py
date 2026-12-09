import datetime as dt

import polars as pl

from data.curate.metrics import add_session_roles
from data.curate.runs import assign_sessions

T0 = dt.datetime(2025, 10, 3, 6, 0)


def _runs(starts_min, durations_min):
    return pl.DataFrame(
        {
            "activity_id": list(range(1, len(starts_min) + 1)),
            "start_time_gmt": [T0 + dt.timedelta(minutes=m) for m in starts_min],
            "duration_s": [d * 60.0 for d in durations_min],
        }
    )


def test_runs_less_than_30_min_apart_form_one_session():
    # warm-up 0-25, intervals 30-70, cool-down 72-80; evening run at 12:00
    out = assign_sessions(_runs([0, 30, 72, 360], [25, 40, 8, 45]))
    assert out["session_id"].to_list() == [1, 1, 1, 4]
    assert out["session_part"].to_list() == [1, 2, 3, 1]


def test_gap_is_measured_from_end_of_previous_run():
    # starts 70 min apart, but the first run lasts 60 min: 10 min gap
    out = assign_sessions(_runs([0, 70], [60, 30]))
    assert out["session_id"].to_list() == [1, 1]


def _metrics(rows):
    """rows: (minute, rTSS, IF, session_id)"""
    return pl.DataFrame(
        {
            "timestamp": [T0 + dt.timedelta(minutes=r[0]) for r in rows],
            "date": [T0.date()] * len(rows),
            "rTSS": [float(r[1]) for r in rows],
            "IF": [r[2] for r in rows],
            "session_id": [r[3] for r in rows],
        }
    )


def test_roles_warmup_main_cooldown():
    m = _metrics([(0, 31, 0.82, 1), (30, 60, 0.98, 1), (72, 5, 0.69, 1)])
    assert add_session_roles(m)["role"].to_list() == ["warmup", "main", "cooldown"]


def test_short_hard_rep_is_main_not_cooldown():
    m = _metrics(
        [(0, 12, 0.77, 1), (15, 29, 0.91, 1), (40, 10, 1.21, 1), (50, 5, 0.67, 1)]
    )
    assert add_session_roles(m)["role"].to_list() == [
        "warmup",
        "main",
        "main",
        "cooldown",
    ]


def test_two_similar_parts_are_both_main_and_single_run_is_main():
    m = _metrics([(0, 71, 0.82, 1), (90, 83, 0.88, 1), (600, 20, 0.6, 3)])
    assert add_session_roles(m)["role"].to_list() == ["main", "main", "main"]


def test_easy_jog_between_main_parts_is_recovery():
    m = _metrics([(0, 40, 1.0, 1), (35, 5, 0.6, 1), (45, 40, 1.0, 1)])
    assert add_session_roles(m)["role"].to_list() == ["main", "recovery", "main"]


def test_load_today_before_counts_earlier_runs_only():
    m = _metrics([(0, 31, 0.82, 1), (30, 60, 0.98, 1), (600, 20, 0.7, 3)])
    assert add_session_roles(m)["load_today_before"].to_list() == [0.0, 31.0, 91.0]
