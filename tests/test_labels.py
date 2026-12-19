import datetime as dt

import polars as pl
import pytest

from data.curate.labels import race_results


def _runs(distance_km, duration_s):
    return pl.DataFrame(
        {
            "activity_id": [1],
            "date": [dt.date(2025, 9, 21)],
            "distance_km": [distance_km],
            "duration_s": [duration_s],
            "avg_speed_kmh": [14.0],
            "avg_hr": [165.0],
            "hr_source": ["external"],
        }
    )


def _labels(km):
    return pl.DataFrame(
        {"activity_id": [1], "label": ["exact"], "race_distance_km": [km], "note": [""]}
    )


def test_overmeasured_gps_uses_duration_as_race_time():
    out = race_results(_labels(42.195), _runs(42.70, 10_800.0))
    assert out["race_time_s"].item() == 10_800.0


def test_short_watch_distance_scales_time_to_race_distance():
    out = race_results(_labels(10.0), _runs(9.9, 2_376.0))
    assert out["race_time_s"].item() == pytest.approx(2_400.0)
