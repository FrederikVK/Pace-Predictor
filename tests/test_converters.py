import pandas as pd
import pytest

from utils import converters


@pytest.mark.parametrize(
    ("pace", "expected"),
    [
        (4.5, "4:30"),
        (4.0, "4:00"),
        (3.75, "3:45"),
        (4.999, "5:00"),  # rounds up to the next minute, never "4:60"
    ],
)
def test_pace_to_str(pace, expected):
    assert converters.pace_to_str(pace) == expected


@pytest.mark.parametrize(
    ("seconds", "expected"),
    [
        (125, "2:05"),
        (3600, "1:00:00"),
        (3725, "1:02:05"),
        (125.9, "2:05"),  # fractional seconds are truncated
    ],
)
def test_format_seconds_to_hhmmss(seconds, expected):
    assert converters.format_seconds_to_hhmmss(seconds) == expected


@pytest.mark.parametrize(
    ("t", "expected"),
    [
        ((18, 30), 18.5),
        ((1, 30, 0), 90.0),
        ((3, 14, 40), 194 + 40 / 60),
    ],
)
def test_tuple_to_minutes(t, expected):
    assert converters.tuple_to_minutes(t) == pytest.approx(expected)


def test_tuple_to_minutes_rejects_other_lengths():
    with pytest.raises(ValueError):
        converters.tuple_to_minutes((1, 2, 3, 4))


def test_km_pr_hour():
    assert converters.km_pr_hour(5.0) == pytest.approx(18.0)


def test_speed_to_pace_and_string():
    pace = converters.speed_to_pace(pd.Series([4.0, 1000 / 272.4]))
    assert pace.iloc[0] == pd.Timedelta(seconds=250)
    # seconds are truncated, not rounded
    assert converters.pace_to_str_series(pace).tolist() == ["4:10", "4:32"]
