import datetime as dt

import polars as pl

from data.curate import wellness


def _stats(day, rhr, stress=30, min_hr=None):
    return (
        day,
        {
            "calendarDate": day,
            "restingHeartRate": rhr,
            "minHeartRate": rhr - 3 if min_hr is None else min_hr,
            "bodyBatteryAtWakeTime": 80,
            "bodyBatteryLowestValue": 20,
            "sleepingSeconds": 27_000,
            "averageStressLevel": stress,
            "totalSteps": 9_000,
        },
    )


def test_parse_stats_treats_negative_stress_as_missing():
    df = wellness.parse_stats([_stats("2025-01-01", 48, stress=-1), ("x", {})])
    assert df.height == 1
    assert df["stress_avg"].item() is None


def test_parse_stats_drops_hr_values_on_implausible_days():
    df = wellness.parse_stats(
        [
            _stats("2025-01-01", 48),
            _stats("2025-01-02", 140, min_hr=70),  # all-day HR broken
            _stats("2025-01-03", 75, min_hr=50),  # far above the day's minimum
        ]
    )
    assert df["hr_valid"].to_list() == [True, False, False]
    assert df["resting_hr"].to_list() == [48, None, None]
    assert df["body_battery_lowest"].to_list() == [20, None, None]
    assert df["steps"].to_list() == [9_000] * 3  # not HR-based, kept


def test_resting_hr_7d_averages_valid_days_only():
    days = [f"2025-01-0{i}" for i in range(1, 6)]
    stats = wellness.parse_stats(
        [_stats(d, r) for d, r in zip(days, [48, 50, 52, 140, 54], strict=True)]
    )
    out = stats.with_columns(wellness.resting_hr_7d())["resting_hr_7d"].to_list()
    assert out[:2] == [None, None]  # fewer than 3 valid days
    assert out[2] == 50.0
    assert out[4] == (48 + 50 + 52 + 54) / 4  # the 140 day is ignored


def test_daily_wellness_uses_previous_day_for_whole_day_values():
    stats = wellness.parse_stats([_stats("2025-01-01", 48), _stats("2025-01-02", 55)])
    vo2 = pl.DataFrame({"date": [dt.date(2024, 12, 30)], "vo2max": [55.0]})
    out = wellness.daily_wellness(stats, vo2)
    day2 = out.filter(pl.col("date") == dt.date(2025, 1, 2))
    assert day2["resting_hr_prev_day"].item() == 48  # not the same day's 55
    assert day2["body_battery_wake"].item() == 80  # measured that morning
    assert day2["vo2max"].item() == 55.0


def test_garmin_predictions_prefers_api_over_manual():
    def preds(dates, t5k, source):
        n = len(dates)
        return pl.DataFrame(
            {
                "date": dates,
                "time_5k_s": t5k,
                "time_10k_s": [None] * n,
                "time_half_s": [None] * n,
                "time_full_s": [None] * n,
                "source": [source] * n,
            },
            schema_overrides={
                c: pl.Float64 for c in ["time_10k_s", "time_half_s", "time_full_s"]
            },
        )

    jan, dec = dt.date(2025, 1, 31), dt.date(2024, 12, 31)
    api = preds([jan], [1200.0], "api")
    manual = preds([jan, dec], [1.0, 2.0], "manual")
    out = wellness.garmin_predictions(api, manual)
    assert out["source"].to_list() == ["manual", "api"]
    assert out["time_5k_s"].to_list() == [2.0, 1200.0]
